"""search songs, pick seeds, weight the embeddings and get the closest songs"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

import recommender as rec

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333") # docker sets it to http://qdrant:6333
DEFAULT_WEIGHTS = {"vggish": 1.0, "mert": 0.5, "qwen3": 0.5}
SPOTIFY_TRACK_URL = "https://open.spotify.com/track/"

# columns of the search and results tables
SONG_COLUMNS = {
    "name": st.column_config.TextColumn("Song"),
    "artists": st.column_config.TextColumn("Artists"),
    "album": st.column_config.TextColumn("Album"),
    "year": st.column_config.NumberColumn("Year", format="%d"),
    "genre": st.column_config.TextColumn("Genre"),
    "popularity": st.column_config.NumberColumn("Popularity", format="%d"),
    "spotify": st.column_config.LinkColumn("Spotify", display_text="Open"),
}
SCORE_COLUMN = st.column_config.NumberColumn("Score", format="%.2f", help="higher = closer to your seeds")


# cached qdrant calls so streamlit does not repeat them on every click
@st.cache_resource
def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


@st.cache_data(show_spinner=False)
def search(text: str) -> pd.DataFrame:
    return rec.search_songs(get_client(), text)


@st.cache_data(show_spinner=False)
def filter_options() -> tuple[list[str], tuple[int, int]]:
    return rec.genres(get_client()), rec.year_bounds(get_client())


@st.cache_data(show_spinner="Finding songs...")
def recommend(seed_ids: tuple[str, ...], weights: tuple[tuple[str, float], ...], filters: rec.Filters, top_n: int) -> pd.DataFrame:
    return rec.recommend(get_client(), list(seed_ids), dict(weights), filters, top_n)


def with_spotify_link(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(spotify=SPOTIFY_TRACK_URL + df["track_id"])


def add_seeds(rows: pd.DataFrame) -> None:
    for row in rows.to_dict("records"):
        if row["point_id"] not in st.session_state.seeds:
            st.session_state.seeds = [*st.session_state.seeds, row["point_id"]]
            st.session_state.seed_labels[row["point_id"]] = f"{row['name']} — {row['artists']} ({row['year']})" # what the seeds box shows


def clear_seeds() -> None:
    st.session_state.seeds = []







def check_qdrant() -> None:
    try:
        collections = [c.name for c in get_client().get_collections().collections]
    except Exception as ex:
        st.error(f"Can't reach qdrant at {QDRANT_URL}: {ex}")
        st.stop()
    if rec.COLLECTION not in collections:
        st.info("No songs yet. Run the ingest first")
        st.stop()


def sidebar() -> tuple[dict[str, float], rec.Filters, int]:
    genre_options, (min_year, max_year) = filter_options()
    with st.sidebar:
        st.header("Weights")
        weights = {name: st.slider(label, 0.0, 1.0, DEFAULT_WEIGHTS[name], 0.05) for name, label in rec.VECTORS.items()}

        st.header("Filters")
        genres = st.multiselect("Genre", genre_options)
        years = st.slider("Year", min_year, max_year, (min_year, max_year))
        min_popularity = st.slider("Min popularity", 0, 100, 0)
        features = []
        with st.expander("Audio features"): # energy and valence work as a mood filter
            for feature in rec.AUDIO_FEATURES:
                low, high = st.slider(feature.capitalize(), 0.0, 1.0, (0.0, 1.0), 0.05)
                if (low, high) != (0.0, 1.0): # only the sliders we moved
                    features.append((feature, low, high))
        exclude_seed_artists = st.checkbox("Skip the seeds' artists", value=True)
        top_n = st.slider("Results", 5, 50, 10)

    filters = rec.Filters(
        genres=tuple(genres),
        years=None if years == (min_year, max_year) else years, # full range = no year filter
        min_popularity=min_popularity,
        features=tuple(features),
        exclude_seed_artists=exclude_seed_artists,
    )
    return weights, filters, top_n


def search_box() -> None:
    st.subheader("1. Search")
    query = st.text_input("Song or artist", placeholder="queen bohem")
    results = search(query)
    st.caption(f"{len(results)} matches, most popular first" if query.strip() else "Most popular songs")

    if results.empty:
        st.info("No songs found")
        return

    table = st.dataframe(
        with_spotify_link(results)[list(SONG_COLUMNS)],
        column_config=SONG_COLUMNS,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=f"search_{query.strip().lower()}", # new key per query so the selection does not carry over
    )
    selected = results.iloc[table.selection.rows]
    label = f"Add {len(selected)} as seeds" if len(selected) else "Add as seeds"
    st.button(label, on_click=add_seeds, args=(selected,), disabled=selected.empty, type="primary")


def seed_box() -> list[str]:
    st.subheader("2. Seeds")
    seeds = st.session_state.seeds
    kept = st.multiselect(
        "Your seeds",
        options=seeds,
        default=seeds,
        format_func=lambda point_id: st.session_state.seed_labels.get(point_id, point_id),
        key="seeds_" + "|".join(seeds), # new key when seeds are added so the box starts fresh
        placeholder="None yet",
    )
    if kept != seeds: # one was removed with ×
        st.session_state.seeds = kept
        st.rerun()
    if seeds:
        st.button("Clear seeds", on_click=clear_seeds)
    return seeds


def closest_songs(seeds: list[str], weights: dict[str, float], filters: rec.Filters, top_n: int) -> None:
    st.subheader("3. Similar songs")
    if not seeds:
        st.info("Add a seed to see similar songs")
        return
    if not any(weight > 0 for weight in weights.values()):
        st.warning("Turn up at least one weight")
        return

    recommendations = recommend(tuple(seeds), tuple(weights.items()), filters, top_n)
    if recommendations.empty:
        st.warning("No songs match these filters")
        return

    active = [name for name, weight in weights.items() if weight > 0] # only the vectors we used
    vector_columns = {name: st.column_config.NumberColumn(rec.VECTORS[name], format="%.2f", help="similarity to your seeds") for name in active}
    st.dataframe(
        with_spotify_link(recommendations)[["score", *SONG_COLUMNS, *active]],
        column_config={"score": SCORE_COLUMN, **SONG_COLUMNS, **vector_columns},
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(page_title="Beyond the Beat", layout="wide")
    st.title("Beyond the Beat")
    st.caption("Pick songs you like and find similar ones")
    check_qdrant() # stops here if qdrant or the songs collection is missing

    if "seeds" not in st.session_state: # first run
        st.session_state.seeds = []
        st.session_state.seed_labels = {}

    weights, filters, top_n = sidebar() # weights, filters and number of results
    search_box() # 1. search and add seeds
    seeds = seed_box() # 2. the seeds so far
    closest_songs(seeds, weights, filters, top_n) # 3. results table


if __name__ == "__main__":
    main()
