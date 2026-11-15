"""search songs, pick seeds, weight the embeddings and get the closest songs"""

from __future__ import annotations

import os
import random
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

import recommender as rec

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333") # docker sets it to http://qdrant:6333
DEFAULT_WEIGHTS = {"vggish": 1.0, "mert": 0.5, "qwen3": 0.5}
SPOTIFY_TRACK_URL = "https://open.spotify.com/track/"
LYRICS_MODEL = "Qwen/Qwen3-Embedding-0.6B"
LYRICS_PROMPT = "Instruct: find song based on the description\nQuery:" # qwen3 wants an instruction on the query side only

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
SCORE_COLUMN = st.column_config.NumberColumn("Score", format="%.2f", help="higher = closer to what you picked")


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


def random_songs(count: int = 3) -> pd.DataFrame:
    return rec.random_songs(get_client(), count)


@st.cache_resource(show_spinner="Loading the lyrics model. The first time it downloads about 1.2 GB...")
def lyrics_model():
    from sentence_transformers import SentenceTransformer # heavy import, only when someone types lyrics text
    return SentenceTransformer(LYRICS_MODEL, device="cpu")


@st.cache_data(show_spinner="Finding songs...")
def recommend(seed_ids: tuple[str, ...], weights: tuple[tuple[str, float], ...], filters: rec.Filters, top_n: int, text: str = "") -> pd.DataFrame:
    text_query = lyrics_model().encode(text, prompt=LYRICS_PROMPT,normalize_embeddings=True).tolist() if text else None # text -> same space as the lyrics
    return rec.recommend(get_client(), list(seed_ids), dict(weights), filters, top_n, text_query)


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
        exists = get_client().collection_exists(rec.COLLECTION) # also true for the songs alias
    except Exception as ex:
        st.error(f"Can't reach qdrant at {QDRANT_URL}: {ex}")
        st.stop()
    if not exists:
        st.info("No songs yet. Run the ingest first")
        st.stop()


def sidebar(weight_defaults: dict[str, float] | None = None, widget_prefix: str = "") -> tuple[dict[str, float], rec.Filters, int]:
    genre_options, (min_year, max_year) = filter_options()
    weight_defaults = weight_defaults or DEFAULT_WEIGHTS
    with st.sidebar:
        st.header("Weights")
        weights = {
            name: st.slider(
                label,
                0.0,
                1.0,
                weight_defaults[name],
                0.05,
                key=f"{widget_prefix}weight_{name}",
            )
            for name, label in rec.VECTORS.items()
        }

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


def seed_box(show_text: bool = True) -> tuple[list[str], str]:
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

    text = ""
    if show_text: # not on the testing page
        text = st.text_input("Lyrics about (optional)", placeholder="missing home").strip()
        st.caption("Changes the lyrics part only. Without seeds only the lyrics are used")
    return seeds, text


def closest_songs(
    seeds: list[str],
    weights: dict[str, float],
    filters: rec.Filters,
    top_n: int,
    text: str = "",
    testing_mode: bool = False,
) -> None:
    st.subheader("3. Similar songs")
    if not seeds and not text:
        st.info("Add a seed or describe the lyrics to see similar songs")
        return
    active = [name for name, weight in weights.items() if weight > 0 and (seeds or name == "qwen3")] # only the vectors we use. text alone only has lyrics
    if not active:
        st.warning("Turn up the lyrics weight" if not seeds else "Turn up at least one weight")
        return

    if text:
        lyrics_model() # loads it here first so its own message shows (the first time it downloads it)
    recommendations = recommend(tuple(seeds), tuple(weights.items()), filters, top_n, text)
    if testing_mode:
        st.session_state.testing_current = {
            "seed_ids": seeds,
            "seed_labels": [st.session_state.seed_labels.get(seed, seed) for seed in seeds],
            "weights": weights,
            "recommendations": recommendations.to_dict("records"),
        }
    if recommendations.empty:
        st.warning("No songs match these filters")
        return

    vector_columns = {name: st.column_config.NumberColumn(rec.VECTORS[name], format="%.2f", help="similarity to what you picked") for name in active}
    st.dataframe(
        with_spotify_link(recommendations)[["score", *SONG_COLUMNS, *active]],
        column_config={"score": SCORE_COLUMN, **SONG_COLUMNS, **vector_columns},
        hide_index=True,
    )


def similar_songs_page(
    weight_defaults: dict[str, float] | None = None,
    widget_prefix: str = "",
    show_feedback: bool = False,
    show_title: bool = True,
) -> None:
    if show_title:
        st.title("Beyond the Beat")
        st.caption("Pick songs you like or describe the lyrics, and find similar ones")
    check_qdrant() # stops here if qdrant or the songs collection is missing

    if "seeds" not in st.session_state: # first run
        st.session_state.seeds = []
        st.session_state.seed_labels = {}

    weights, filters, top_n = sidebar(weight_defaults, widget_prefix) # weights, filters and number of results
    search_box() # 1. search and add seeds
    seeds, text = seed_box(show_text=not show_feedback) # 2. the seeds so far + optional lyrics text
    closest_songs(seeds, weights, filters, top_n, text, testing_mode=show_feedback) # 3. results table
    if show_feedback:
        feedback_box()


def random_weights() -> dict[str, float]:
    return {name: round(random.uniform(0.0, 1.0), 2) for name in rec.VECTORS}


def submit_feedback() -> None:
    current = st.session_state.get("testing_current")
    if current is None:
        st.error("Run a recommendation before submitting feedback.")
        return
    st.session_state.test_log.append(
        {
            "test_number": st.session_state.test_count + 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "weights": current["weights"],
            "seed_ids": current["seed_ids"],
            "seeds": current["seed_labels"],
            "recommendations": current["recommendations"],
            "accuracy": st.session_state.testing_accuracy,
        }
    )
    st.session_state.test_count += 1
    st.session_state.test_weights = random_weights()
    for name, weight in st.session_state.test_weights.items():
        st.session_state[f"testing_weight_{name}"] = weight
    st.session_state.testing_current = None
    recommend.clear()
    st.rerun()


def feedback_box() -> None:
    st.divider()
    st.subheader("Rate recommendation accuracy")
    st.slider("Accuracy", 0, 10, 5, key="testing_accuracy")
    st.button(
        "Submit accuracy",
        on_click=submit_feedback,
        type="primary",
        use_container_width=True,
    )


def homepage() -> None:
    st.set_page_config(page_title="Beyond the Beat", layout="wide")
    st.title("Beyond the Beat")
    st.subheader("Discover your next favorite song")
    st.write(
        "Explore songs using audio and lyric embeddings, tune the importance of each "
        "representation, and compare the results with your preferences."
    )
    st.page_link("pages/2_Similar_Songs.py", label="Find similar songs", icon=":material/music_note:")
    st.page_link("pages/3_Analytics.py", label="View analytics", icon=":material/insights:")
    st.page_link("pages/4_Testing.py", label="Try testing page", icon=":material/science:")


if __name__ == "__main__":
    homepage()
