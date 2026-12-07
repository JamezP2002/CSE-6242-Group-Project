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
DEFAULT_WEIGHTS = {"vggish": 1.0, "mert": 0.25, "qwen3": 0.25} # sound leads. MERT and lyrics fine-tune the order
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


def random_songs(count: int = 3, features: tuple[tuple[str, float, float], ...] = ()) -> pd.DataFrame:
    return rec.random_songs(get_client(), count, features)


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
        apply_app_theme()
        st.markdown(
            """
            <section class="beat-page-hero">
                <div class="eyebrow">Your next favorite track</div>
                <h1>Similar songs</h1>
                <p>Pick songs you love or describe a lyric, then tune the sound to find your next connection.</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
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
  
MOODS = {
    "Positive": (("valence", 0.65, 1.0), ("energy", 0.6, 1.0)),
    "Chill": (("valence", 0.4, 0.8), ("energy", 0.0, 0.45)),
    "Dark": (("valence", 0.0, 0.35), ("energy", 0.0, 0.5)),
    "Energetic": (("energy", 0.75, 1.0),),
    "Study": (("energy", 0.2, 0.55), ("acousticness", 0.5, 1.0), ("valence", 0.3, 0.7)),
    "Danceable": (("danceability", 0.75, 1.0), ("energy", 0.7, 1.0)),
    "Natural": (("acousticness", 0.7, 1.0), ("energy", 0.0, 0.55)),
    
}

def use_mood_seeds(selected: pd.DataFrame) -> None:
    if "seeds" not in st.session_state:
        st.session_state.seeds = []
        st.session_state.seed_labels = {}
    add_seeds(selected)
    st.switch_page("pages/2_Similar_Songs.py")


def mood_discov() -> None:
    # Mood presets become audio-feature filters for a fresh batch of songs.
    st.divider()
    st.subheader("Discover Songs by Mood")
    st.caption("Get 10 random tracks that fit your current vibe, and you can select any suggestions to find more similar songs!")

    col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
    with col1:
        mood = st.selectbox("Pick a mood", list(MOODS.keys()))
    with col2:
        shuffle = st.button("Shuffle for New Songs", use_container_width=True)

    if shuffle or "mood_songs" not in st.session_state or st.session_state.get("last_mood") != mood:
        check_qdrant()
        st.session_state.mood_songs = random_songs(count=10, features=MOODS[mood])
        st.session_state.last_mood = mood
        st.session_state.mood_batch_id = st.session_state.get("mood_batch_id", 0) + 1

    songs = st.session_state.mood_songs
    if songs.empty:
        st.info("No songs matching that mood.")
        return

    table = st.dataframe(
        with_spotify_link(songs)[list(SONG_COLUMNS)],
        column_config=SONG_COLUMNS,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=f"mood_table_{st.session_state.mood_batch_id}",
    )

    selected = songs.iloc[table.selection.rows]
    btn_label = f"Find similar to {len(selected)} selected" if len(selected) else "Select songs above to use as seeds"
    if st.button(btn_label, type="primary", disabled=selected.empty):
        use_mood_seeds(selected)


def submit_feedback() -> None:
    current = st.session_state.get("testing_current")
    if current is None:
        st.error("Run a recommendation before submitting feedback.")
        return
    # Save the setup and rating together so each test can be reproduced.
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


def apply_app_theme() -> None:
    # Shared styles keep the discovery and analytics pages visually consistent.
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
            --beat-ink: #f7f7fb;
            --beat-muted: #a7a9c2;
            --beat-purple: #9b7bff;
            --beat-pink: #f476c8;
            --beat-panel: rgba(255, 255, 255, 0.065);
        }

        .stApp {
            background:
                radial-gradient(circle at 8% 12%, rgba(155, 123, 255, 0.19), transparent 28rem),
                radial-gradient(circle at 92% 18%, rgba(244, 118, 200, 0.12), transparent 24rem),
                linear-gradient(135deg, #0b0b17 0%, #111126 52%, #0c0c18 100%);
            color: var(--beat-ink);
            font-family: 'DM Sans', sans-serif;
        }

        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1320px; padding: 2.5rem 2rem 5rem; }
        h1, h2, h3 { color: var(--beat-ink); font-family: 'Space Grotesk', sans-serif; }
        p, [data-testid="stCaptionContainer"] { color: var(--beat-muted); }

        [data-testid="stSidebar"] {
            background: rgba(13, 13, 28, 0.94);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stMetric"] {
            background: var(--beat-panel);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 16px;
            padding: 1rem 1.15rem;
        }
        [data-testid="stMetricLabel"] { color: var(--beat-muted); }
        [data-testid="stMetricValue"] {
            color: var(--beat-ink);
            font-family: 'Space Grotesk', sans-serif;
        }

        .stButton > button, [data-testid="stPageLink"] a {
            border-radius: 12px;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton > button:hover, [data-testid="stPageLink"] a:hover {
            border-color: rgba(198, 180, 255, 0.7);
            box-shadow: 0 8px 26px rgba(104, 75, 181, 0.2);
            transform: translateY(-2px);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(100deg, #8665ee, #c45bb9);
            border: 0;
            color: white;
        }

        [data-baseweb="select"] > div, [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            background: rgba(255, 255, 255, 0.055);
            border-color: rgba(255, 255, 255, 0.15);
            border-radius: 10px;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            overflow: hidden;
        }
        [data-testid="stPlotlyChart"] {
            background: rgba(255, 255, 255, 0.025);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 16px;
            padding: 0.4rem;
        }

        .stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
        .stTabs [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.045);
            border-radius: 10px 10px 0 0;
            color: var(--beat-muted);
            padding: 0.65rem 1rem;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(155, 123, 255, 0.16);
            color: var(--beat-ink);
        }

        .beat-page-hero {
            animation: beat-rise 0.65s ease-out both;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 1.8rem;
            padding: 1rem 0 1.5rem;
        }
        .beat-page-hero .eyebrow {
            color: var(--beat-pink);
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.17em;
            text-transform: uppercase;
        }
        .beat-page-hero h1 {
            font-size: clamp(2.4rem, 5vw, 4rem);
            letter-spacing: -0.055em;
            line-height: 1;
            margin: 0.7rem 0 0.55rem;
        }
        .beat-page-hero p {
            color: var(--beat-muted);
            font-size: 1rem;
            margin: 0;
        }
        @keyframes beat-rise {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (max-width: 700px) {
            .block-container { padding: 1.5rem 1rem 3rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def homepage() -> None:
    # The landing page links into discovery, analytics, and mood browsing.
    st.set_page_config(page_title="Beyond the Beat", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
            --beat-ink: #f7f7fb;
            --beat-muted: #a7a9c2;
            --beat-purple: #9b7bff;
            --beat-pink: #f476c8;
            --beat-panel: rgba(255, 255, 255, 0.07);
        }

        .stApp {
            background:
                radial-gradient(circle at 8% 12%, rgba(155, 123, 255, 0.22), transparent 28rem),
                radial-gradient(circle at 92% 18%, rgba(244, 118, 200, 0.14), transparent 24rem),
                linear-gradient(135deg, #0b0b17 0%, #111126 52%, #0c0c18 100%);
            color: var(--beat-ink);
            font-family: 'DM Sans', sans-serif;
        }

        [data-testid="stSidebar"] {
            display: none;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1180px;
            padding: 3rem 2rem 5rem;
        }

        .beat-hero {
            animation: beat-rise 0.8s ease-out both;
            padding: 3.5rem 0 2.5rem;
            position: relative;
        }

        .beat-kicker {
            color: var(--beat-pink);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.18em;
            text-transform: uppercase;
        }

        .beat-hero h1 {
            color: var(--beat-ink);
            font-family: 'Space Grotesk', sans-serif;
            font-size: clamp(3.2rem, 8vw, 6.8rem);
            letter-spacing: -0.07em;
            line-height: 0.92;
            margin: 0.9rem 0 1.4rem;
            max-width: 820px;
        }

        .beat-hero h1 span {
            background: linear-gradient(100deg, #fff 20%, #c7b7ff 58%, #f476c8 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }

        .beat-hero p {
            color: var(--beat-muted);
            font-size: 1.15rem;
            line-height: 1.7;
            max-width: 620px;
        }

        .beat-orbit {
            border: 1px solid rgba(198, 180, 255, 0.25);
            border-radius: 50%;
            height: 170px;
            position: absolute;
            right: 7%;
            top: 4rem;
            width: 170px;
            animation: beat-float 5s ease-in-out infinite;
        }

        .beat-orbit::before,
        .beat-orbit::after {
            border-radius: 50%;
            content: "";
            position: absolute;
        }

        .beat-orbit::before {
            background: linear-gradient(135deg, var(--beat-purple), var(--beat-pink));
            box-shadow: 0 0 55px rgba(155, 123, 255, 0.75);
            height: 82px;
            left: 43px;
            top: 43px;
            width: 82px;
        }

        .beat-orbit::after {
            border: 1px solid rgba(244, 118, 200, 0.55);
            height: 235px;
            left: -34px;
            top: -34px;
            transform: rotate(38deg);
            width: 235px;
        }

        .beat-label {
            color: var(--beat-muted);
            font-size: 0.78rem;
            letter-spacing: 0.12em;
            margin: 1.5rem 0 0.8rem;
            text-transform: uppercase;
        }

        .beat-card {
            animation: beat-rise 0.8s ease-out both;
            background: var(--beat-panel);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 18px;
            min-height: 150px;
            padding: 1.4rem;
            transition: border-color 0.25s ease, transform 0.25s ease, background 0.25s ease;
        }

        .beat-card:hover {
            background: rgba(255, 255, 255, 0.1);
            border-color: rgba(198, 180, 255, 0.55);
            transform: translateY(-5px);
        }

        .beat-card .icon {
            color: #c7b7ff;
            font-size: 1.7rem;
        }

        .beat-card h3 {
            color: var(--beat-ink);
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.1rem;
            margin: 0.7rem 0 0.4rem;
        }

        .beat-card p {
            color: var(--beat-muted);
            font-size: 0.9rem;
            line-height: 1.5;
            margin: 0;
        }

        .beat-section {
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            margin-top: 3.2rem;
            padding-top: 2rem;
        }

        @keyframes beat-rise {
            from { opacity: 0; transform: translateY(18px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes beat-float {
            0%, 100% { transform: translateY(0) rotate(0deg); }
            50% { transform: translateY(-14px) rotate(8deg); }
        }

        @media (max-width: 700px) {
            .block-container { padding: 2rem 1rem 4rem; }
            .beat-hero { padding-top: 2rem; }
            .beat-orbit { opacity: 0.35; right: 0; top: 1rem; transform: scale(0.7); }
            .beat-hero h1 { font-size: 3.6rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <section class="beat-hero">
            <div class="beat-orbit"></div>
            <div class="beat-kicker">Audio intelligence for curious listeners</div>
            <h1>Find the music<br><span>that feels like you.</span></h1>
            <p>
                Go beyond genres and playlists. Blend the sound, lyrics, and mood of
                songs you love to uncover your next favorite track.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    cta_left, cta_middle = st.columns(2, gap="medium")
    with cta_left:
        st.page_link(
            "pages/2_Similar_Songs.py",
            label="Start discovering",
            icon=":material/arrow_forward:",
            use_container_width=True,
        )
    with cta_middle:
        st.page_link(
            "pages/3_Analytics.py",
            label="Explore the data",
            icon=":material/insights:",
            use_container_width=True,
        )
    st.markdown('<div class="beat-label">Built around how music actually feels</div>', unsafe_allow_html=True)
    feature_columns = st.columns(3, gap="medium")
    features = (
        ("◉", "Sound, not labels", "Audio embeddings capture the texture, energy, and character of every track."),
        ("✦", "Lyrics with feeling", "Blend lyrical meaning with sound to make recommendations more personal."),
        ("↗", "Your taste, tuned", "Adjust what matters to you and see exactly why each song matches."),
    )
    for column, (icon, title, description) in zip(feature_columns, features):
        with column:
            st.markdown(
                f"""
                <article class="beat-card">
                    <div class="icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </article>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="beat-section">', unsafe_allow_html=True)
    mood_discov()

if __name__ == "__main__":
    homepage()
