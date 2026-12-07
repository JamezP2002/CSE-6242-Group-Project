"""Explore catalog, audio, embedding, and mood analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analytics
import mood
from streamlit_app import DEFAULT_WEIGHTS, apply_app_theme, check_qdrant, get_client, rec

st.set_page_config(page_title="Analytics | Beyond the Beat", layout="wide")
apply_app_theme()

THEME = "dark" if st.context.theme.type == "dark" else "light"
INK, SURFACE = ("#f0efec", "#0e1117") if THEME == "dark" else ("#0b0b0b", "#ffffff")
MUTED = "#898781"
SLOTS = ["#3987e5", "#d95926", "#199e70", "#c98500"] if THEME == "dark" else ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BLUE = SLOTS[0]
BLUES = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
if THEME == "dark":
    BLUES = BLUES[::-1]
DIVERGING = ["#3987e5", "#383835", "#e66767"] if THEME == "dark" else ["#2a78d6", "#f0efec", "#e34948"]
MOOD_COLORS = mood.MOOD_COLORS[THEME]

MAP_SONGS = 2000
PANELS = [*analytics.FEATURES, "tempo"]
FEATURE_NOTES = {
    "danceability": "How suitable a track is for dancing, from its tempo, rhythm and beat strength",
    "energy": "Perceived intensity and activity",
    "valence": "Musical positiveness",
    "acousticness": "Confidence that the track is acoustic",
    "instrumentalness": "Likelihood that the track has no vocals",
    "speechiness": "Presence of spoken words",
    "liveness": "Likelihood that the track was recorded live",
    "tempo": "Estimated beats per minute",
}
EMBEDDING_NOTES = {
    "vggish": "Overall sound and texture",
    "mert": "Melody, harmony and instrumentation",
    "qwen3": "Meaning of the lyrics",
}


def scale(colors):
    # Plotly colorscales use normalized positions from zero to one.
    return [[i / (len(colors) - 1), color] for i, color in enumerate(colors)]


def wash(color, alpha):
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def show(fig, height, numbers=None, top=48):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=top, b=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if SHOW_NUMBERS and numbers is not None:
        st.dataframe(numbers, width="stretch")


@st.cache_data(show_spinner="Loading Moodify labels...")
def load_moodify(path):
    return mood.load_moodify(path)


@st.cache_resource(show_spinner="Loading the catalog...")
def load_catalog(points_count, moodify_path):
    catalog = analytics.load_catalog(get_client())
    catalog["mood"] = catalog["track_id"].map(mood.track_moods(load_moodify(moodify_path))) if moodify_path else None
    return catalog


@st.cache_data(show_spinner="Loading the closest songs...")
def load_closest(modified, points_count, moodify_path):
    closest = pd.read_parquet(mood.CLOSEST_PATH, columns=["seed", "neighbor"])
    return analytics.closest_moods(load_catalog(points_count, moodify_path), closest, mood.MOODS)


@st.cache_data(show_spinner=False)
def song_map(point_ids, vector, points_count):
    return analytics.song_map(get_client(), list(point_ids), vector)


def sidebar(catalog):
    with st.sidebar:
        st.header("Filters")
        genres = st.multiselect("Genre", sorted(catalog["genre"].dropna().unique()))
        first, last = int(catalog["year"].min()), int(catalog["year"].max())
        years = st.slider("Year", first, last, (first, last))
        min_popularity = st.slider("Min popularity", 0, 100, 0)
        numbers = st.toggle("Show data tables")

    keep = pd.Series(True, index=catalog.index)
    if genres:
        keep &= catalog["genre"].isin(genres)
    if years != (first, last):
        keep &= catalog["year"].between(*years)
    if min_popularity:
        keep &= catalog["popularity"] >= min_popularity
    return (catalog if keep.all() else catalog[keep]), numbers


def ranked_bars(counts, title, total, label):
    fig = go.Figure(go.Bar(
        x=counts.to_numpy(), y=counts.index, orientation="h",
        marker=dict(color=BLUE, cornerradius=4),
        text=[f"{count:,} ({count / total:.0%})" if count / total >= 0.01 else f"{count:,}" for count in counts],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:,} songs<extra></extra>",
    ))
    fig.update_layout(title=title, bargap=0.3)
    fig.update_xaxes(range=[0, counts.max() * 1.3], showticklabels=False, showgrid=False)
    fig.update_yaxes(autorange="reversed")
    show(fig, 70 + 30 * len(counts), counts.rename_axis(label).rename("Songs"))


def year_chart(songs):
    years = songs["year"].dropna().astype(int)
    counts = years.value_counts().reindex(range(years.min(), years.max() + 1), fill_value=0)
    fig = go.Figure(go.Scatter(
        x=counts.index, y=counts.to_numpy(), mode="lines", line=dict(color=BLUE, width=2),
        fill="tozeroy", fillcolor=wash(BLUE, 0.12), hovertemplate="%{x}: %{y:,} songs<extra></extra>",
    ))
    fig.update_layout(title="Songs by release year")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(rangemode="tozero")
    show(fig, 320, counts.rename_axis("Year").rename("Songs"))
    st.caption(f"Median release year: {int(years.median())}")


def popularity_chart(songs):
    popularity = songs["popularity"].dropna()
    counts, edges = np.histogram(popularity, bins=np.arange(0, 105, 5))
    labels = [f"{low}–{low + 4}" for low in edges[:-2]] + ["95–100"]
    fig = go.Figure(go.Bar(
        x=edges[:-1] + 2.5, y=counts, width=4.4, customdata=labels, marker=dict(color=BLUE, cornerradius=3),
        hovertemplate="Popularity %{customdata}: %{y:,} songs<extra></extra>",
    ))
    fig.update_layout(title="Songs by Spotify popularity")
    fig.update_xaxes(title_text="Spotify popularity (0–100)", range=[0, 100], showgrid=False)
    show(fig, 320, pd.Series(counts, index=pd.Index(labels, name="Popularity"), name="Songs"))
    st.caption(f"{(popularity < 25).mean():.0%} of songs score below 25 and {(popularity >= 75).mean():.1%} score 75 or above")


def catalog_tab(songs):
    # Summarize catalog composition and release trends.
    left, right = st.columns(2)
    with left:
        year_chart(songs)
    with right:
        popularity_chart(songs)

    left, right = st.columns(2)
    with left:
        genres = songs["genre"].value_counts()
        ranked_bars(genres.head(12), "Top genres by song count", len(songs), "Genre")
    with right:
        ranked_bars(songs["first_artist"].value_counts().head(12), "Top artists by song count", len(songs), "Artist")


def feature_histograms(songs):
    fig = make_subplots(rows=2, cols=4, subplot_titles=[panel.capitalize() for panel in PANELS], horizontal_spacing=0.05, vertical_spacing=0.2)
    for i, panel in enumerate(PANELS):
        edges = np.arange(40, 230, 10) if panel == "tempo" else np.linspace(0, 1, 21)
        counts, _ = np.histogram(songs[panel].dropna(), bins=edges)
        fig.add_trace(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts / max(counts.sum(), 1), width=np.diff(edges) * 0.86,
            customdata=[f"{low:g}–{high:g}" for low, high in zip(edges[:-1].round(2), edges[1:].round(2))],
            marker=dict(color=BLUE), hovertemplate=f"{panel.capitalize()} %{{customdata}}: %{{y:.1%}} of songs<extra></extra>",
        ), row=i // 4 + 1, col=i % 4 + 1)
    fig.update_layout(title="Audio feature distributions", showlegend=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(tickformat=".0%", nticks=4)
    spread = songs[PANELS].describe().T[["25%", "50%", "75%", "mean"]].round(2)
    spread = spread.rename(index=str.capitalize, columns={"25%": "25th percentile", "50%": "Median", "75%": "75th percentile", "mean": "Mean"})
    show(fig, 470, spread, top=90)


def genre_profile(songs):
    top = songs["genre"].value_counts().head(12).index
    means = songs[songs["genre"].isin(top)].groupby("genre")[PANELS].mean().reindex(top)
    relative = (means - songs[PANELS].mean()) / songs[PANELS].std()
    text = means.round(2).astype(str)
    text["tempo"] = means["tempo"].round().map("{:.0f}".format)
    fig = go.Figure(go.Heatmap(
        z=relative.to_numpy(), x=[panel.capitalize() for panel in PANELS], y=top, colorscale=scale(DIVERGING),
        zmin=-1.5, zmax=1.5, xgap=2, ygap=2, text=text.to_numpy(), texttemplate="%{text}", textfont=dict(color=INK, size=11),
        colorbar=dict(tickvals=[-1.5, 0, 1.5], ticktext=["Below average", "Average", "Above average"], thickness=10, len=0.8),
        hovertemplate="%{y}, %{x}: %{text} on average<extra></extra>",
    ))
    fig.update_layout(title="Genre averages compared with the full catalog")
    fig.update_xaxes(side="bottom", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    show(fig, 460, means.round(2).rename(columns=str.capitalize).rename_axis("Genre"))


def feature_trends(songs):
    by_year = songs.dropna(subset=["year"]).groupby("year")
    means = by_year[PANELS].mean()[by_year.size() >= 50]
    if len(means) < 2:
        return
    fig = make_subplots(rows=2, cols=4, subplot_titles=[panel.capitalize() for panel in PANELS], shared_xaxes=True, horizontal_spacing=0.05, vertical_spacing=0.14)
    for i, panel in enumerate(PANELS):
        fig.add_trace(go.Scatter(
            x=means.index, y=means[panel], mode="lines", line=dict(color=BLUE, width=2),
            hovertemplate=f"%{{x}}: average {panel} %{{y:.2f}}<extra></extra>",
        ), row=i // 4 + 1, col=i % 4 + 1)
    fig.update_layout(title="Audio features by release year", showlegend=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(nticks=4)
    show(fig, 470, means.round(2).rename(columns=str.capitalize).rename_axis("Year"), top=90)
    st.caption("Years with at least 50 songs")


def sound_tab(songs):
    feature_histograms(songs)
    with st.expander("About the audio features"):
        st.markdown("\n".join(f"- **{panel.capitalize()}**: {note}" for panel, note in FEATURE_NOTES.items()))

    genre_profile(songs)
    feature_trends(songs)


def song_map_chart(songs, catalog):
    st.subheader("Song map")
    genres = songs["genre"].value_counts().index
    highlight = st.columns(2)[0].selectbox("Highlight genre", genres)

    points = songs.sample(min(MAP_SONGS, len(songs)), random_state=6242)
    if len(points) < 50:
        st.info("Too few songs match the filters to draw the map.")
        return
    labels = points["name"] + " · " + points["first_artist"].fillna("") + "<br>" + points["genre"].fillna("no genre")
    picked = (points["genre"] == highlight).to_numpy()
    groups = [
        ("Other songs", ~picked, dict(color=MUTED, size=4, opacity=0.35)),
        (str(highlight), picked, dict(color=BLUE, size=6, line=dict(color=SURFACE, width=1))),
    ]

    fig = make_subplots(rows=1, cols=len(rec.VECTORS), subplot_titles=list(rec.VECTORS.values()), horizontal_spacing=0.06)
    with st.spinner("Computing the song map..."):
        for col, vector in enumerate(rec.VECTORS, start=1):
            layout, explained = song_map(tuple(points.index), vector, len(catalog))
            for name, group, marker in groups:
                fig.add_trace(go.Scattergl(
                    x=layout[group, 0], y=layout[group, 1], mode="markers", name=name, legendgroup=name, showlegend=col == 1,
                    marker=marker, text=labels[group], hovertemplate="%{text}<extra></extra>",
                ), row=1, col=col)
            fig.update_xaxes(title_text=f"PC1 ({explained[0]:.0%})", row=1, col=col)
            fig.update_yaxes(title_text=f"PC2 ({explained[1]:.0%})", row=1, col=col)
    fig.update_layout(
        title=f"PCA of each embedding for {len(points):,} songs",
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="right", x=1, traceorder="reversed"),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    show(fig, 440, top=90)
    st.caption(
        "Each panel plots the same songs on the first two principal components of one embedding. "
        "Axis labels give the share of variance each component explains."
    )


def embeddings_tab(songs, catalog):
    # Compare embedding dimensions and visualize songs in each embedding space.
    st.write(
        "Each song has three embeddings, two from its audio and one from its lyrics. "
        "Recommendations combine the similarity scores from all three."
    )
    sizes = analytics.vector_sizes(get_client())
    st.dataframe(
        pd.DataFrame({
            "Embedding": list(rec.VECTORS.values()),
            "Captures": [EMBEDDING_NOTES[name] for name in rec.VECTORS],
            "Dimensions": [sizes[name] for name in rec.VECTORS],
            "Default weight": [DEFAULT_WEIGHTS[name] for name in rec.VECTORS],
        }),
        hide_index=True, width="stretch",
    )
    song_map_chart(songs, catalog)


def mood_mix_chart(everything, ours):
    rows = {"All Moodify songs": everything.value_counts(normalize=True), "Catalog songs with a label": ours.value_counts(normalize=True)}
    fig = go.Figure()
    for name in mood.MOODS:
        shares = [rows[row].get(name, 0) for row in rows]
        fig.add_trace(go.Bar(
            x=shares, y=list(rows), orientation="h", name=name.capitalize(),
            marker=dict(color=MOOD_COLORS[name], line=dict(color=SURFACE, width=2)),
            text=[f"{share:.0%}" if share >= 0.05 else "" for share in shares], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#0b0b0b" if (name, THEME) == ("happy", "light") else "#ffffff"),
            hovertemplate=f"%{{y}}: %{{x:.1%}} {name}<extra></extra>",
        ))
    fig.update_layout(
        title="Mood mix: catalog matches and all of Moodify", barmode="stack", bargap=0.35,
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, traceorder="normal"),
    )
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=False)
    fig.update_yaxes(autorange="reversed")
    show(fig, 220, pd.DataFrame(rows).reindex(mood.MOODS).fillna(0).map("{:.1%}".format).rename(index=str.capitalize).rename_axis("Mood"))


def mood_matrix(pairs):
    shares = pairs.div(pairs.sum(axis=1), axis=0).fillna(0)
    rows = [f"{name} ({count:,} pairs)" for name, count in pairs.sum(axis=1).items()]
    fig = go.Figure(go.Heatmap(
        z=shares.to_numpy(), x=shares.columns, y=rows, zmin=0, zmax=1, colorscale=scale(BLUES),
        xgap=2, ygap=2, showscale=False, customdata=[[name] * len(shares.columns) for name in shares.index],
        hovertemplate="%{z:.0%} of the closest songs to %{customdata} songs are %{x}<extra></extra>",
    ))
    for row, (_, cells) in zip(rows, shares.iterrows()):
        for name, share in cells.items():
            light_cell = share < 0.5 if THEME == "light" else share > 0.5
            fig.add_annotation(x=name, y=row, text=f"{share:.0%}", showarrow=False, font=dict(color="#0b0b0b" if light_cell else "#ffffff"))
    fig.update_layout(title="Seed mood and closest-song mood")
    fig.update_xaxes(title_text="Closest song's mood", side="bottom", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    numbers = shares.map("{:.1%}".format).rename(index=str.capitalize, columns=str.capitalize)
    show(fig, 360, numbers.rename_axis(index="Seed mood", columns="Closest song's mood"))


def moodify_tab(songs, catalog):
    # Compare independent Moodify labels with the moods of nearest neighbors.
    st.write(
        "[Moodify](https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset) labels Spotify tracks as "
        "**sad**, **energetic**, **calm** or **happy**. The recommender does not use these labels, which makes "
        "them an independent measure of how well recommendations preserve mood."
    )
    if MOODIFY is None:
        st.info("Moodify labels are not available.")
        return

    moodify = load_moodify(MOODIFY)
    labeled = songs[songs["mood"].notna()]
    tiles = st.columns(3)
    tiles[0].metric("Moodify songs", f"{len(moodify):,}")
    tiles[1].metric("Catalog songs with a label", f"{len(labeled):,}", f"{len(labeled) / len(songs):.0%} of catalog", delta_color="off", delta_arrow="off")
    tiles[2].metric("Catalog songs without a label", f"{len(songs) - len(labeled):,}")
    if labeled.empty:
        st.warning("No songs matching the filters have a Moodify label.")
        return
    mood_mix_chart(moodify["mood"], labeled["mood"])

    st.subheader("Mood of the closest songs")
    if not mood.CLOSEST_PATH.exists():
        st.info("Closest songs are not available.")
        return
    counts = load_closest(mood.CLOSEST_PATH.stat().st_mtime, len(catalog), MOODIFY)
    counts = counts[counts.index.isin(labeled.index)]
    pairs = analytics.mood_pairs(labeled["mood"], counts, mood.MOODS)
    total = int(pairs.to_numpy().sum())
    if not total:
        st.warning("No labeled pairs match the filters.")
        return
    same = np.trace(pairs.to_numpy()) / total
    label_mix = catalog["mood"].value_counts(normalize=True).reindex(mood.MOODS, fill_value=0)
    chance = (pairs.sum(axis=1) * label_mix).sum() / total

    left, right = st.columns(2)
    with left:
        st.metric("Closest songs with the same mood", f"{same:.0%}", f"{chance:.0%} for random picks", delta_color="off", delta_arrow="off")
        st.metric("Pairs compared", f"{total:,}", f"from {len(counts):,} labeled songs", delta_color="off", delta_arrow="off")
        st.caption(
            f"Each labeled song is used as a seed and paired with its {analytics.CLOSEST_PER_SEED} closest songs at the default weights. "
            "A pair is compared when the closest song also has a Moodify label."
        )
    with right:
        mood_matrix(pairs)
        st.caption("Rows sum to 100%. Diagonal cells are closest songs with the seed's mood.")

    st.caption(
        "Moodify labels are predicted from Spotify audio features. "
        "Calm songs are underrepresented because few calm Moodify tracks have lyrics."
    )


# Load the filtered catalog once, then render only the selected analysis tab.
st.markdown(
    """
    <section class="beat-page-hero">
        <div class="eyebrow">Inside the sound</div>
        <h1>Analytics</h1>
        <p>Explore the catalog, compare audio features, and see how sound, lyrics, and mood connect.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
check_qdrant()

points_count = get_client().count(rec.COLLECTION, exact=True).count
if not points_count:
    st.info("No songs are available.")
    st.stop()

MOODIFY = str(mood.moodify_path()) if mood.moodify_path() else None
catalog = load_catalog(points_count, MOODIFY)
songs, SHOW_NUMBERS = sidebar(catalog)
if songs.empty:
    st.warning("No songs match the current filters.")
    st.stop()

tiles = st.columns(5)
tiles[0].metric("Songs", f"{len(songs):,}")
tiles[1].metric("Artists", f"{songs['first_artist'].nunique():,}")
tiles[2].metric("Genres", f"{songs['genre'].nunique():,}")
tiles[3].metric("Release years", f"{songs['year'].min():.0f}–{songs['year'].max():.0f}")
tiles[4].metric("Median popularity", f"{songs['popularity'].median():.0f}")
if len(songs) < len(catalog):
    st.caption(f"{len(songs):,} of {len(catalog):,} songs match the filters")

catalog_view, sound_view, embeddings_view, moodify_view = st.tabs(["Catalog", "Sound", "Embeddings", "Moodify comparison"], on_change="rerun", key="analytics_tab")
if catalog_view.open:
    with catalog_view:
        catalog_tab(songs)
if sound_view.open:
    with sound_view:
        sound_tab(songs)
if embeddings_view.open:
    with embeddings_view:
        embeddings_tab(songs, catalog)
if moodify_view.open:
    with moodify_view:
        moodify_tab(songs, catalog)
