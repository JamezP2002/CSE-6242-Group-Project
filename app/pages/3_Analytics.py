import streamlit as st

from streamlit_app import check_qdrant, filter_options, get_client, rec


st.set_page_config(page_title="Analytics | Beyond the Beat", layout="wide")
st.title("Analytics")
st.caption("Explore the song collection used to power recommendations.")
check_qdrant()

collection = get_client().get_collection(rec.COLLECTION)
genres, (min_year, max_year) = filter_options()

points_count = collection.points_count or 0
metric_columns = st.columns(3)
metric_columns[0].metric("Songs", f"{points_count:,}")
metric_columns[1].metric("Genres", f"{len(genres):,}")
metric_columns[2].metric("Year range", f"{min_year}–{max_year}")

st.subheader("Recommendation models")
st.dataframe(
    {
        "Representation": list(rec.VECTORS.values()),
        "Role": ["Audio similarity", "Audio similarity", "Lyric similarity"],
        "Weight": ["Adjustable", "Adjustable", "Adjustable"],
    },
    hide_index=True,
    use_container_width=True,
)

st.info("Use the Similar Songs page to select seeds, adjust model weights, and apply filters.")
