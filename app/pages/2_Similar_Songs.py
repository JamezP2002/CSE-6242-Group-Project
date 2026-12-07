"""Configure and render the song discovery page."""

import streamlit as st

from streamlit_app import similar_songs_page


# Share the common recommendation UI with the homepage and testing page.
st.set_page_config(page_title="Similar Songs | Beyond the Beat", layout="wide")
similar_songs_page()
