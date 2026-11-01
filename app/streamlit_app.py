# basic start to ensure streamlit works. we can work from here
import os

import streamlit as st
from qdrant_client import QdrantClient

QDRANT_URL = os.getenv("QDRANT_URL","http://localhost:6333")
AUDIO_COLLECTION = "audio_embeddings"
LYRIC_COLLECTION = "lyric_embeddings"

st.set_page_config(page_title="Beyond the Beat")


@st.cache_resource
def get_client():
    return QdrantClient(url=QDRANT_URL)


st.title("Beyond the Beat")
st.caption("Placeholder... checks that the app can reach qdrant")



try:
    collections = [c.name for c in get_client().get_collections().collections]
except Exception as ex:
    st.error(f"Cannot reach qdrant at {QDRANT_URL}: {ex}")
    st.stop()

st.success(f"Connected to qdrant at {QDRANT_URL}")

for collection in (AUDIO_COLLECTION, LYRIC_COLLECTION):
    if collection in collections:
        count = get_client().count(collection_name=collection, exact=True).count
        st.write(f"Collection `{collection}` has {count:,} songs.")
    else:
        st.info(f"Collection `{collection}` doesn't exist yet. Run the ingest step to create it.")

if collections:
    if st.button("Refresh collection stats"):
        st.rerun()
    st.write("Collections in Qdrant:", collections)
