"""Find Moodify labels and map them onto the song catalog."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DOWNLOADS_DIR= DATA_DIR.parent / "downloads"
MOODIFY_PATHS = [DATA_DIR / "processed" / "moodify_lyrics.parquet", DATA_DIR / "processed" / "moodify_lyrics",DOWNLOADS_DIR/"moodify_lyrics.parquet"]
CLOSEST_PATH = DATA_DIR / "processed" / "closest_songs.parquet"

MOODS = ["sad", "energetic", "calm", "happy"]
MOOD_COLORS = {
    "light": {"sad": "#2a78d6", "energetic": "#eb6834", "calm": "#1baf7a", "happy": "#eda100"},
    "dark": {"sad": "#3987e5", "energetic": "#d95926", "calm": "#199e70", "happy": "#c98500"},
}


def moodify_path():
    # Prefer processed labels, with the original download as a fallback.
    return next((path for path in MOODIFY_PATHS if path.exists()), None)


def load_moodify(path):
    return pd.read_parquet(path, columns=["version_ids", "mood"])


def track_moods(moodify):
    # Expand rows that contain multiple Spotify track IDs into one row per ID.
    songs = moodify.assign(track_id=moodify["version_ids"].str.split(",")).explode("track_id")
    return songs.drop_duplicates("track_id").set_index("track_id")["mood"]
