from .config import LRCLIB_BASE_URL, USER_AGENT, REQUEST_TIMEOUT_SEC, MAX_RETRIES
from dataclasses import dataclass
import requests
import time

API_URL = f"{LRCLIB_BASE_URL}/get"

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


@dataclass
class LyricsObject:
    status: str # "found", "instrumental", "not_found", "error"
    lyrics: str = "" # Cleaned lyrics, empty when status is not "found"

def clean_lyrics(text: str) -> str:
    pass

def fetch_lyrics(artist, track, album=None, retries=3, timeout=10):
    params = {"artist_name": artist, "track_name": track}
    # Add album to query if given
    if album:
        params["album_name"] = album
    
    for attempt in range(retries):
        try:
            response = _session.get(API_URL, params=params, timeout=timeout)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue