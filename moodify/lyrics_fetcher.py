from .config import LRCLIB_BASE_URL, USER_AGENT, REQUEST_TIMEOUT_SEC, MAX_RETRIES
from dataclasses import dataclass
import requests
import time
import re
import unicodedata

API_URL = f"{LRCLIB_BASE_URL}/get"

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})

# For lyrics cleaning
_TIMESTAMP = re.compile(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]")
_MUSIC_NOTES = re.compile("[\u266a\u266b\u266c]")  # ♪ ♫ ♬
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


@dataclass
class LyricsObject:
    status: str # "found", "instrumental", "not_found", "error"
    lyrics: str = "" # Cleaned lyrics, empty when status is not "found"
    detail: str = "" # Error descriptions

def clean_lyrics(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES) # convert lookalike characters to standard forms
    text = _MUSIC_NOTES.sub("", text) # Get rid of music symbols
    text = _TIMESTAMP.sub("", text) # Remove timestamps if using synced lyrics
    text = text.replace("\t", " ") # Replace tab characters
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C") # Remove control and invisible characters
    text = "\n".join(re.sub(r" {2,}", " ", line).strip() for line in text.splitlines()) # clean up spaces in each line
    text = re.sub(r"\n{3,}", "\n\n", text) # remove extra blank lines
    return text.strip()
    

def fetch_lyrics(artist, track, album=None, retries=MAX_RETRIES, timeout=REQUEST_TIMEOUT_SEC):
    params = {"artist_name": artist, "track_name": track}
    # Add album to query if given
    if album:
        params["album_name"] = album
    
    detail = ""
    for attempt in range(retries):
        try:
            response = _session.get(API_URL, params=params, timeout=timeout)
        except requests.RequestException as ex:
            detail = type(ex).__name__
            time.sleep(2 ** attempt)
            continue
            
        if response.status_code == 404:
            return LyricsObject("not_found")
        if response.status_code == 200:
            data = response.json()
            if data.get("instrumental"):
                return LyricsObject("instrumental")
            text = clean_lyrics(data.get("plainLyrics") or data.get("syncedLyrics") or "")
            return LyricsObject("found", text) if text else LyricsObject("not_found")
        if response.status_code == 429 or response.status_code >= 500:
            detail = f"HTTP {response.status_code}"
            time.sleep(2 ** attempt) # server is busy
            continue
        return LyricsObject("error", detail=f"HTTP {response.status_code}") # Other status code = error
        
    return LyricsObject("error", detail=detail)
    
#if __name__ == "__main__":  # Testing purposes
    