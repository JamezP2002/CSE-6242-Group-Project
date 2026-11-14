import ast
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from .ratelimit import RateLimiter

SPOTIFY_API = os.getenv("SPOTIFY_API_URL", "https://api.spotify.com/v1")
SPOTIFY_TOKEN_URL = os.getenv("SPOTIFY_TOKEN_URL", "https://accounts.spotify.com/api/token")

META_COLUMNS = ["track_id", "status", "track_name", "artists", "primary_artist", "album",
                "release_date", "spotify_duration_ms", "explicit", "popularity"]


class SpotifyClient:
    def __init__(self, client_id=None, client_secret=None, rate=5.0, max_retries=5):
        self.client_id = client_id or os.getenv("SPOTIFY_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("SPOTIFY_CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            raise RuntimeError("set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET")
        self.session = requests.Session()
        self.limiter = RateLimiter(rate)
        self.max_retries = max_retries
        self.token = None
        self.token_expires = 0
        self.batch_ok = True

    def _auth(self):
        r = self.session.post(SPOTIFY_TOKEN_URL, data={"grant_type": "client_credentials"},
                              auth=(self.client_id, self.client_secret), timeout=15)
        r.raise_for_status()
        body = r.json()
        self.token = body["access_token"]
        self.token_expires = time.time() + body.get("expires_in", 3600) - 60

    def _get(self, path, params=None):
        for attempt in range(self.max_retries):
            if time.time() > self.token_expires:
                self._auth()
            self.limiter.wait()
            try:
                r = self.session.get(f"{SPOTIFY_API}{path}", params=params, timeout=15,
                                     headers={"Authorization": f"Bearer {self.token}"})
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 401:
                self.token_expires = 0
                continue
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", 2 ** attempt)) + 1)
                continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            return r
        return None

    def tracks(self, ids):
        if self.batch_ok and len(ids) > 1:
            r = self._get("/tracks", {"ids": ",".join(ids)})
            if r is not None and r.status_code == 200:
                found = {t["id"]: t for t in r.json().get("tracks", []) if t}
                return {i: found.get(i) for i in ids}
            if r is not None and r.status_code in (403, 404):
                self.batch_ok = False
        out = {}
        for i in ids:
            r = self._get(f"/tracks/{i}")
            if r is None:
                out[i] = "error"
            elif r.status_code == 200:
                out[i] = r.json()
            elif r.status_code in (400, 404):
                out[i] = None
            else:
                out[i] = "error"
        return out


def parse_track(track_id, t):
    if t is None:
        return {"track_id": track_id, "status": "not_found"}
    if t == "error":
        return {"track_id": track_id, "status": "error"}
    artists = [a["name"] for a in t.get("artists", [])]
    album = t.get("album") or {}
    return {
        "track_id": track_id,
        "status": "ok",
        "track_name": t.get("name"),
        "artists": "; ".join(artists),
        "primary_artist": artists[0] if artists else None,
        "album": album.get("name"),
        "release_date": album.get("release_date"),
        "spotify_duration_ms": t.get("duration_ms"),
        "explicit": t.get("explicit"),
        "popularity": t.get("popularity"),
    }


def load_checkpoint(path, done_statuses):
    path = Path(path)
    if not path.exists():
        return {}
    rows = {}
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[rec["track_id"]] = rec
    return {k: v for k, v in rows.items() if v.get("status") in done_statuses}


def fetch_metadata(track_ids, checkpoint, client=None, batch_size=50, log_every=2000):
    done = load_checkpoint(checkpoint, {"ok", "not_found"})
    todo = [t for t in dict.fromkeys(track_ids) if t not in done]
    print(f"metadata: {len(done)} cached, {len(todo)} to fetch")
    if todo:
        client = client or SpotifyClient()
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint, "a") as f:
            for n in range(0, len(todo), batch_size):
                chunk = todo[n:n + batch_size]
                for tid, t in client.tracks(chunk).items():
                    rec = parse_track(tid, t)
                    done[tid] = rec
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                if (n // batch_size) % max(1, log_every // batch_size) == 0:
                    print(f"  metadata {n + len(chunk)}/{len(todo)}")
    meta = pd.DataFrame([done[t] for t in track_ids if t in done])
    return meta.reindex(columns=META_COLUMNS)


def load_track_info(path):
    t = pd.read_csv(path, index_col=0)
    t["track_id"] = t["track_uri"].str.split(":").str[-1]
    artists = t["artists_names"].map(lambda s: ast.literal_eval(s) if isinstance(s, str) else [])
    meta = pd.DataFrame({
        "track_id": t["track_id"],
        "status": "ok",
        "track_name": t["name"],
        "artists": artists.map("; ".join),
        "primary_artist": artists.map(lambda a: a[0] if a else None),
        "album_type": t["album_type"],
        "release_date": t["release_date"],
        "popularity": t["popularity"],
    })
    return meta.drop_duplicates("track_id")
