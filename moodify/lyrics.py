import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .lyrics_fetcher import fetch_lyrics
from .metadata import load_checkpoint
from .ratelimit import RateLimiter

LYRIC_COLUMNS = ["track_id", "lyrics_status", "lyrics", "lyrics_query", "lyrics_detail"]


def lookup(row, limiter, retries=6):
    attempts = [(row["primary_artist"], row["track_name"], row.get("album"))]
    if row["base_title"] != row["track_name"]:
        attempts.append((row["primary_artist"], row["base_title"], row.get("album")))
    attempts.append((row["primary_artist"], row["base_title"], None))

    seen, saw_error, detail = set(), False, ""
    for i, (artist, track, album) in enumerate(attempts):
        if (artist, track, album) in seen or not artist or not track:
            continue
        seen.add((artist, track, album))
        limiter.wait()
        res = fetch_lyrics(artist, track, album=album if isinstance(album, str) else None, retries=retries)
        if res.status in ("found", "instrumental"):
            return {"track_id": row["track_id"], "status": res.status, "lyrics": res.lyrics,
                    "lyrics_query": i, "lyrics_detail": ""}
        if res.status == "error":
            saw_error, detail = True, res.detail
    return {"track_id": row["track_id"], "status": "error" if saw_error else "not_found",
            "lyrics": "", "lyrics_query": None, "lyrics_detail": detail}


def fetch_all_lyrics(df, checkpoint, workers=4, rate=4.0, log_every=1000, chunk_size=500):
    done = load_checkpoint(checkpoint, {"found", "instrumental", "not_found"})
    todo = df[~df["track_id"].isin(done)].to_dict("records")
    print(f"lyrics: {len(done)} cached, {len(todo)} to fetch")
    limiter = RateLimiter(rate)
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    n = 0
    with open(checkpoint, "a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for c in range(0, len(todo), chunk_size):
            futures = [pool.submit(lookup, row, limiter) for row in todo[c:c + chunk_size]]
            try:
                for fut in as_completed(futures):
                    rec = fut.result()
                    done[rec["track_id"]] = rec
                    f.write(json.dumps(rec) + "\n")
                    n += 1
                    if n % log_every == 0:
                        rate_now = n / (time.time() - start)
                        eta = (len(todo) - n) / rate_now / 3600
                        print(f"  lyrics {n}/{len(todo)} ({rate_now:.1f}/s, ~{eta:.1f}h left)")
            except KeyboardInterrupt:
                for fut in futures:
                    fut.cancel()
                f.flush()
                raise
            f.flush()
    out = pd.DataFrame([done[t] for t in df["track_id"] if t in done])
    out = out.rename(columns={"status": "lyrics_status"})
    return out.reindex(columns=LYRIC_COLUMNS)
