from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import analytics
import mood
import recommender as rec
from streamlit_app import DEFAULT_WEIGHTS


class SearchClient(QdrantClient):
    def query_points(self, *args, **kwargs):
        return super().query_points(*args, **{**kwargs, "with_payload": False})


def connect(url: str) -> None:
    global client
    client = SearchClient(url=url, timeout=300)


def closest_songs(seed: str) -> list[tuple]:
    songs = rec.recommend(client, [seed], DEFAULT_WEIGHTS, rec.Filters(), analytics.CLOSEST_PER_SEED)
    return [(seed, row.point_id, rank, row.score) for rank, row in enumerate(songs.itertuples(), start=1)]


def labeled_songs(url: str) -> list[str]:
    moodify_path = mood.moodify_path()
    if moodify_path is None:
        raise FileNotFoundError(f"No Moodify file in {mood.DATA_DIR / 'processed'}. Take a look at moodify/README.md")
    moods = mood.track_moods(mood.load_moodify(moodify_path))

    client = QdrantClient(url=url, timeout=300)
    catalog = analytics.load_catalog(client)
    client.close()
    return catalog.index[catalog["track_id"].isin(moods.index)].tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N labeled songs. Good for a quick test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = labeled_songs(args.qdrant_url)[: args.limit]
    print(f"Finding the {analytics.CLOSEST_PER_SEED} closest songs of {len(seeds):,} songs with a Moodify label", flush=True)

    rows, start = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=connect, initargs=(args.qdrant_url,)) as pool:
        for done, songs in enumerate(pool.map(closest_songs, seeds, chunksize=20), start=1):
            rows += songs
            if done % 5000 == 0:
                print(f"{done:,} songs in {(time.time() - start) / 60:.1f} min", flush=True)

    closest = pd.DataFrame(rows, columns=["seed", "neighbor", "rank", "score"])
    mood.CLOSEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    closest.to_parquet(mood.CLOSEST_PATH, index=False, compression="zstd")
    print(f"Saved {len(closest):,} closest songs to {mood.CLOSEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
