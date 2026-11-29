"""Loads the song embeddings and the Spotify metadata into one Qdrant collection

Each song is one point in the collection. It has three named vectors (VGGish
and MERT for audio, qwen3 for lyrics) and its Spotify metadata as payload

--data picks where the files come from (DATA env var in Docker):
    sample (default)   50k songs from our public bucket   -> songs_sample collection
    full               all songs from our public bucket   -> songs_full collection
    local              your own files in --data-dir       -> songs_full collection

The steps are in scripts/ingest/:
    download.py     public bucket -> input files (sample and full)
    metadata.py     Spotify metadata -> one payload per track
    vectors.py      embedding files -> aligned and standardized batches
    collection.py   Qdrant collection settings, indexes, uploads and the alias
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

from qdrant_client import QdrantClient

from ingest import collection, download, metadata, vectors



# Input files. They are relative to --data-dir (data/ locally and /app/data in Docker)
METADATA_PATH = Path("spotify_with_lyrics.parquet")
# VGGish and MERT for audio and qwen3 for lyrics
EMBEDDING_PATHS = {
    "vggish": Path("embeddings/filtered_vggish_embeddings.parquet"),
    "mert": Path("embeddings/filtered_mert_embeddings.parquet"),
    "qwen3": Path("embeddings/filtered_qwen3_embeddings.parquet"),
}
SONGS = {"sample": 50_000, "full": 422_474} # for sanity check
DOWNLOADS_DIR = Path(__file__).resolve().parent.parent/"downloads"



def input_path(data_dir: Path, relative: Path) -> Path:
    path = data_dir/relative
    if path.is_file():
        return path

    root_path = data_dir / relative.name
    if root_path.is_file():
        return root_path

    raise FileNotFoundError(f"{path} not found. Take a look at README.md. The data layout")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=["sample", "full", "local"], default=os.getenv("DATA", "sample"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Only for --data local")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--collection", default=None, help="Default: songs_sample or songs_full")
    parser.add_argument("--limit", type=int, default=None, help="Only ingest the first N songs. Good for a quick test")
    parser.add_argument("--rebuild", action="store_true", default=os.getenv("REBUILD") == "1", help="Build it again even if it is already loaded")
    args = parser.parse_args()

    args.collection = args.collection or ("songs_sample" if args.data=="sample" else "songs_full")# local files are the full set
    if args.collection == collection.ALIAS:
        parser.error(f"{collection.ALIAS!r} is the alias the app reads, pick another collection name")
    return args


def wait_for_qdrant(client: QdrantClient) -> None:
    for _ in range(60):
        try:
            client.get_collections()
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Qdrant did not start")


def already_loaded(client: QdrantClient, args: argparse.Namespace) -> bool:
    if args.rebuild or not client.collection_exists(args.collection):
        return False
    
    if args.data == "local": # no song count for your own files
        return collection.alias_target(client) == args.collection
    
    return client.count(args.collection, exact=True).count == SONGS[args.data]


def ingest(client: QdrantClient, data_dir: Path, args: argparse.Namespace) -> None:
    #files
    paths = {name: input_path(data_dir, relative) for name, relative in EMBEDDING_PATHS.items()}  # embedding files
    metadata_path = input_path(data_dir, METADATA_PATH)  # spotify file

    for name, path in {**paths, "metadata": metadata_path}.items():  # shows what we are reading
        print(f"{name}: {path}", flush=True)

    meta = metadata.load_metadata(metadata_path)  # one row per track id
    print(f"Loaded metadata for {len(meta):,} tracks", flush=True)
    scalers = vectors.fit_scalers(paths, args.limit)  # mean/std for the audio vectors

    dimensions = {name:len(vectors.embedding_columns(path)) for name, path in paths.items()}  # vector size per embedding
    collection.create_collection(client, args.collection, dimensions, recreate=True)  # always from scratch. collection + payload indexes


    for batch in vectors.read_songs(paths, scalers, args.limit):  # one batch at a time
        payloads = metadata.build_payloads(meta, batch.ids)  # prepare metadata
        collection.upload(client, args.collection, batch.ids, batch.vectors, payloads)  # vectors + payloads/metadata into qdrant


    collection.build_search_index(client, args.collection)


def main() -> None:
    args = parse_args()
    client = QdrantClient(url=args.qdrant_url, prefer_grpc=True, timeout=300)
    wait_for_qdrant(client)

    if already_loaded(client, args):
        print(f"{args.collection!r} is already loaded, nothing to do", flush=True)

    elif args.data == "local":
        ingest(client, args.data_dir, args)

    else: 
        with tempfile.TemporaryDirectory() as folder:
            download.download(args.data, [METADATA_PATH, *EMBEDDING_PATHS.values()], Path(folder))
            ingest(client, Path(folder), args)

    collection.point_alias(client, args.collection) # the app now reads this collection
    if args.data != "local": # local = your own files and also for Moodify
        download.download_moodify(DOWNLOADS_DIR)

        
    print("Done :D, check http://localhost:6333/dashboard", flush=True)


if __name__ == "__main__":
    main()
