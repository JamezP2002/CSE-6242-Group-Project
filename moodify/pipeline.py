import argparse
import json
from pathlib import Path

import pandas as pd

from .clean import clean_base, collapse_versions
from .lyrics import fetch_all_lyrics
from .metadata import fetch_metadata, load_track_info

KAGGLE_DATASET = "abdullahorzan/moodify-dataset"
CSV_NAME = "278k_labelled_uri.csv"

OUTPUT_COLUMNS = [
    "track_id", "uri", "track_name", "base_title", "artists", "primary_artist", "album", "album_type",
    "release_date", "release_year", "label", "mood",
    "duration_ms", "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "spec_rate",
    "explicit", "popularity", "likely_spoken_word", "is_variant", "n_versions", "version_ids",
    "lyrics_status", "has_lyrics", "lyrics", "lyrics_query",
]


def download_csv(dest):
    import kagglehub
    path = Path(kagglehub.dataset_download(KAGGLE_DATASET)) / CSV_NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(path.read_bytes())
    return dest


def run(args):
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    src = Path(args.input)
    if not src.exists():
        if not args.download:
            raise SystemExit(f"{src} not found (use --download to pull it from Kaggle)")
        download_csv(src)

    report = {}
    df = clean_base(pd.read_csv(src), report)
    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=args.seed).reset_index(drop=True)
        report["sampled"] = len(df)
    print(f"base clean: {report['raw_rows']} -> {len(df)} rows")

    if args.tracks_csv:
        meta = load_track_info(args.tracks_csv)
        report["metadata_not_found"] = int((~df["track_id"].isin(meta["track_id"])).sum())
    else:
        meta = fetch_metadata(df["track_id"].tolist(), work / "spotify_meta.jsonl", batch_size=args.batch_size)
        report["metadata_not_found"] = int((meta["status"] == "not_found").sum())
    report["metadata_error"] = int((meta["status"] == "error").sum())
    meta = meta[meta["status"] == "ok"].drop(columns="status")
    df = df.merge(meta, on="track_id", how="inner")
    df = df.dropna(subset=["track_name", "primary_artist"])
    df = df[df["track_name"].str.strip().ne("") & df["primary_artist"].str.strip().ne("")]
    report["with_metadata"] = len(df)

    df = collapse_versions(df, report)
    print(f"after collapsing versions: {len(df)} rows")

    if args.skip_lyrics:
        df["lyrics_status"], df["lyrics"], df["lyrics_query"] = "not_fetched", "", None
    else:
        lyr = fetch_all_lyrics(df, work / "lyrics.jsonl", workers=args.workers, rate=args.rate)
        df = df.merge(lyr.drop(columns="lyrics_detail"), on="track_id", how="left")
        df["lyrics_status"] = df["lyrics_status"].fillna("not_fetched")
        df["lyrics"] = df["lyrics"].fillna("")
    df["has_lyrics"] = df["lyrics_status"].eq("found")
    df["lyrics_query"] = df["lyrics_query"].astype("Int64")
    df["popularity"] = df["popularity"].astype("Int64")
    report["lyrics_status"] = df["lyrics_status"].value_counts().to_dict()
    report["final_rows"] = len(df)

    df = df[[c for c in OUTPUT_COLUMNS if c in df.columns]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {len(df)} rows to {out}")


def main():
    p = argparse.ArgumentParser(description="Clean Moodify, add Spotify metadata and LRCLIB lyrics")
    p.add_argument("--input", default="data/raw/278k_labelled_uri.csv")
    p.add_argument("--out", default="data/processed/moodify_lyrics.parquet")
    p.add_argument("--work", default="data/cache")
    p.add_argument("--tracks-csv", default="data/raw/final_tracks.csv",
                   help="track names/artists from the 6K Spotify Playlists Kaggle set; pass '' to use the Spotify API")
    p.add_argument("--download", action="store_true")
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--seed", type=int, default=6242)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rate", type=float, default=4.0, help="max LRCLIB requests per second")
    p.add_argument("--skip-lyrics", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
