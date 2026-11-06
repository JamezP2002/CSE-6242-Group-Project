# -*- coding: utf-8 -*-
"""
Create lyric embeddings using bert-base-uncased

Output columns: id, name, artist, embedding_0, ..., embedding_767

For longer lyric texts, these are split into chunks to fit BERT's 512 token limit, and chunks are averaged

Saves shards to script can be stopped and picked up at any time

How to run from root:
    python -m lyrics.embed_lyrics --input data/lyrics.csv
    (use --limit # to run with a sample)

"""

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoModel, AutoTokenizer
import pyarrow.parquet as pq

ROOT_PATH = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT_PATH / "data" / "lyrics_for_embeddings.csv"
DEFAULT_OUTPUT = ROOT_PATH / "data" / "embeddings_output" / "bert_base_uncased_embeddings.paruqet"
DEFAULT_MODEL = "bert-base-uncased"

ID_COL = "id"
NAME_COL = "name"
ARTIST_COL = "artist"
LYRICS_COL = "lyrics"
MAX_TOKENS = 512 # Bert limit
SONGS_PER_SHARD = 2000

def load_songs(songs_csv_path, limit=None):
    """Returns the dataframe of songs as well as the total number of songs (not including a limit)"""
    path = Path(songs_csv_path)
    if not path.exists():
        raise SystemExit(f"Input data not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df = df[[ID_COL, NAME_COL, ARTIST_COL, LYRICS_COL]]

    num_songs = len(df)
    df = df[df[LYRICS_COL].str.strip() != ""] # Ignore empty lyrics
    num_songs_no_lyrics = num_songs - len(df)
    df = df.drop_duplicates(subset=ID_COL, keep="first") # Drop duplicates
    cleaned_num_songs = len(df)
    num_duplicates = num_songs - num_songs_no_lyrics - cleaned_num_songs
    print(f"Cleaned data contains {cleaned_num_songs:,} songs. This is after dropping {num_songs_no_lyrics:,} songs with no lyrics and {num_duplicates:,} duplicates.")
    if limit and limit < cleaned_num_songs:
        df = df.sample(n=limit, random_state=0)
        print(f"Using sample of {limit} songs")
    return df.reset_index(drop=True), cleaned_num_songs

def tokenize(tokenizer, texts):
    encoded = tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False, return_token_type_ids=False)
    return encoded["input_ids"]

def make_chunks(token_ids, window, cls_id, sep_id):
    """Split one song's tokens into pieces of at most `window` tokens, each wrapped in [CLS] ... [SEP]."""
    chunks = []
    for start in range(0, max(len(token_ids), 1), window):
        chunks.append([cls_id] + list(token_ids[start:start + window]) + [sep_id])
    return chunks

def embed_shard(songs_token_ids, encode, batch_size, window, cls_id, sep_id, on_progress):
    """Embed every chunk of every song in the shard, then average each song's chunks.

    A chunk counts in proportion to how many real tokens it has. Returns an array of shape (songs, 768).
    """
    items = []   # (song number, chunk token ids, number of real tokens)
    for s, ids in enumerate(songs_token_ids):
        for chunk in make_chunks(ids, window, cls_id, sep_id):
            items.append((s, chunk, len(chunk) - 2))
    # longest chunks first so batches need little padding
    order = sorted(range(len(items)), key=lambda k: -len(items[k][1]))
    sums, weights = None, np.zeros(len(songs_token_ids), dtype=np.float64)

    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        emb = np.asarray(encode([items[k][1] for k in idx]), dtype=np.float64)
        if sums is None:
            sums = np.zeros((len(songs_token_ids), emb.shape[1]), dtype=np.float64)
        song_idx = np.array([items[k][0] for k in idx])
        w = np.array([max(items[k][2], 1) for k in idx], dtype=np.float64)
        np.add.at(sums, song_idx, emb * w[:, None])
        np.add.at(weights, song_idx, w)
        on_progress(len(idx), len(items))
    return (sums / weights[:, None]).astype(np.float32)

def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def load_model(model_name, device):
    """Return (tokenizer, encode). encode takes a list of token-id lists and returns one vector per list."""

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.model_max_length = 10 ** 9   # we chunk ourselves, so skip the "sequence too long" warning
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    pad_id = tokenizer.pad_token_id or 0

    def encode(batch_ids):
        longest = max(len(x) for x in batch_ids)
        input_ids = torch.full((len(batch_ids), longest), pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch_ids), longest), dtype=torch.long)
        for i, ids in enumerate(batch_ids):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention[i, :len(ids)] = 1
        input_ids, attention = input_ids.to(device), attention.to(device)
        with torch.inference_mode():
            hidden = model(input_ids=input_ids, attention_mask=attention).last_hidden_state
            mask = attention.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)   # average over real tokens
        return pooled.cpu().numpy()

    return tokenizer, encode

def write_shard(df, path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)    # a shard only gets its real name once it is completely written

def merge_shards(shard_paths, out_path):
    """Combine the shards into one parquet file, one shard at a time."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer, rows = None, 0
    try:
        for path in shard_paths:
            table = pq.read_table(path)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table)
            rows += table.num_rows
    finally:
        if writer is not None:
            writer.close()
    return rows

def run(songs, total_songs, tokenizer, encode, out_path, batch_size, is_test):
    shards_dir = out_path.with_name(out_path.stem + "_shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    n, size = len(songs), SONGS_PER_SHARD
    n_shards = (n + size - 1) // size
    shard_path = lambda i: shards_dir / f"shard_{i:05d}.parquet"
    already = sum(min(size, n - i * size) for i in range(n_shards) if shard_path(i).exists())
    if already:
        print(f"Resuming: {already:,} of {n:,} songs are already done")

    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    bar = tqdm(total=n, initial=already, unit="song", dynamic_ncols=True)
    started = time.perf_counter()
    processed = 0
    try:
        for i in range(n_shards):
            if shard_path(i).exists():
                continue
            part = songs.iloc[i * size:(i + 1) * size]
            token_ids = tokenize(tokenizer, part[LYRICS_COL].tolist())
            credited = [0.0]

            def on_progress(done, total, count=len(part)):
                step = count * done / total # this batch's share of the shard's songs
                credited[0] += step
                bar.update(step)

            emb = embed_shard(token_ids, encode, batch_size, MAX_TOKENS - 2, cls_id, sep_id, on_progress)
            if not np.isfinite(emb).all():
                raise SystemExit(f"Shard {i} has NaN or infinite values; stopping.")
            bar.update(len(part) - credited[0])  # finish exactly on the shard's song count
            meta = part[[ID_COL, NAME_COL, ARTIST_COL]].reset_index(drop=True)
            vectors = pd.DataFrame(emb, columns=[f"embedding_{j}" for j in range(emb.shape[1])])
            write_shard(pd.concat([meta, vectors], axis=1), shard_path(i))
            processed += len(part)
    except KeyboardInterrupt:
        bar.close()
        print("\nStopped. Finished shards are saved; run the same command again to continue.")
        return None
    bar.close()

    if processed:
        rate = processed / max(time.perf_counter() - started, 1e-9)
        print(f"\nThis run: {processed:,} songs, {rate:.2f} songs/s")
        if is_test:
            print(f"At that speed all {total_songs:,} songs would take about "
                  f"{total_songs / rate / 3600:.1f} hours (rough guess from a small sample).")
 
    rows = merge_shards([shard_path(i) for i in range(n_shards)], out_path)
    if rows != n:
        raise SystemExit(f"Expected {n:,} rows but the merged file has {rows:,}.")
    print(f"Saved {rows:,} songs to {out_path}")
    return out_path


def main():
    p = argparse.ArgumentParser(description="Embed song lyrics and save them in the shared parquet layout.")
    p.add_argument("--input", default=str(DEFAULT_INPUT), help="CSV with columns id, name, artist, lyrics")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT), help="parquet file to create")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model name")
    p.add_argument("--limit", type=int, default=None, help="embed only a random sample (speed test)")
    p.add_argument("--batch-size", type=int, default=None, help="chunks per batch (default 64 on GPU, 16 otherwise)")
    args = p.parse_args()
 
    songs, total = load_songs(args.input, args.limit)
    out_path = Path(args.output)
    if args.limit:
        out_path = out_path.with_name(f"{out_path.stem}_limit{args.limit}{out_path.suffix}")
 
    device = pick_device()
    batch_size = args.batch_size or (64 if device == "cuda" else 16)
    print(f"Model: {args.model} | device: {device} | batch size: {batch_size}")
    if device == "cpu":
        print("No GPU found, using CPU.")
    tokenizer, encode = load_model(args.model, device)
    run(songs, total, tokenizer, encode, out_path, batch_size, is_test=bool(args.limit))
 
 
if __name__ == "__main__":
    main()
 