import argparse
import csv
import hashlib
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
MODEL = 'Qwen/Qwen3-Embedding-0.6B'
DIMENSIONS = 1024


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        if not {'id', 'name', 'artist', 'lyrics'}.issubset(reader.fieldnames or []):
            raise ValueError('Input CSV must contain id, name, artist, and lyrics')
        for number, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Malformed CSV record {number}')
            yield row


def inspect_input(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    seen = set()
    for row in read_rows(path):
        if not row['id'].strip() or row['id'] in seen:
            raise ValueError('Input CSV must contain nonempty, unique IDs')
        if not row['lyrics'].strip():
            raise ValueError(f"Empty lyrics for song {row['id']}")
        seen.add(row['id'])
    if not seen:
        raise ValueError('Input CSV has no songs')
    return digest.hexdigest(), len(seen)


def save_state(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_encoder(args, state):
    import torch
    from huggingface_hub import model_info
    from sentence_transformers import SentenceTransformer

    if not state.get('resolved_revision'):
        state['resolved_revision'] = model_info(MODEL, revision=args.revision).sha
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dtype = args.dtype
    if dtype == 'auto':
        if device.startswith('cuda'):
            dtype = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
        else:
            dtype = 'float16' if device == 'mps' else 'float32'
    print(f'Loading {MODEL} on {device} with {dtype}', flush=True)
    model = SentenceTransformer(
        MODEL,
        revision=state['resolved_revision'],
        device=device,
        model_kwargs={'torch_dtype': getattr(torch, dtype), 'attn_implementation': 'sdpa'},
        tokenizer_kwargs={'padding_side': 'left'},
    )
    model.max_seq_length = args.max_length
    if model.get_sentence_embedding_dimension() != DIMENSIONS:
        raise ValueError('Unexpected model embedding dimension')
    return model


def clear_device_cache():
    import gc
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_schema(state):
    fields = [('id', pa.string()), ('name', pa.string()), ('artist', pa.string())]
    fields += [(f'embedding_{i}', pa.float32()) for i in range(DIMENSIONS)]
    details = {
        'model': MODEL,
        'model_revision': state.get('resolved_revision') or state['config']['revision'],
        'max_length': str(state['config']['max_length']),
        'normalized': 'true',
        'source_sha256': state['config']['source_sha256'],
    }
    return pa.schema(fields, metadata={key.encode(): value.encode() for key, value in details.items()})


def run(args):
    if args.input_csv.resolve() == args.output_parquet.resolve():
        raise ValueError('Input and output paths must be different')
    if args.output_parquet.exists():
        raise FileExistsError(f'Output already exists: {args.output_parquet}')
    fingerprint, count = inspect_input(args.input_csv)
    config = {
        'model': MODEL, 'revision': args.revision, 'source_sha256': fingerprint,
        'rows': count, 'dimensions': DIMENSIONS, 'max_length': args.max_length,
        'chunk_size': args.chunk_size, 'dtype': args.dtype,
    }
    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_parquet.with_name(args.output_parquet.name + '.checkpoint')
    checkpoint.mkdir(exist_ok=True)
    state_path = checkpoint / 'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('config') != config:
            raise ValueError('Checkpoint does not match the input or settings; use a different output path')
    else:
        if any(checkpoint.iterdir()):
            raise ValueError('Checkpoint folder exists without a valid state.json')
        state = {'config': config}
        save_state(state_path, state)
    print(f'{count:,} songs; {DIMENSIONS} embedding values per song', flush=True)
    print(f'Lyrics longer than {args.max_length:,} tokens will be truncated', flush=True)
    model = None
    parts = []
    reader = iter(read_rows(args.input_csv))
    processed = 0
    for index in itertools.count():
        rows = list(itertools.islice(reader, args.chunk_size))
        if not rows:
            break
        part = checkpoint / f'{index:08d}.parquet'
        if part.exists():
            schema = make_schema(state)
            if pq.read_schema(part) != schema:
                raise ValueError(f'Invalid checkpoint schema: {part}')
            metadata = pq.read_table(part, columns=['id', 'name', 'artist']).to_pydict()
            for column in ['id', 'name', 'artist']:
                if metadata[column] != [row[column] for row in rows]:
                    raise ValueError(f'Checkpoint rows do not match the CSV: {part}')
            print(f'Resumed saved chunk {index + 1}', flush=True)
        else:
            if model is None:
                model = load_encoder(args, state)
                save_state(state_path, state)
            schema = make_schema(state)
            vectors = np.empty((len(rows), DIMENSIONS), dtype=np.float32)
            order = sorted(range(len(rows)), key=lambda i: len(rows[i]['lyrics']))
            batch_size = args.batch_size
            start = 0
            next_log = 100
            while start < len(rows):
                end = min(start + batch_size, len(rows))
                indices = order[start:end]
                texts = [
                    rows[i]['lyrics'].replace('\\r\\n', '\n').replace('\\n', '\n').strip()
                    for i in indices
                ]
                try:
                    encoded = model.encode(
                        texts, batch_size=batch_size, prompt='', normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False,
                    )
                except RuntimeError as exc:
                    if 'out of memory' not in str(exc).lower() or batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    clear_device_cache()
                    print(f'Retrying with batch size {batch_size} to fit available memory', flush=True)
                    continue
                encoded = np.asarray(encoded, dtype=np.float32)
                if encoded.shape != (end - start, DIMENSIONS) or not np.isfinite(encoded).all():
                    raise ValueError('Model returned invalid embeddings')
                lengths = np.linalg.norm(encoded, axis=1, keepdims=True)
                if np.any(lengths == 0):
                    raise ValueError('Model returned a zero embedding')
                vectors[indices] = encoded / lengths
                start = end
                if end == len(rows) or end >= next_log:
                    print(f'Encoded {processed + end:,}/{count:,} songs', flush=True)
                    next_log = (end // 100 + 1) * 100
            arrays = [pa.array([row[column] for row in rows], type=pa.string()) for column in ['id', 'name', 'artist']]
            arrays += [pa.array(vectors[:, i], type=pa.float32()) for i in range(DIMENSIONS)]
            temporary = part.with_suffix('.tmp')
            pq.write_table(pa.Table.from_arrays(arrays, schema=schema), temporary,
                           compression='zstd', use_dictionary=False)
            temporary.replace(part)
        processed += len(rows)
        parts.append(part)
    if processed != count or inspect_input(args.input_csv)[0] != fingerprint:
        raise ValueError('Input CSV changed during processing; output was not published')
    schema = make_schema(state)
    print('Combining checkpoint chunks into one Parquet', flush=True)
    with tempfile.TemporaryDirectory(dir=args.output_parquet.parent) as temporary:
        staged = Path(temporary) / 'result.parquet'
        with pq.ParquetWriter(staged, schema, compression='zstd', use_dictionary=False) as writer:
            for part in parts:
                table = pq.read_table(part)
                writer.write_table(table)
        if pq.read_metadata(staged).num_rows != count:
            raise ValueError('Unexpected output row count')
        staged.replace(args.output_parquet)
    shutil.rmtree(checkpoint)
    print(f'Saved {args.output_parquet}: {count:,} songs, {DIMENSIONS} embedding columns', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_csv', type=Path, nargs='?', default=DATA_DIR / 'cleaned_lyrics.csv')
    parser.add_argument('output_parquet', type=Path, nargs='?',
                        default=DATA_DIR / 'embeddings' / 'filtered_qwen3_embeddings.parquet')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--chunk-size', type=int, default=1024)
    parser.add_argument('--max-length', type=int, default=8192)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dtype', choices=['auto', 'float32', 'float16', 'bfloat16'], default='auto')
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    if args.batch_size < 1 or args.chunk_size < 1:
        parser.error('Batch and chunk sizes must be positive')
    if not 1 <= args.max_length <= 32768:
        parser.error('--max-length must be between 1 and 32768')
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10
    run(args)


if __name__ == '__main__':
    main()
