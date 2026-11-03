# Beyond the Beat

Discover connections between songs using audio and lyric embeddings, choose their relative weight, and compare the moods of recommended song pairs.

```mermaid
flowchart LR
    A[Spotify Audio Embeddings] --> E[Audio and lyric representations]
    L[LRCLIB lyrics] --> E
    E --> S[Weighted similarity and song connections]
    M[Moodify labels] --> V[Mood comparison]
    S --> U[User Application]
    V --> U
```

## Data sources

- [Spotify audio embeddings and metadata](https://www.kaggle.com/datasets/serkantysz/490k-spotify-song-audio-embeddings-and-metadata)
- [LRCLIB](https://lrclib.net/) for lyric matching and missing lyrics
- [Moodify](https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset) for mood comparison on matched songs

## Setup

Requires Docker Desktop. Qdrant runs in Docker, so there is nothing else to install (ftm)

1. Put the data files in `data/` like this:

   ```
   data/
   ├── spotify_with_lyrics.parquet
   └── embeddings/
       ├── filtered_vggish_embeddings.parquet
       ├── filtered_mert_embeddings.parquet
       └── filtered_qwen3_embeddings.parquet
   ```

   - Only these 4 files are read. Other files in `data/` are ignored
   - The paths are at the top of `scripts/ingest_qdrant.py` if you need to change them
   - `data/` is gitignored and only holds input data. Docker mounts it read-only

2. Start Qdrant and the app:

   ```bash
   docker compose up --build qdrant app
   ```

3. In a second terminal, load the songs into Qdrant:

   ```bash
   docker compose --profile ingest run --rm ingest
   ```

   For a quick first try, load only the first 2,000 songs. Run the full command above later, it replaces them:

   ```bash
   docker compose --profile ingest run --rm ingest python scripts/ingest_qdrant.py --data-dir /app/data --limit 2000
   ```

4. Open the app at http://localhost:8501. The Qdrant dashboard is at http://localhost:6333/dashboard.

Stop everything with `docker compose down`. Qdrant's data is kept in the `qdrant_storage` Docker volume, so it survives restarts and if you want to delete it, you can use `docker compose down -v` to do that

After changing code or `requirements.txt`, rebuild with `docker compose up --build`

## What the ingest does

It builds one Qdrant collection, `songs`, with one point per song:

| Part | What's in it |
|---|---|
| Vectors | `vggish` and `mert` for audio (standardized), `qwen3` for lyrics |
| Payload | Spotify metadata: name, artists, album, year, genres, popularity, audio features, lyrics and `song_key` |
| Indexes | Search by song or artist, and filters on genre, artist, year, popularity and audio features |

- Rerunning it is safe. Point ids come from the Spotify track id, so songs are updated, not duplicated. Add `--recreate` to start from scratch
- Full vectors stay on disk and a small int8 copy stays in RAM for searching
- `song_key` groups re-releases and remasters of the same song, so the app shows only one version
- Why these 3 embeddings: we compared all 7 on 20,000 songs. PANNs matched VGGish at 16 times the size, and mel stats, BERT and SentBERT added little

## Code

| File | What it does |
|---|---|
| `scripts/ingest_qdrant.py` | Input file paths, runs the ingest steps in order |
| `scripts/ingest/metadata.py` | Spotify metadata to payloads |
| `scripts/ingest/vectors.py` | Reads the embedding files together and standardizes the audio ones |
| `scripts/ingest/collection.py` | Collection settings, indexes and uploads |
| `app/streamlit_app.py` | The app page |
| `app/recommender.py` | Qdrant queries for search and recommendations |

If you want to play around with notebooks or scripts outside Docker, use Python 3.12 and `pip install -r requirements.txt`
