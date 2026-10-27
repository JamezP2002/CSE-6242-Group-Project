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

1. Put the parquet files in the `data/` folder. Its contents are gitignored, so the files stay out of git

2. Start Qdrant and the app:

   ```bash
   docker compose up --build
   ```

3. Open the app at http://localhost:8501. The Qdrant dashboard is at http://localhost:6333/dashboard.

Stop everything with `docker compose down`. Qdrant's data is kept in the `qdrant_storage` Docker volume, so it survives restarts and if you want to delete it, you can use `docker compose down -v` to do that

After changing code or `requirements.txt`, rebuild with `docker compose up --build`

If you want to play around with notebooks or scripts outside Docker, use Python 3.12 and `pip install -r requirements.txt`
