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

1. Start everything:

   ```bash
   docker compose up
   ```

   - The first time, it downloads a 50k song sample from our public bucket (about 0.5 GB) and loads it into Qdrant. That takes a couple of minutes
   - It also downloads the Moodify mood labels, Analytisc page uses it 
   - After that, it sees the songs are already loaded and starts right away
   - The app starts once the songs are loaded

2. Open the app at http://localhost:8501. Use the Home page to navigate to Similar Songs or Analytics. The Qdrant dashboard is at http://localhost:6333/dashboard

### Picking the data

Set `DATA` to choose which songs are loaded:

| `DATA` | Songs | From | Collection |
|---|---|---|---|
| `sample` (default) | 50k | public bucket, about 0.5 GB | `songs_sample` |
| `full` | 422k | public bucket, about 3.4 GB | `songs_full` |
| `local` | 422k | your own `data/` folder | `songs_full` |

```bash
DATA=full docker compose up
```

- In PowerShell: `$env:DATA="full"; docker compose up`
- Downloads go to a temporary folder that is deleted once the songs are loaded. Only Qdrant keeps them
- Switching keeps the other collection, so going back is instant
- `REBUILD=1` builds it again even if it is already loaded

For `DATA=local`, put the files in `data/` like this:

```
data/
├── spotify_with_lyrics.parquet
├── filtered_vggish_embeddings.parquet
├── filtered_mert_embeddings.parquet
└── filtered_qwen3_embeddings.parquet
```

- The embedding files may also be placed in `data/embeddings/`


### Stopping and rebuilding

- Stop everything with `docker compose down`. Qdrant's data is kept in the `qdrant_storage` Docker volume, so it survives restarts. `docker compose down -v` deletes it, and the downloaded Moodify labels with it
## What the ingest does

It builds one Qdrant collection, `songs_sample` or `songs_full`, with one point per song

Each collection has:

| Part | What's in it |
|---|---|
| Vectors | `vggish` and `mert` for audio (standardized), `qwen3` for lyrics |
| Payload | Spotify metadata: name, artists, album, year, genres, popularity, audio features, lyrics and `song_key` |
| Indexes | Search by song or artist, and filters on genre, artist, year, popularity and audio features |
- Full vectors stay on disk and a small int8 copy stays in RAM for searching
- `song_key` groups re-releases and remasters of the same song, so the app shows only one version
- Why these 3 embeddings: we compared all 7 on 20,000 songs. PANNs matched VGGish at 16 times the size, and mel stats, BERT and SentBERT added little

## Code

| File | What it does |
|---|---|
| `scripts/ingest_qdrant.py` | Input file paths, runs the ingest steps in order |
| `scripts/ingest/download.py` | Downloads the data from the public bucket |
| `scripts/ingest/metadata.py` | Spotify metadata to payloads |
| `scripts/ingest/vectors.py` | Reads the embedding files together and standardizes the audio ones |
| `scripts/ingest/collection.py` | Collection settings, indexes, uploads and the `songs` alias |
| `app/Home.py` | The Streamlit homepage entrypoint |
| `app/pages/2_Similar_Songs.py` | Song search, seed selection and recommendations |
| `app/pages/3_Analytics.py` | Collection metrics and model overview |
| `app/testing_page.py` | Retained randomized-weight testing page, not shown in app navigation |
| `app/streamlit_app.py` | Shared Streamlit UI, recommendation helpers and the lyrics model |
| `app/recommender.py` | Qdrant queries for search and recommendations|

If you want to play around with notebooks or scripts outside Docker, use Python 3.12 and `pip install -r requirements.txt`

## Temporary testing workflow (not exposed in the app)

The Testing page source remains in `app/testing_page.py`, but it is excluded from user-facing app navigation. To use it temporarily, move it into `app/pages/` as `4_Testing.py` and rebuild the app. After testing, move it back out of `app/pages/`.

1. Start the app with Docker using the setup instructions above.
2. Open http://localhost:8501 and select **Testing** from the Streamlit navigation.
3. The first test starts with three seed songs and randomized weights for VGGish, MERT, and qwen3. The same seed songs are kept for every test so only the weights change.
4. Review the seed songs and the generated Similar Songs results.
5. Set the **Accuracy** slider from 0 (not accurate) to 10 (very accurate).
6. Select **Submit accuracy**. The test counter increases and the next test keeps the same seeds with new randomized weights.
7. Repeat the process for as many test cases as needed.
8. Select **Save testing** in the sidebar to write the collected results to `testing_results/testing_results.csv`.
9. Use **Download testing CSV** in the sidebar to download a copy for analysis or sharing.

Each saved row includes the test number, timestamp, randomized weights, seed IDs and names, recommendation outputs and scores, and the 0–10 accuracy rating. Results are stored in the `testing_results/` folder, which is mounted into Docker so they persist across app rebuilds. The folder is ignored by Git except for its `.gitkeep` file, so do not commit collected test data unless the team explicitly decides to share it.
