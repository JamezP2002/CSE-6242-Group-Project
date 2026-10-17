# Beyond the Beat

Discover connections between songs using audio and lyric embeddings, choose their relative weight, and compare the moods of recommended song pairs.

```mermaid
flowchart LR
    A[Spotify metadata and audio embeddings] --> E[Audio and lyric representations]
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
