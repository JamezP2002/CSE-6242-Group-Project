# Beyond the Beat

Discover connections between songs using audio and lyric embeddings, choose their relative weight, and compare the moods of recommended song pairs.

The project centers on Python data science, with a Python backend and React frontend. This repository currently contains the implementation plan and architecture; executable setup instructions will be added with the code.

```mermaid
flowchart LR
    A[Spotify metadata and audio embeddings] --> P[Python data pipeline]
    L[LRCLIB lyrics] --> P
    P --> E[Audio and lyric representations]
    E --> S[Weighted similarity and song connections]
    M[Moodify labels] --> V[Mood comparison]
    S --> B[Python backend]
    V --> B
    B --> R[React UI]
```

## Weekly tasks

All six current tasks belong to Week 1. Use the Kanban board for progress and the single Weeks & tasks table to organize current and future work by week.

| Week | Owner | Task |
| --- | --- | --- |
| 1 | James | [Define the application architecture](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/25) |
| 1 | Ian | [Prepare Spotify song metadata](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/26) |
| 1 | Chris | [Collect and store LRCLIB lyrics](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/27) |
| 1 | Tawhid | [Prepare audio and lyric embeddings](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/28) |
| 1 | Nick | [Prepare Moodify for mood comparison](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/29) |
| 1 | Renzo | [Containerize the data, backend, and React UI](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/30) |

[Weekly project](https://github.com/users/JamezP2002/projects/5) · [Architecture](docs/ARCHITECTURE.md) · [Implementation plan](docs/IMPLEMENTATION_PLAN.md)

## Data sources

- [Spotify audio embeddings and metadata](https://www.kaggle.com/datasets/serkantysz/490k-spotify-song-audio-embeddings-and-metadata)
- [LRCLIB](https://lrclib.net/) for lyric matching and missing lyrics
- [Moodify](https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset) for mood comparison on matched songs
