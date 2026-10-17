# Application architecture

Python handles data preparation, embedding experiments, similarity computation, and evaluation. A Python backend loads the selected artifacts and serves recommendations to a React frontend. Docker provides the shared development setup; storage and backend framework choices remain open.

```mermaid
flowchart TD
    C[Spotify song metadata and audio embeddings] --> J[Join and validate track IDs]
    L[LRCLIB matched lyrics] --> J
    J --> A[Audio vectors]
    J --> T[Lyric encoder and vectors]
    A --> W[Weighted similarity]
    T --> W
    W --> G[Nearest neighbors and sparse song graph]
    M[Moodify] --> Q[Matched mood reference]
    G --> API[Python backend]
    Q --> API
    API <--> UI[React: song selection, weight control, connections, mood comparison]
```

Keep a stable track ID throughout metadata, lyrics, embeddings, graph nodes, and results. Join the NPZ IDs to metadata IDs rather than relying on row order. Audit cross-dataset matches and preserve missing-data status.

An initial hybrid can combine separate cosine scores: `score = alpha * audio_cosine + (1 - alpha) * lyric_cosine`, where `alpha` ranges from 0 to 1. The two embedding spaces can have different dimensions; do not directly average their raw vectors. Compare this approach with a combined representation if experiments justify it.

Build connections from top neighbors instead of materializing every pair of songs. The backend should calculate or retrieve neighbors for the requested weight; a graph made for one weight should not silently serve another.

Use Moodify as a separate comparison reference for matched songs, with an explicit unavailable state for unmatched songs. Keep evaluation labels separate from recommendation features when measuring mood agreement. Exact storage format, encoder, graph library, and API endpoints are team implementation decisions.
