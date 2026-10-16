# Architecture and engineering decisions

The initial design is a local, modular Python application. The choices below are proposed starting points, not claims about implemented features or measured quality.

## Recommendation path

```mermaid
sequenceDiagram
    actor User
    participant UI as Application
    participant Query as Query builder
    participant Search as Retrieval
    participant Rank as Hybrid ranker
    User->>UI: Select seed songs or a fixed mood
    UI->>Query: Inputs, metadata filters and result count
    Query->>Search: Query representation and candidate constraints
    Search-->>Rank: Candidate IDs and component similarities
    Rank->>Rank: Exclude seeds, deduplicate and combine scores
    Rank-->>UI: Ranked songs, component scores and explanation data
    UI-->>User: Recommendations and linked visualizations
```

The shared response contract should include song IDs, ranks, score components, relevant metadata, and missing-feature flags. Evaluation consumes the same ranking output as the interface. A separate HTTP service is optional; start with a stable Python module contract.

## Data and model decisions

| Component | Initial direction | Decision or validation required |
|---|---|---|
| **Catalog** | Versioned local metadata/features with stable song IDs | Verify provenance, permitted uses, required columns, duplicates, and overlap with evaluation references. Live Spotify audio-feature availability must not be assumed. |
| **Lyrics** | LRCLIB retrieval using track/artist and preferably album/duration | Audit ambiguous matches and search fallbacks; distinguish instrumental, missing, failed, and matched records. Add caching, resumability, and bounded retries. |
| **Lyric representation** | A pinned pretrained encoder; `all-MiniLM-L6-v2` is a candidate | Its English-first model card documents 384-dimensional vectors and a 256-wordpiece limit. Validate lyric chunking/pooling and unsupported-language behavior. |
| **Audio representation** | Available permitted numeric features, scaled consistently | Fit learned transformations on training data; preserve missing-feature flags. |
| **Retrieval** | Exact cosine search for the initial benchmark | Introduce Qdrant only if catalog size, latency, or filtering warrants it; create typed indexes for filtered payload fields before ingestion. |
| **Ranking** | A configurable combination of lyric and audio similarity | Calibrate component scales and weights on validation queries. Specify behavior when one signal is absent; do not equate raw similarity with recommendation accuracy. |
| **Interface** | Streamlit + Plotly as an MVP candidate | Confirm that linked mood/feature views support the intended interactions. Keep UI-specific code outside the recommendation logic. |

Before ingesting a source into model processing, record whether its terms permit the intended use. Spotify's policy and API restrictions make source verification an early dependency; a third-party download alone does not establish permission. Choose a suitable alternative when necessary.

## Evaluation boundaries

- Freeze query cases, relevance judgments, and candidate constraints before final comparison. Keep tuning separate from held-out reporting.
- Compare **lyric-only, audio-only, seeded random, and hybrid** methods under the same protocol. Add ranking metrics such as Precision@5 or nDCG@5 only when suitable relevance judgments exist.
- MuSe offers tag-derived valence, arousal, and dominance estimates. Audit catalog joins and treat these as a noisy external reference, complemented by independent listener ratings.
- Do not feed held-out mood labels into ranking and then use those same labels to claim an independent mood evaluation.
- Measure data coverage and matching quality separately from perceived recommendation relevance. Report latency, diversity, and missing-data behavior alongside quality.
- Local LLM summaries and reranking are experimental branches of the design. Keep them only when they demonstrate useful gains at acceptable runtime cost.

## Primary implementation references

- [LRCLIB API](https://lrclib.net/docs)
- [Sentence Transformers model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
- [Qdrant filtered vector search](https://qdrant.tech/documentation/search-patterns/vector-search-filtering/)
- [scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls)
- [MuSe dataset](https://zenodo.org/records/4281165)
- [Spotify audio-feature access changes](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)
- [Spotify developer policy](https://developer.spotify.com/policy)
- [Streamlit application testing](https://docs.streamlit.io/develop/concepts/app-testing/get-started)
