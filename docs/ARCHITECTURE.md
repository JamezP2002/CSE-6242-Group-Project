# Data science architecture

The central system is an **offline, reproducible recommendation research pipeline**. Streamlit is the default lightweight frontend for inspecting its outputs. The design is proposed; no runtime implementation or measured gains are claimed yet.

## Two execution phases

**Research/build phase:** ingest and match data, perform EDA, define evaluation splits, prepare features, run baselines and hybrid experiments, analyze errors, and save the selected artifacts. Notebooks support exploration; shared Python modules make important processing and experiments repeatable.

**Demonstration phase:** a single Streamlit entrypoint loads saved artifacts and calls the local Python recommender. It presents seed-song/fixed-mood inputs, metadata filters, ranked results, and compact explanation plots. Keep ingestion, learned-transform fitting, and corpus-wide model computation out of UI callbacks.

```mermaid
sequenceDiagram
    actor Researcher
    actor Listener
    participant Pipeline as Offline research pipeline
    participant Artifacts as Versioned local artifacts
    participant UI as Streamlit demo
    participant Model as Local recommendation function
    Researcher->>Pipeline: Run EDA, feature preparation and experiments
    Pipeline-->>Researcher: Metrics, ablations and error analysis
    Researcher->>Artifacts: Freeze selected configuration and outputs
    UI->>Artifacts: Load catalog, features and configuration
    Listener->>UI: Select songs or mood and filters
    UI->>Model: Recommend using loaded artifacts
    Model-->>UI: Ranked songs and component scores
    UI-->>Listener: Results table and explanation plots
```

The MVP runs in one Python environment with direct function calls. A separate HTTP service or deployment platform is outside the current plan.

## Data and model decisions

| Component | Starting point | Scientific or implementation check |
|---|---|---|
| **Catalog and EDA** | Versioned local tabular data and stable song IDs | Audit provenance, joins, duplicates, missingness, lyric coverage, feature distributions, and available language/genre/artist slices. Save analysis figures. |
| **Lyrics** | LRCLIB matching and a repeatable cleaning pipeline | Audit ambiguous matches and search fallbacks. Preserve missing/instrumental/error statuses and quantify their impact on the experiment population. |
| **Lyric features** | Pinned pretrained encoder; `all-MiniLM-L6-v2` is a candidate | Compare chunking/pooling with truncation, record language support and the model's documented length limit, and save the encoding configuration. |
| **Audio features** | Available permitted numeric attributes | Fit learned transformations on training data and reuse them elsewhere; retain missing-feature flags. |
| **Retrieval** | Exact cosine search over local, song-ID-aligned arrays | Establish correctness, memory use and latency before considering Qdrant. Keep exact search as the reference implementation. |
| **Hybrid model** | Configurable normalized lyric/audio score combination | Tune weights on validation queries; ablate feature groups and fallback/diversity policies, then freeze the model for held-out reporting. |
| **Streamlit demo** | One simple UI over the local recommender | Load selected artifacts once and reuse them; UI changes must not change the experiment or model implementation. |

Verify source access and permitted transformations before ingestion. Live Spotify audio-feature access must not be assumed. Document the data/lyric storage and sharing decisions with the artifact manifest.

## Artifact boundary and local function

The research run should produce a processed catalog, song-ID-aligned feature arrays, fitted audio transforms, ranking configuration, and a manifest identifying data versions, model revisions, preprocessing settings and seeds. Save evaluation tables/figures separately from the selected model artifacts. Exact file formats can be chosen during implementation; local Parquet, NumPy arrays and JSON are sufficient starting options.

Define one shared Python function conceptually as `recommend(inputs, artifacts, config)`. Inputs specify seed IDs or a fixed mood, filters and top-k; outputs contain song IDs, ranks, component scores and missing-feature flags. Evaluation scripts and Streamlit call this same function. A new web API is not required.

## Evaluation is a core pipeline stage

- Freeze queries, relevance judgments and candidate constraints before final comparison. Document within-catalog retrieval versus unseen-song generalization, duplicate/artist overlap, and where transformations are fitted.
- Compare lyric-only, audio-only, seeded random and hybrid methods under identical conditions. Use ranking metrics only with suitable relevance judgments; distinguish them from mood alignment and data coverage.
- Run ablations, sensitivity checks and error analysis. Record configurations, seeds, sample sizes, uncertainty, runtime and available subgroup failure cases.
- Treat MuSe's tag-derived emotion scores as a noisy reference, complemented by independent listener ratings. Keep held-out evaluation labels out of ranking inputs.
- Keep LLM summaries, fine-tuning and reranking conditional on demonstrated benefit. Do not introduce infrastructure simply to support an unproven modeling extension.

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
