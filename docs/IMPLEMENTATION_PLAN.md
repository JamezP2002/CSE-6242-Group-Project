# Implementation plan

This is a technical delivery plan for the song recommendation model and application. Dates are internal targets adapted from the supplied development timeline.

[Project](https://github.com/users/JamezP2002/projects/5) · [Milestones](https://github.com/JamezP2002/CSE-6242-Group-Project/milestones) · [Architecture](ARCHITECTURE.md)

## Build sequence

| Phase | Target | Implementation slice | Exit evidence |
|---|---|---|---|
| **01 · Data foundation** | Oct 28, 2026 | Verify data sources and usage; profile schema; audit lyric matching; pin the environment and architecture decisions. | Reproducible sample catalog, matching audit, data manifest, and agreed module contracts. |
| **02 · Baseline recommenders** | Nov 6, 2026 | Clean and join lyrics; freeze evaluation queries and splits; implement lyric, audio, and random retrieval; define multi-seed behavior. | Repeatable top-k results, filter/exclusion checks, and baseline metrics under one protocol. |
| **03 · Hybrid model refinement** | Nov 25, 2026 | Combine score components; handle missing lyrics and repetition; benchmark filtered retrieval. Test summaries/reranking only as conditional experiments. | Versioned configurations and comparisons showing quality, latency, and failure cases. |
| **04 · Application & evaluation** | Dec 2, 2026 | Integrate seed-song and mood controls, linked explanation views, blinded user ratings, and end-to-end checks. | Working app with verified flows and documented offline/user-study results. |
| **05 · Reproducible release** | Dec 4, 2026 | Package environment, acquisition/preprocessing/index commands, model revisions, examples, and limitations. | A clean-environment run reproduces the app and recorded evaluation. |

```mermaid
gantt
    title Technical development roadmap
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Data
    Data foundation             :data, 2026-10-14, 2026-10-28
    Lyrics cleaning             :clean, 2026-10-21, 2026-11-06
    section Recommendation
    Baseline recommenders       :base, 2026-10-28, 2026-11-06
    Hybrid model refinement     :hybrid, 2026-11-04, 2026-11-25
    section Application
    Interface and evaluation    :app, 2026-11-11, 2026-12-02
    Reproducible release        :release, 2026-11-18, 2026-12-04
```

Parallel work can use small fixtures while upstream components mature. GitHub issue dependencies identify the evidence required before a dependent task can be completed.

## First implementation slice

1. **Use a small, permitted catalog.** Agree required fields and stable IDs. Retrieve lyrics with matching metadata; retain a match status instead of silently dropping missing or instrumental tracks.
2. **Produce one vector per song.** Start with a pinned pretrained encoder. Compare a documented chunk-and-pool strategy against truncation for long lyrics; keep audio preprocessing independent.
3. **Return a top-five recommendation list.** Aggregate seed-song representations, apply metadata filters, exclude seed songs, deduplicate, and rank deterministically. Define and validate the fixed-mood mapping separately.
4. **Compare simple methods first.** Run lyric-only, audio-only, and seeded-random baselines on identical queries and candidate constraints. Tune hybrid weights on validation data, then freeze them for the held-out evaluation.
5. **Connect the application.** Use a shared recommendation function/contract. Selecting a result should update its mood-space and feature-comparison explanations. Test empty filters, unknown songs, and missing features.

## Proposed module boundaries

```text
src/beyond_the_beat/
  data/          # ingestion, matching, validation, preprocessing
  features/      # lyric encoding and audio transformations
  retrieval/     # exact search; optional Qdrant adapter
  ranking/       # hybrid score, exclusions, diversity policy
  evaluation/    # frozen queries, baselines, metrics, rating analysis
  app/           # application controls and linked visualizations
configs/         # versioned data, model, ranking and UI settings
tests/           # data, retrieval, ranking and application checks
```

These paths describe the planned structure; they have not been scaffolded. Keep large datasets, lyrics, model weights, generated indexes, and secrets outside source control unless their inclusion is explicitly permitted.

## Definition of a technical release

- The same configuration reproduces acquisition, features, index, recommendations, and evaluation.
- Tests cover matching/data contracts, seed exclusion, deduplication, filters, missing features, and essential app flows.
- Results report sample sizes and limitations, separating coverage, lyric accuracy, mood alignment, ranking relevance, diversity, and latency.
- Optional complexity is retained only with evidence that it improves the baseline within available resources.
