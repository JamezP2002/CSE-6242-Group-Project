# Weekly implementation plan

Keep the six team issues broad; use their discussion threads for decisions and progress. Weeks below are proposed handoff targets, not fixed deadlines or restrictions on when work starts.

| Week | Owners | Intended handoff |
| --- | --- | --- |
| 1 | James, Ian | Architecture sketch, shared track identifiers, and cleaned metadata sample |
| 2 | Chris, Tawhid | Matched lyrics, aligned audio/lyric representations, and an initial weighted-neighbor experiment |
| 3 | Nick, with the team | Cleaned Moodify reference, measured catalog overlap, and mood comparisons for example recommendation pairs |
| 4 | Renzo, with the team | Docker setup connecting data artifacts, the Python backend, and React for an end-to-end demo |

The team should agree who implements each backend and React component within the architecture and integration discussions. Individual issue owners coordinate their handoffs; this plan does not assume those components already exist.

Start with a manageable subset, compare audio-only, lyric-only, and mixed recommendations, and inspect examples before scaling. Decide how to handle unavailable lyrics and unmatched mood labels explicitly. Mood agreement is one evaluation signal and does not establish overall recommendation quality.

The React interaction should support selecting a song, adjusting audio/lyric weight, viewing nearby songs and their connections, and comparing mood labels where available. Model experiments and data preparation run outside the request path.

[Track progress in the weekly project](https://github.com/users/JamezP2002/projects/5).
