# Weekly implementation plan

All six current tasks belong to **Week 1**. Keep the issues broad and use their discussions for implementation decisions.

| Week | Task |
| --- | --- |
| 1 | Define the application architecture |
| 1 | Prepare Spotify song metadata |
| 1 | Collect and store lyrics from LRCLIB |
| 1 | Prepare audio and lyric embeddings |
| 1 | Prepare Moodify for mood comparison |
| 1 | Containerize the data, backend, and React UI |

The GitHub project has two views: **Board** tracks progress by Status, and **Weeks & tasks** groups all tasks by Week in one table. Future weeks belong in that same table; move or add tasks as the team plans them. GitHub Assignees records ownership.

The team should agree who implements each backend and React component within the architecture and integration discussions. Start with a manageable subset and compare audio-only, lyric-only, and mixed recommendations before scaling. Mood agreement is one evaluation signal and does not establish overall recommendation quality.

The React interaction should support selecting a song, adjusting audio/lyric weight, viewing nearby songs and their connections, and comparing mood labels where available. Model experiments and data preparation run outside the request path.

[Open the project](https://github.com/users/JamezP2002/projects/5).
