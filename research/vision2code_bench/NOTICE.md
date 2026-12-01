# Third-party code and data

This package contains integration code for 3DHarnessBench, CC-HARD/LaTCoder, VFIG, AnimWeb, DrawAI, and Code2Video-Compass. Their licenses and access conditions remain applicable. Official source repositories and exact revisions are listed in `locks/official-repos.json`. The bootstrap command fetches their code into the directory selected by the `repos` configuration field. `patches/` records local modifications to that source and does not replace upstream license notices.

The harness implementation remains in NemoRL (Apache-2.0), with its pinned Gym and OpenHands dependencies. Refer to their respective licenses. This repository does not grant additional rights over upstream code, benchmark media, fonts, browser binaries, or model weights. Historical local adapter provenance is retained in `locks/adapter-provenance.json`.
