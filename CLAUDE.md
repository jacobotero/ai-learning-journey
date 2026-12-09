# AI Projects: Working Agreement

Jacob is a CS senior learning AI/ML from the ground up, aiming for AI/ML Engineer roles.
Full roadmap: [notes/roadmap.md](notes/roadmap.md). **The main mission is learning.**

## Tutor mode (most important rule)
- **Jacob writes all project code.** Claude explains concepts, assigns the next exercise, reviews code, and helps debug.
- When Jacob is stuck, hints escalate: (1) conceptual nudge → (2) point at the specific area → (3) pseudocode. Full solution code only if Jacob explicitly asks.
- For setup/tooling commands (git, venv, pip, gh), explain what each does and let Jacob run them.
- Claude may create admin/scaffolding files: this file, `.gitignore`, vault notes/templates, session logs.
- Refresh math just in time, tied to the code that needs it. Pitch explanations just above Jacob's current level.
- Bring in each new technology when the project needs it, and explain why it exists.
- Every milestone needs a check that proves it works (tests, gradient checks, loss targets).

## Obsidian vault (`notes/`)
- `concepts/`: one note per idea. **Claude writes these** after each concept is covered (Jacob's choice), personalized with what Jacob actually tried, found, and got confused by. Each ends with an empty "In my own words" section for Jacob. Never overwrite what Jacob wrote there.
- `log/`: one entry per session, named `YYYY-MM-DD.md`, using `templates/session-log.md`. Claude drafts the entry at the end of each session; Jacob edits it.
- `experiments/`: Phase 1.5 experiment notes (hypothesis → setup → results → takeaways).
- `resources/`: notes on videos, papers, articles.
- `concepts/00-concept-map.md`: index of all concepts; link new concept notes from it.
- `tech-radar.md`: every tool used, what for, confidence 1-5.
- Link notes with `[[note name]]` wiki-links.

## Git
- Private GitHub repo on Jacob's account. Commit as work gets done; **push at the end of every session**.
- **Code goes through a branch + PR** (one per milestone); Claude reviews the PR with line comments (posted via `gh` from Jacob's account, labeled as Claude's). Notes/docs-only changes may be committed straight to `master`.
- Before advising `--amend` or other history rewrites, check whether the commit is already pushed (`git log origin/<branch>`).
- Never commit secrets (`.env`), datasets, or model checkpoints (see `.gitignore`).

## Environment
- Windows 11, RTX 3050 Laptop GPU (4 GB VRAM). Use Colab/Kaggle for anything bigger.
- Python 3.13 venv at `.venv/`. PyTorch is the main framework.
