Experiments consolidation

This folder is a consolidation point for experiment projects. It contains helper scripts and guidance to move existing experiment directories into `experiments/` while preserving history or producing standalone repositories.

What I added here:
- `experiments/.gitignore` — ignores `.env` files but lets `.env.example` be tracked.
- `experiments/migration/` — helper scripts and README with recommended commands.

Guidance (pick one):

1) Simple move inside the same repository (preserves file-level history):

  git mv cobac-experiments experiments/cobac-experiments
  git mv context-models experiments/context-models
  git commit -m "Move experiments into experiments/"

2) Extract an experiment into its own repository but preserve commit history (use `git subtree split` or `git filter-repo`). See `experiments/migration/` for scripts and notes.

Sanitization note:
- Do NOT commit your real `.env` files. Copy `.env.example` to `.env` locally and fill secrets.
- If history contains secrets, use `git filter-repo` or equivalent to remove them before publishing.

If you want, I can run the `git mv` moves for you locally, but I will not run `git` commands without your confirmation. I included scripts you can run now.
