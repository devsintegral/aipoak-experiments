CoBAC experiments (pointer)

This repository contains the CoBAC experiments. The original directory is currently located at `cobac-experiments/` at the repository root.

To relocate the directory into `experiments/` while preserving history, run the script in `experiments/migration/migrate_with_git_mv.sh` or run:

  git mv cobac-experiments experiments/cobac-experiments
  git commit -m "Move CoBAC experiments into experiments/"

If you prefer to extract this experiment into its own repository preserving history, see `experiments/migration/extract_repo_with_subtree.sh`.
