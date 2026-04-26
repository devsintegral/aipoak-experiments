Migration helpers

This directory contains helper scripts and recommended commands to either move experiment directories inside this repository or to extract them into separate repositories while preserving history.

Files:
- `migrate_with_git_mv.sh` — simple `git mv` script (fast, keeps history for moved files).
- `extract_repo_with_subtree.sh` — helper using `git subtree split` to create a clone containing only a subdirectory's history.

Important:
- Review and run these scripts locally. They call `git` and will modify your repository.
- Sanitize secrets before publishing (remove `.env` from commits or use `git filter-repo`).
