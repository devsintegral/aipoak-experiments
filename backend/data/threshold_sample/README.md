Threshold experiment sample data

Files:
- corpus_meta.csv: id,text
- queries.csv: id,text,relevant_ids (comma-separated)

How to run the experiment (uses the repository evaluator):

1. Install Python deps (optional if you want SBERT embedding):

```bash
pip install numpy pandas sentence-transformers matplotlib
```

2. Create embeddings and run the pipeline (SBERT, optional):

```bash
python backend/scripts/run_threshold_experiment.py --use-sbert --plot
```

If `--use-sbert` is not provided, deterministic random embeddings will be used (useful for dry-runs). The evaluator will write `threshold_results.csv` and `threshold_results_topk.csv` in this folder.
