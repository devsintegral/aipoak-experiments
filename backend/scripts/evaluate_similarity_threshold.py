#!/usr/bin/env python3
"""
Evaluate retrieval metrics across similarity thresholds and top-K.

Inputs:
- `corpus_meta.csv`: columns `id,text` (id must be string)
- `corpus_embeddings.npy`: numpy array (N x D)
- `queries.csv`: columns `id,text,relevant_ids` where `relevant_ids` is comma- or semicolon-separated list of corpus ids
- `query_embeddings.npy` (optional): Q x D numpy array; if absent, the script expects precomputed query embeddings separately

Outputs:
- CSV with metrics per threshold saved to `--output` (default `threshold_results.csv`)
- Optional plots saved alongside the CSV

Usage example:
python backend/scripts/evaluate_similarity_threshold.py \
  --corpus-meta data/corpus_meta.csv \
  --corpus-emb data/corpus_embeddings.npy \
  --queries data/queries.csv \
  --query-emb data/query_embeddings.npy \
  --output results/threshold_results.csv

This script is provider-agnostic: compute embeddings with your chosen embedding provider (Gemini/OpenAI/SBERT) and save them as .npy, then run this evaluator to pick an operational threshold.
"""

import argparse
import os
import numpy as np
import json
import pandas as pd
from typing import List, Set


def load_meta(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"id": str})


def load_embeddings(path: str) -> np.ndarray:
    # Support both NumPy (.npy) and JSON (.json) array-of-arrays formats.
    lower = path.lower()
    if lower.endswith('.npy'):
        arr = np.load(path, allow_pickle=False)
    elif lower.endswith('.json'):
        with open(path, 'r') as fh:
            data = json.load(fh)
        arr = np.array(data, dtype=np.float32)
    else:
        # Try .npy load first, fall back to JSON
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception:
            with open(path, 'r') as fh:
                data = json.load(fh)
            arr = np.array(data, dtype=np.float32)

    if arr.ndim == 1:
        raise ValueError(f"Embeddings file {path} looks 1-D; expected N x D array")
    return arr.astype(np.float32)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def parse_relevant_ids(cell: str) -> Set[str]:
    if pd.isna(cell):
        return set()
    sep = "," if "," in str(cell) else ";"
    return {s.strip() for s in str(cell).split(sep) if s.strip()}


def compute_metrics_for_thresholds(
    sims: np.ndarray,
    corpus_ids: List[str],
    queries_rel: List[Set[str]],
    thresholds: List[float],
    topk_list: List[int] = [1, 5, 10],
):
    # sims: Q x C
    Q, C = sims.shape
    results = []

    # Precompute ranked indices for MRR/top-K
    ranked = np.argsort(-sims, axis=1)

    for t in thresholds:
        per_prec = []
        per_rec = []
        per_f1 = []
        per_mrr = []
        for qi in range(Q):
            rel = queries_rel[qi]
            s = sims[qi]
            pred_idx = np.where(s >= t)[0]
            num_pred = len(pred_idx)
            num_rel = len(rel)
            num_rel_pred = 0
            if num_pred > 0:
                pred_ids = {corpus_ids[i] for i in pred_idx}
                num_rel_pred = sum(1 for r in rel if r in pred_ids)
                prec = num_rel_pred / num_pred
            else:
                prec = 0.0
            rec = (num_rel_pred / num_rel) if num_rel > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_prec.append(prec)
            per_rec.append(rec)
            per_f1.append(f1)

            # MRR
            ranks = ranked[qi]
            rr = 0.0
            for rank_pos, idx in enumerate(ranks, start=1):
                if corpus_ids[idx] in rel:
                    rr = 1.0 / rank_pos
                    break
            per_mrr.append(rr)

        results.append(
            {
                "threshold": t,
                "mean_precision": float(np.mean(per_prec)),
                "mean_recall": float(np.mean(per_rec)),
                "mean_f1": float(np.mean(per_f1)),
                "mean_mrr": float(np.mean(per_mrr)),
            }
        )

    # Top-K baseline metrics
    topk_results = []
    for k in topk_list:
        per_prec = []
        per_mrr = []
        for qi in range(Q):
            rel = queries_rel[qi]
            ranks = ranked[qi][:k]
            top_ids = [corpus_ids[i] for i in ranks]
            prec = sum(1 for idd in top_ids if idd in rel) / k
            per_prec.append(prec)
            # MRR computed using full ranked list
            rr = 0.0
            for rank_pos, idx in enumerate(ranked[qi], start=1):
                if corpus_ids[idx] in rel:
                    rr = 1.0 / rank_pos
                    break
            per_mrr.append(rr)
        topk_results.append({"k": k, "mean_precision": float(np.mean(per_prec)), "mean_mrr": float(np.mean(per_mrr))})

    return results, topk_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-meta", required=True)
    p.add_argument("--corpus-emb", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--query-emb", required=False)
    p.add_argument("--output", required=False, default="threshold_results.csv")
    p.add_argument("--thresholds", required=False, default=None, help="comma-separated thresholds, e.g. 0.4,0.45,0.5")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    corpus_meta = load_meta(args.corpus_meta)
    corpus_emb = load_embeddings(args.corpus_emb)
    corpus_ids = list(corpus_meta["id"].astype(str))
    if corpus_emb.shape[0] != len(corpus_ids):
        raise ValueError("corpus_embeddings rows != corpus_meta rows")

    queries_df = pd.read_csv(args.queries, dtype={"id": str})
    queries_rel = [parse_relevant_ids(r) for r in queries_df.get("relevant_ids", pd.Series(["" for _ in range(len(queries_df))]))]

    if args.query_emb:
        query_emb = load_embeddings(args.query_emb)
    else:
        raise ValueError("No query embeddings provided. Precompute query embeddings and pass --query-emb path")

    if query_emb.shape[1] != corpus_emb.shape[1]:
        raise ValueError("Embedding dimensionality mismatch between queries and corpus")

    # Verify query embeddings align with the queries CSV. If there are extra
    # embeddings (e.g. an extra batch item), truncate them with a warning.
    num_queries_meta = len(queries_df)
    if query_emb.shape[0] != num_queries_meta:
        if query_emb.shape[0] > num_queries_meta:
            print(
                f"Warning: query embeddings file has {query_emb.shape[0]} rows but queries file has {num_queries_meta} rows; truncating embeddings to match queries."
            )
            query_emb = query_emb[:num_queries_meta]
        else:
            raise ValueError(
                f"Query embeddings has {query_emb.shape[0]} rows but queries file has {num_queries_meta} rows. Recompute embeddings or provide matching file"
            )

    # Normalize and compute similarities in a memory-friendly way (queries x corpus)
    corpus_emb_n = normalize_rows(corpus_emb)
    query_emb_n = normalize_rows(query_emb)

    sims = query_emb_n.dot(corpus_emb_n.T)  # Q x C

    if args.thresholds:
        thresholds = [float(x) for x in args.thresholds.split(",")]
    else:
        thresholds = list(np.round(np.arange(0.4, 0.91, 0.05), 2))

    results, topk_results = compute_metrics_for_thresholds(sims, corpus_ids, queries_rel, thresholds)

    out_df = pd.DataFrame(results)
    topk_df = pd.DataFrame(topk_results)

    # Save results
    out_dir = os.path.dirname(args.output) or "."
    os.makedirs(out_dir, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    topk_csv = os.path.splitext(args.output)[0] + "_topk.csv"
    topk_df.to_csv(topk_csv, index=False)

    print(f"Saved threshold results to {args.output} and top-k results to {topk_csv}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            plt.plot(out_df["threshold"], out_df["mean_precision"], label="Precision")
            plt.plot(out_df["threshold"], out_df["mean_recall"], label="Recall")
            plt.plot(out_df["threshold"], out_df["mean_f1"], label="F1")
            plt.xlabel("Cosine similarity threshold")
            plt.ylabel("Metric")
            plt.legend()
            plot_path = os.path.splitext(args.output)[0] + "_thresholds.png"
            plt.savefig(plot_path)
            print(f"Saved plot to {plot_path}")
        except Exception as e:
            print("Plotting failed (matplotlib missing?):", e)


if __name__ == "__main__":
    main()
