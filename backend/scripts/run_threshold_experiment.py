#!/usr/bin/env python3
"""
Run the end-to-end threshold experiment using the evaluator script.
This wrapper will create a sample dataset (if missing), optionally compute
embeddings with SBERT, then invoke `evaluate_similarity_threshold.py`.

Usage:
  python backend/scripts/run_threshold_experiment.py [--use-sbert] [--plot]

Outputs:
- threshold_results.csv (in dataset folder)
- threshold_results_topk.csv (top-k summary)
- optional PNG plot (if --plot)
"""

import argparse
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EVAL_SCRIPT = os.path.join(ROOT, 'backend', 'scripts', 'evaluate_similarity_threshold.py')
PREP_SCRIPT = os.path.join(ROOT, 'backend', 'scripts', 'prepare_threshold_sample.py')


def ensure_dataset(dataset_dir, use_sbert=False):
    corpus = os.path.join(dataset_dir, 'corpus_meta.csv')
    queries = os.path.join(dataset_dir, 'queries.csv')
    cemb = os.path.join(dataset_dir, 'corpus_embeddings.npy')
    qemb = os.path.join(dataset_dir, 'query_embeddings.npy')

    if not (os.path.exists(corpus) and os.path.exists(queries)):
        print('Sample dataset not found. Creating one now...')
        subprocess.run([sys.executable, PREP_SCRIPT, '--out-dir', dataset_dir, '--num-docs', '20', '--num-queries', '8'] + (['--use-sbert'] if use_sbert else []), check=True)

    if not (os.path.exists(cemb) and os.path.exists(qemb)):
        print('Embeddings not found. Generating (prepare script) ...')
        subprocess.run([sys.executable, PREP_SCRIPT, '--out-dir', dataset_dir] + (['--use-sbert'] if use_sbert else []), check=True)

    return corpus, cemb, queries, qemb


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-dir', default='backend/data/threshold_sample')
    parser.add_argument('--use-sbert', action='store_true')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--output', default=None, help='Path for results CSV (optional)')
    args = parser.parse_args()

    dataset_dir = os.path.abspath(args.dataset_dir)
    os.makedirs(dataset_dir, exist_ok=True)

    corpus_meta, corpus_emb, queries_csv, query_emb = ensure_dataset(dataset_dir, use_sbert=args.use_sbert)

    out_path = args.output or os.path.join(dataset_dir, 'threshold_results.csv')

    cmd = [sys.executable, EVAL_SCRIPT,
           '--corpus-meta', corpus_meta,
           '--corpus-emb', corpus_emb,
           '--queries', queries_csv,
           '--query-emb', query_emb,
           '--output', out_path]
    if args.plot:
        cmd.append('--plot')

    print('Running evaluator:')
    print(' '.join(cmd))
    subprocess.run(cmd, check=True)

    print('\nDone. Results saved to:', out_path)
    topk = os.path.splitext(out_path)[0] + '_topk.csv'
    print('Top-K summary:', topk)

    if args.plot:
        print('Plot created next to the output CSV (if matplotlib available).')
