#!/usr/bin/env python3
"""
GSM8K evaluation: does a verify -> classify -> recover loop actually help?

What changed compared with the notebooks
----------------------------------------
1. NO ANSWER-KEY LEAK. The ground truth is used only to score results (and, in
   the clearly labelled ORACLE condition E, to decide *whether* to retry, through
   a yes/no closure). It is never placed in any prompt, failure reason, or memory.
2. REALISTIC verifier (condition D): an independent re-solve, no answer key.
   The oracle version (E) is kept as an upper bound.
3. Fair comparison on the same fixed sample:
     A  single call (plain prompt)                      <- baseline
     B  single call + retrieved worked examples (RAG)   <- isolates the RAG effect
     C  B + retry on failure (no feedback, no agents)   <- "is it just a second try?"
     D  full pipeline, realistic verifier               <- the real system
     E  full pipeline, oracle verifier                  <- upper bound, NOT deployable
     F  best-of-3 majority vote on the plain prompt     <- cost-matched alternative
4. Cost, honest statistics: tokens per condition, 95% Wilson CIs, paired
   gains/losses vs baseline, exact McNemar p-value, verifier precision/recall.
5. Disk cache: a crashed or repeated run costs nothing for finished calls.

Usage
-----
  export GEMINI_API_KEY=...            # (in Colab: os.environ["GEMINI_API_KEY"] = "...")
  python run_gsm8k.py --n 100 --model gemini-3.5-flash-lite
  python run_gsm8k.py --dataset gsm-hard --n 100   # harder numbers, same question style
  python run_gsm8k.py --mock           # offline self-test, no API key needed

Requirements: google-genai, datasets, scikit-learn, numpy, scipy (optional).
The logic lives in the evalhub/ package; this file only parses arguments.
"""
import argparse
import os

from evalhub.datasets import DATASETS, load_gsm8k
from evalhub.llm import LLM
from evalhub.report import write_report
from evalhub.systems import Retriever, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=DATASETS,
                    help="gsm8k, or gsm-hard (same questions with larger, less common numbers)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--systems", default="A,B,C,D,E,F")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds to sleep after each real API call")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mock", action="store_true", help="offline self-test with a fake model")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test, tq, ta = load_gsm8k(args.n, args.seed, args.mock, args.dataset)

    llm = LLM(args.model, os.path.join(args.out, "cache.jsonl"), args.delay, args.mock)
    ret = Retriever(tq, ta)
    systems = [s.strip().upper() for s in args.systems.split(",")]

    rows = evaluate(llm, ret, test, systems, args.max_retries, args.mock)

    label = "gsm-hard (positive whole-number answers only)" if args.dataset == "gsm-hard" else args.dataset
    header = f"Dataset: {label} | Model: {args.model} | n={len(test)} | seed={args.seed} | max_retries={args.max_retries}"
    summary = write_report(args.out, rows, systems, header)
    print("\n" + summary)
    print(f"\nSaved {args.out}/results.csv and {args.out}/summary.md")


if __name__ == "__main__":
    main()
