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
  python run_gsm8k.py --n 100 --model gemini-2.5-flash-lite
  python run_gsm8k.py --mock           # offline self-test, no API key needed

Requirements: google-genai, datasets, scikit-learn, numpy, scipy (optional).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAILURE_TYPES = ["ARITHMETIC_ERROR", "MISREAD_PROBLEM", "MISSING_CONSTRAINT", "LOGIC_GAP"]

# --------------------------------------------------------------------------- prompts
SOLVE_PLAIN = """Solve the math word problem step by step.
State ONLY the final numeric answer on the last line.
Do not include units, currency symbols, or commas.

Problem:
{q}"""

SOLVE_RAG = """You are a math solver. Use the worked examples below as a guide,
then solve the new problem step by step.
State ONLY the final numeric answer on the last line.
Do not include units, currency symbols, or commas.

=== Relevant Worked Examples ===
{examples}

=== New Problem ===
{q}
{feedback_block}"""

# Independent verification: a differently-worded, careful re-solve that never sees the claim.
VERIFY_SOLVE = """Solve this problem carefully and independently. Check every arithmetic step
twice and re-read the question to confirm what is being asked.
State ONLY the final numeric answer on the last line, with no units or commas.

Problem:
{q}"""

CLASSIFY = """Classify this math reasoning failure into exactly one category.

Problem     : {q}
Wrong Output: {output}
Failure Note: {reason}

Categories (pick ONLY one):
- ARITHMETIC_ERROR    : Correct approach but wrong calculation
- MISREAD_PROBLEM     : Misunderstood what the problem is asking
- MISSING_CONSTRAINT  : Ignored a condition or constraint in the problem
- LOGIC_GAP           : Correct numbers but flawed reasoning chain

Respond with ONLY the category name, nothing else."""

RECOVERY = {
    "ARITHMETIC_ERROR": """You are a math recovery agent. The previous attempt contained a CALCULATION MISTAKE.
Problem: {q}
Previous (rejected) output: {output}
Feedback: {reason}
Redo every arithmetic operation from scratch, showing each step explicitly.
State ONLY the corrected final numeric answer on the last line.""",
    "MISREAD_PROBLEM": """You are a math recovery agent. The previous attempt MISUNDERSTOOD THE QUESTION.
Problem: {q}
Previous (rejected) output: {output}
Feedback: {reason}
Re-read the problem carefully and identify exactly what quantity is asked for.
State ONLY the final numeric answer on the last line.""",
    "MISSING_CONSTRAINT": """You are a math recovery agent. The previous attempt IGNORED A CONSTRAINT.
Problem: {q}
Previous (rejected) output: {output}
Feedback: {reason}
List every constraint in the problem before solving, then satisfy all of them.
State ONLY the final numeric answer on the last line.""",
    "LOGIC_GAP": """You are a math recovery agent. The previous attempt had a FLAWED REASONING CHAIN.
Problem: {q}
Previous (rejected) output: {output}
Feedback: {reason}
Rebuild the reasoning from premises to conclusion, justifying each step.
State ONLY the final numeric answer on the last line.""",
}


# --------------------------------------------------------------------------- numbers
def normalize_answer(text: str) -> str:
    text = re.sub(r"[$,€£%]", "", text or "")
    nums = re.findall(r"-?\d+\.?\d*", text)
    return nums[-1].rstrip(".") if nums else ""


def extract_gt(answer_text: str) -> str:
    return normalize_answer(answer_text.split("####")[-1])


def same(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- LLM wrapper
@dataclass
class Trace:
    """Token/latency accounting for one question under one system."""
    tin: int = 0
    tout: int = 0
    calls: int = 0
    secs: float = 0.0

    def add(self, tin, tout, secs):
        self.tin += tin
        self.tout += tout
        self.calls += 1
        self.secs += secs


class LLM:
    def __init__(self, model, cache_path, delay=1.0, mock=False):
        self.model, self.delay, self.mock = model, delay, mock
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["k"]] = rec
        self.client = None
        self.mock_gt = None  # mock mode only: used to PROVE the key never reaches a prompt
        self.seen = []       # mock mode only: every model reply for the current question
        if not mock:
            from google import genai
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise SystemExit("Set GEMINI_API_KEY (or use --mock).")
            self.client = genai.Client(api_key=key)

    def begin_question(self, gt):
        """Mock mode only: arm the leak detector for one question."""
        self.mock_gt, self.seen = gt, []

    def _leak_check(self, prompt):
        # The key may appear in a prompt only if some MODEL REPLY already produced that number
        # (e.g. an independent re-solve that happened to be right). Anything else is a leak.
        gt = self.mock_gt
        if gt is not None and str(gt) in prompt and not any(str(gt) in t for t in self.seen):
            raise AssertionError(f"ANSWER KEY LEAKED INTO PROMPT: {gt}")

    def ask(self, prompt, tr: Trace, temperature=0.0, salt=""):
        if self.mock:
            self._leak_check(prompt)
        key = hashlib.sha256(f"{self.model}|{temperature}|{salt}|{prompt}".encode()).hexdigest()
        t0 = time.time()
        if key in self.cache:
            rec = self.cache[key]
        else:
            text, tin, tout = self._call(prompt, temperature, salt)
            rec = {"k": key, "text": text, "tin": tin, "tout": tout}
            self.cache[key] = rec
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if self.delay and not self.mock:
                time.sleep(self.delay)
        # tokens are counted even for cached replies, so cost reflects the experiment, not the cache
        tr.add(rec["tin"], rec["tout"], time.time() - t0)
        if self.mock:
            self.seen.append(rec["text"])
        return rec["text"]

    def _call(self, prompt, temperature, salt):
        if self.mock:
            return mock_llm(prompt, temperature, salt, self.mock_gt)  # leak check lives in ask()
        from google.genai import types
        last = None
        for attempt in range(4):
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=types.GenerateContentConfig(temperature=temperature))
                text = (r.text or "").strip()
                if not text:
                    raise RuntimeError("empty response")
                um = getattr(r, "usage_metadata", None)
                tin = getattr(um, "prompt_token_count", 0) or 0
                tout = (getattr(um, "candidates_token_count", 0) or 0) + \
                       (getattr(um, "thoughts_token_count", 0) or 0)
                return text, tin, tout
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"  [API error {attempt + 1}/4] {e}")
                time.sleep(5 * (attempt + 1))
        # Do not cache or fabricate: stop loudly. Re-running resumes from the cache.
        raise RuntimeError(f"LLM call failed after retries: {last}")


# --------------------------------------------------------------------------- retrieval
class Retriever:
    def __init__(self, train_q, train_a):
        self.q, self.a = train_q, train_a
        self.vec = TfidfVectorizer()
        self.mat = self.vec.fit_transform(train_q)

    def examples(self, query, k=3):
        sims = cosine_similarity(self.vec.transform([query]), self.mat).ravel()
        idx = np.argsort(sims)[::-1][:k]
        return "\n\n---\n\n".join(
            f"Example Problem:\n{self.q[i]}\nExample Solution:\n{self.a[i]}" for i in idx)


class FailureMemory:
    """Past failures from OTHER questions. Stores wrong answers and reasons -- never the key."""
    def __init__(self, retriever):
        self.items, self.r = [], retriever

    def add(self, q, wrong, ftype, reason):
        self.items.append({"q": q, "wrong": wrong, "type": ftype, "reason": reason})

    def similar(self, q, k=2):
        pool = [m for m in self.items if m["q"] != q]
        if not pool:
            return ""
        sims = cosine_similarity(self.r.vec.transform([q]),
                                 self.r.vec.transform([m["q"] for m in pool])).ravel()
        top = np.argsort(sims)[::-1][:k]
        return "\n\n---\n\n".join(
            f"Past failure [{pool[i]['type']}]:\nProblem: {pool[i]['q']}\n"
            f"Wrong answer: {pool[i]['wrong']}\nWhy wrong: {pool[i]['reason']}" for i in top)


# --------------------------------------------------------------------------- agents
def solve_plain(llm, q, tr, temperature=0.0, salt=""):
    return llm.ask(SOLVE_PLAIN.format(q=q), tr, temperature, salt)


def execute(llm, ret, q, tr, feedback="", temperature=0.0, salt=""):
    fb = f"\n=== Feedback on a previous attempt ===\n{feedback}\n" if feedback else ""
    return llm.ask(SOLVE_RAG.format(examples=ret.examples(q), q=q, feedback_block=fb),
                   tr, temperature, salt)


def verify_realistic(llm, q, claimed, tr):
    """No answer key: re-solve independently and compare numbers."""
    other = normalize_answer(llm.ask(VERIFY_SOLVE.format(q=q), tr, 0.3, "verify"))
    if not other:
        return False, "verifier produced no answer"          # no evidence -> accept
    if same(other, claimed):
        return False, "independent re-solve agrees"
    return True, f"an independent re-solve got {other}, which disagrees with the claimed answer"


def classify(llm, q, output, reason, tr):
    raw = llm.ask(CLASSIFY.format(q=q, output=output, reason=reason), tr).strip().upper()
    return raw if raw in FAILURE_TYPES else "ARITHMETIC_ERROR"


def recover(llm, mem, q, output, reason, ftype, tr):
    past = mem.similar(q)
    block = f"\n\n=== Similar past failures on other problems ===\n{past}\n" if past else ""
    return llm.ask(RECOVERY[ftype].format(q=q, output=output, reason=reason) + block, tr)


# --------------------------------------------------------------------------- systems
@dataclass
class Result:
    final: str
    first: str
    attempts: int
    flagged_first: bool = False
    ftypes: list = field(default_factory=list)


def sys_A(ctx, q, check=None):          # single plain call
    a = normalize_answer(solve_plain(ctx.llm, q, ctx.tr))
    return Result(a, a, 1)


def sys_B(ctx, q, check=None):          # single call + RAG examples
    a = normalize_answer(execute(ctx.llm, ctx.ret, q, ctx.tr))
    return Result(a, a, 1)


def sys_C(ctx, q, check=None):          # RAG call + plain retry (no feedback, no agents)
    out = execute(ctx.llm, ctx.ret, q, ctx.tr)
    first = final = normalize_answer(out)
    flagged_first, attempts = False, 1
    for n in range(ctx.max_retries + 1):
        flagged, _ = verify_realistic(ctx.llm, q, final, ctx.tr)
        if n == 0:
            flagged_first = flagged
        if not flagged or n == ctx.max_retries:
            break
        attempts += 1
        final = normalize_answer(execute(ctx.llm, ctx.ret, q, ctx.tr, temperature=0.7, salt=f"retry{n}"))
    return Result(final, first, attempts, flagged_first)


def _pipeline(ctx, q, verify):
    feedback, ftypes, flagged_first = "", [], False
    first = final = ""
    for n in range(ctx.max_retries + 1):
        out = execute(ctx.llm, ctx.ret, q, ctx.tr, feedback=feedback)
        final = normalize_answer(out)
        if n == 0:
            first = final
        flagged, reason = verify(q, final)
        if n == 0:
            flagged_first = flagged
        if not flagged or n == ctx.max_retries:
            return Result(final, first, n + 1, flagged_first, ftypes)
        ftype = classify(ctx.llm, q, final, reason, ctx.tr)
        ftypes.append(ftype)
        ctx.mem.add(q, final, ftype, reason)
        feedback = recover(ctx.llm, ctx.mem, q, final, reason, ftype, ctx.tr)
    return Result(final, first, ctx.max_retries + 1, flagged_first, ftypes)


def sys_D(ctx, q, check=None):          # full pipeline, REALISTIC verifier
    return _pipeline(ctx, q, lambda qq, a: verify_realistic(ctx.llm, qq, a, ctx.tr))


def sys_E(ctx, q, check=None):          # full pipeline, ORACLE verifier (upper bound)
    def oracle(qq, a):
        ok = check(a)                    # yes/no only: the key itself never leaves the closure
        return (not ok), "the checker marked this answer as incorrect"
    return _pipeline(ctx, q, oracle)


def sys_F(ctx, q, check=None):          # best-of-3 majority vote, plain prompt
    votes = [normalize_answer(solve_plain(ctx.llm, q, ctx.tr, 0.7, f"vote{i}")) for i in range(3)]
    votes = [v for v in votes if v]
    if not votes:
        return Result("", "", 3)
    norm = [str(float(v)) if v.replace(".", "", 1).lstrip("-").isdigit() else v for v in votes]
    best = Counter(norm).most_common(1)[0][0]
    final = votes[norm.index(best)]
    return Result(final, votes[0], 3)


SYSTEMS = {"A": ("single call", sys_A), "B": ("single + RAG examples", sys_B),
           "C": ("RAG + plain retry", sys_C), "D": ("full pipeline (realistic verifier)", sys_D),
           "E": ("full pipeline (ORACLE verifier, upper bound)", sys_E),
           "F": ("best-of-3 vote", sys_F)}


@dataclass
class Ctx:
    llm: LLM
    ret: Retriever
    mem: FailureMemory
    tr: Trace
    max_retries: int


# --------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(gains, losses):
    if gains + losses == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return binomtest(gains, gains + losses, 0.5).pvalue
    except Exception:  # noqa: BLE001
        return float("nan")


def summarize(rows, systems):
    by = defaultdict(dict)
    for r in rows:
        by[r["system"]][r["idx"]] = r
    base = by.get("A", {})
    lines = ["| System | Acc | 95% CI | Tokens/q | Cost x A | Recovered | Broken | Gains vs A | Losses vs A | McNemar p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    base_tok = (sum(r["tin"] + r["tout"] for r in base.values()) / max(len(base), 1)) if base else None
    for s in systems:
        d = by[s]
        n = len(d)
        k = sum(r["correct"] for r in d.values())
        lo, hi = wilson(k, n)
        tok = sum(r["tin"] + r["tout"] for r in d.values()) / max(n, 1)
        rec = sum(1 for r in d.values() if not r["first_correct"] and r["correct"])
        brk = sum(1 for r in d.values() if r["first_correct"] and not r["correct"])
        if base and s != "A":
            gains = sum(1 for i, r in d.items() if r["correct"] and not base[i]["correct"])
            losses = sum(1 for i, r in d.items() if not r["correct"] and base[i]["correct"])
            p = mcnemar_p(gains, losses)
            gl = f"{gains} | {losses} | {p:.3f}"
        else:
            gl = "- | - | -"
        mult = f"{tok / base_tok:.2f}x" if base_tok else "-"
        lines.append(f"| {s}: {SYSTEMS[s][0]} | {k}/{n} = {k / n:.1%} | {lo:.1%}-{hi:.1%} | "
                     f"{tok:,.0f} | {mult} | {rec} | {brk} | {gl} |")
    out = "\n".join(lines)

    if "D" in by:   # how good is the realistic verifier at spotting wrong first attempts?
        d = by["D"]
        tp = sum(1 for r in d.values() if r["flagged_first"] and not r["first_correct"])
        fp = sum(1 for r in d.values() if r["flagged_first"] and r["first_correct"])
        fn = sum(1 for r in d.values() if not r["flagged_first"] and not r["first_correct"])
        tn = sum(1 for r in d.values() if not r["flagged_first"] and r["first_correct"])
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec_ = tp / (tp + fn) if tp + fn else float("nan")
        out += (f"\n\nRealistic verifier (D) on first attempts: TP={tp} FP={fp} FN={fn} TN={tn} "
                f"| precision={prec:.2f} recall={rec_:.2f}")
        ft = Counter(t for r in d.values() for t in r["ftypes"].split("|") if t)
        if ft:
            out += "\nFailure types seen in D: " + ", ".join(f"{k}={v}" for k, v in ft.most_common())
    return out


# --------------------------------------------------------------------------- mock (offline self-test)
def mock_llm(prompt, temperature, salt, gt):
    """Deterministic fake model (leak detection is done in LLM.ask)."""
    h =int(hashlib.sha256(f"{prompt}|{temperature}|{salt}".encode()).hexdigest(), 16)
    rnd = (h % 10_000) / 10_000
    if prompt.startswith("Classify this math reasoning failure"):
        return FAILURE_TYPES[h % 4], 50, 5
    p_ok = 0.70
    if "Previous (rejected) output" in prompt or "Feedback on a previous attempt" in prompt:
        p_ok = 0.80
    if "independently" in prompt:
        p_ok = 0.75
    right = rnd < p_ok
    ans = gt if (right and gt is not None) else (int(gt) + 1 + h % 5 if gt is not None else 0)
    return f"step by step...\n{ans}", 200, 60


def mock_data(n):
    test = [{"question": f"Q{i}: a tank holds {20 + i} liters, {3 + i % 7} are added {2 + i % 5} times. Total?",
             "answer": f"reasoning #### {70000 + 97 * i}"} for i in range(n)]
    train_q = [f"T{j}: a basket has {j + 2} apples and {j % 5 + 1} more are added. How many?" for j in range(30)]
    train_a = [f"{j + 2} + {j % 5 + 1} = {j + 3 + j % 5}\n#### {j + 3 + j % 5}" for j in range(30)]
    return test, train_q, train_a


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="gemini-2.5-flash-lite")
    ap.add_argument("--systems", default="A,B,C,D,E,F")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds to sleep after each real API call")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mock", action="store_true", help="offline self-test with a fake model")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.mock:
        test, tq, ta = mock_data(args.n)
    else:
        from datasets import load_dataset
        test = list(load_dataset("openai/gsm8k", "main", split="test"))
        train = load_dataset("openai/gsm8k", "main", split="train")
        tq, ta = list(train["question"]), list(train["answer"])
    random.Random(args.seed).shuffle(test)
    test = test[:args.n]

    llm = LLM(args.model, os.path.join(args.out, "cache.jsonl"), args.delay, args.mock)
    ret = Retriever(tq, ta)
    systems = [s.strip().upper() for s in args.systems.split(",")]

    rows = []
    for s in systems:
        name, fn = SYSTEMS[s]
        print(f"\n=== {s}: {name} ===")
        mem = FailureMemory(ret)             # each system gets its own fresh memory
        for i, sample in enumerate(test):
            q, gt = sample["question"], extract_gt(sample["answer"])
            llm.begin_question(gt if args.mock else None)
            ctx = Ctx(llm, ret, mem, Trace(), args.max_retries)
            res = fn(ctx, q, check=lambda a, gt=gt: same(a, gt))
            rows.append({
                "system": s, "idx": i, "ground_truth": gt, "final": res.final,
                "correct": same(res.final, gt), "first_correct": same(res.first, gt),
                "attempts": res.attempts, "flagged_first": res.flagged_first,
                "ftypes": "|".join(res.ftypes), "tin": ctx.tr.tin, "tout": ctx.tr.tout,
                "calls": ctx.tr.calls, "secs": round(ctx.tr.secs, 2), "question": q[:120],
            })
            if (i + 1) % 10 == 0:
                acc = sum(r["correct"] for r in rows if r["system"] == s) / (i + 1)
                print(f"  {i + 1}/{len(test)}  running accuracy {acc:.1%}")

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, systems)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(f"Model: {args.model} | n={len(test)} | seed={args.seed} | max_retries={args.max_retries}\n\n{summary}\n")
    print("\n" + summary)
    print(f"\nSaved {args.out}/results.csv and {args.out}/summary.md")


if __name__ == "__main__":
    main()
