"""Prompts, agents, the evaluated systems A-F, and the loop that runs them."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .datasets import extract_gt
from .llm import LLM, Trace
from .scoring import normalize_answer, same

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


# --------------------------------------------------------------------------- evaluation loop
def evaluate(llm, ret, test, systems, max_retries, mock=False):
    """Run each system on every question; return one scored row per (system, question).

    The ground truth is used only for scoring and, via a yes/no closure, by the oracle (E).
    """
    rows = []
    for s in systems:
        name, fn = SYSTEMS[s]
        print(f"\n=== {s}: {name} ===")
        mem = FailureMemory(ret)             # each system gets its own fresh memory
        for i, sample in enumerate(test):
            q, gt = sample["question"], extract_gt(sample["answer"])
            llm.begin_question(gt if mock else None)
            ctx = Ctx(llm, ret, mem, Trace(), max_retries)
            res = fn(ctx, q, check=lambda a, gt=gt: same(a, gt))
            rows.append({
                "system": s, "idx": i, "ground_truth": gt, "final": res.final,
                "correct": same(res.final, gt), "first_correct": same(res.first, gt),
                "attempts": res.attempts, "flagged_first": res.flagged_first,
                "ftypes": "|".join(res.ftypes), "tin": ctx.tr.tin, "tout": ctx.tr.tout,
                "calls": ctx.tr.calls, "secs": round(ctx.tr.secs, 2) if ctx.tr.secs_known else "", "question": q[:120],
            })
            if (i + 1) % 10 == 0:
                acc = sum(r["correct"] for r in rows if r["system"] == s) / (i + 1)
                print(f"  {i + 1}/{len(test)}  running accuracy {acc:.1%}")
    return rows
