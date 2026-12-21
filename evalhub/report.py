"""Statistics (Wilson CI, exact McNemar), the summary table, and result files."""
import csv
import math
import os
from collections import Counter, defaultdict

from .systems import SYSTEMS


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
    lines = ["| System | Acc | 95% CI | Tokens/q | Tokens x A | Latency/q | Recovered | Broken | Gains vs A | Losses vs A | McNemar p |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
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
        secs = [r["secs"] for r in d.values()]
        lat = (f"{sum(secs) / n:.2f}s" if n and all(isinstance(v, (int, float)) for v in secs)
               else "n/a")   # n/a: mock run, or replies cached before latency was tracked
        lines.append(f"| {s}: {SYSTEMS[s][0]} | {k}/{n} = {k / n:.1%} | {lo:.1%}-{hi:.1%} | "
                     f"{tok:,.0f} | {mult} | {lat} | {rec} | {brk} | {gl} |")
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


def write_report(out_dir, rows, systems, header):
    """Write results.csv and summary.md to out_dir; return the summary table text."""
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, systems)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"{header}\n\n{summary}\n")
    return summary
