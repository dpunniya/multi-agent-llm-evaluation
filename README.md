# EvalHub: LLM & Agent Evaluation

[![tests](https://github.com/dpunniya/multi-agent-llm-evaluation/actions/workflows/tests.yml/badge.svg)](https://github.com/dpunniya/multi-agent-llm-evaluation/actions/workflows/tests.yml)

EvalHub compares versions of an LLM system on the same test questions and reports, side by side, how accurate each version is, how many tokens it uses, and which questions it gets wrong. The question it is built to answer: **does a more complex setup (retrieval, retries, multiple agents) actually beat a simple one, or does it only cost more?**

> **Status: early development.** EvalHub is currently a command-line tool that evaluates setups on the GSM8K math benchmark (and its harder variant, GSM-Hard) using Google Gemini. The API, database, dashboard and deployment are planned and **not built yet** (see [Roadmap](#roadmap)).

---

## First result (GSM8K, n = 100)

Same 100 questions (GSM8K test split, seed 42) for every setup. Model: `gemini-3.5-flash-lite`, max 2 retries. Run on 2026-11-30. Full output: [`results_100/summary.md`](results_100/summary.md), per-question rows: [`results_100/results.csv`](results_100/results.csv).

| Setup | Accuracy | 95% CI | Tokens / question | Tokens vs A | Gains vs A | Losses vs A | McNemar p |
|---|---|---|---|---|---|---|---|
| A: single call | 98 / 100 | 93.0–99.4% | 302 | 1.00× | – | – | – |
| B: single call + retrieved examples | 95 / 100 | 88.8–97.8% | 872 | 2.89× | 0 | 3 | 0.250 |
| D: 4-agent pipeline (realistic verifier) | 97 / 100 | 91.5–99.0% | 1,403 | 4.65× | 0 | 1 | 1.000 |

Verifier in D, on first attempts: 3 true positives, 0 false positives, 2 false negatives, 95 true negatives (precision 1.00, recall 0.60). Of the 3 flagged answers, 2 were recovered and none were broken.

**How to read it**

- No setup beat the single call in a statistically meaningful way. The pipeline used **4.65× more tokens** with no measurable accuracy gain on this benchmark and model.
- B's accuracy (95%) equals the pipeline's first-attempt accuracy, because D's first attempt uses the same prompt as B. Most of what the pipeline's recovery step fixed were errors introduced by the retrieved examples. With only 3 differing questions (p = 0.25), treat this as a signal, not a conclusion.
- The model is close to the ceiling on GSM8K (98%), leaving only 2–5 errors to study. A harder benchmark or a weaker model is needed to test whether recovery helps when there are more mistakes to fix.
- Token ratios are not dollar costs: input and output tokens are priced differently, and prices change.
- Setups C, E and F have not yet been run against the real API.

---

## What it compares

Every setup answers the same fixed sample of questions.

| | Setup | Question it answers |
|---|---|---|
| A | Single plain call | Baseline |
| B | Single call + 3 retrieved worked examples (TF-IDF) | Does retrieval alone help? |
| C | B + plain retry when the verifier disagrees (no feedback, no agents) | Is any gain just a second try? |
| D | 4-agent pipeline: execute → verify → classify failure → recover | The full system |
| E | Same pipeline with an **oracle** verifier | Upper bound only. **Not deployable**: it uses the answer key to decide *whether* to retry |
| F | Best-of-3 majority vote on the plain prompt | Does a simple vote do as well as the agents? |

**The realistic verifier** (C and D) solves the question again independently, with a differently worded prompt and no access to the answer key, and flags the answer if the two numbers disagree.

**The pipeline** (D) classifies each flagged failure as `ARITHMETIC_ERROR`, `MISREAD_PROBLEM`, `MISSING_CONSTRAINT` or `LOGIC_GAP`, stores it in a failure memory (wrong answer and reason only), and retries with a recovery prompt specific to that failure type, plus similar past failures from *other* questions.

---

## Answer-key leakage: what was wrong and how it is fixed

The earlier notebook version of this project had a leak. The verifier compared answers to the ground truth, the failure reason passed to the recovery agent included the expected answer, and the failure memory stored the correct answer. Its "recovery" results were therefore partly the model copying an answer it had been given.

In the current code, the ground truth is used **only for scoring** (`evalhub/scoring.py`). The oracle setup E is the one exception, and it receives only a yes/no check, never the number itself. No prompt, failure reason or failure-memory entry contains the answer key.

This is enforced by tests: in mock mode, every prompt is checked for the answer key before it is sent, and one test re-introduces the original bug on purpose to confirm the check catches it. These tests cover the leak paths identified so far. They cannot prove that no other leak exists.

---

## Metrics reported

For each setup:

- **Accuracy** with a 95% **Wilson** confidence interval
- **Tokens per question** (input + output, including thinking tokens) and the **ratio to setup A**
- **Latency per question**: total time of the model calls for that question (see [Known limitations](#known-limitations))
- **Recovered**: first attempt wrong, final answer right
- **Broken**: first attempt right, final answer wrong
- **Gains and losses vs A** on the same questions, with an exact **McNemar** test p-value

For the realistic verifier in D: true/false positives and negatives, precision and recall, and counts of each failure type.

Per-question details (answer, correctness, attempts, failure types, tokens, number of calls) are written to `results.csv`.

---

## Quick start

Developed and tested on Python 3.13.

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
pip install -r requirements.txt
```

**Offline check** (no API key, no cost, uses a fake model):

```bash
pytest -q test_no_leak.py
python run_gsm8k.py --mock --n 30 --out results_mock
```

Mock results only show that the code runs end to end. Their accuracy numbers are meaningless.

**Real run** (needs a Gemini API key from Google AI Studio):

```bash
# Windows (PowerShell):  $env:GEMINI_API_KEY = "your-key"
# macOS / Linux:         export GEMINI_API_KEY=your-key
python run_gsm8k.py --n 100 --systems A,B,D --out results_100 --delay 5
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `gsm8k` | `gsm8k`, or `gsm-hard` (the same questions with larger, less common numbers; positive whole-number answers only) |
| `--n` | 100 | Number of test questions |
| `--seed` | 42 | Seed for picking the sample |
| `--model` | `gemini-3.5-flash-lite` | Gemini model |
| `--systems` | `A,B,C,D,E,F` | Setups to run |
| `--max-retries` | 2 | Retries for C, D and E |
| `--delay` | 1.0 | Seconds to wait after each uncached API call (use about 5 on the free tier) |
| `--out` | `results` | Output folder |
| `--mock` | off | Offline fake model |

Every API reply is cached in `<out>/cache.jsonl` (not committed). Re-running a command reuses finished calls, so an interrupted run resumes without paying twice.

---

## Project structure

```
run_gsm8k.py        command-line entry point
evalhub/
  datasets.py       loads a seeded GSM8K sample (and mock data)
  llm.py            Gemini client, disk cache, retries, token counting, mock model and leak check
  systems.py        prompts, retriever, failure memory, agents, setups A–F, evaluation loop
  scoring.py        answer normalisation and comparison (the only use of the answer key)
  report.py         Wilson CI, McNemar test, summary table, results.csv and summary.md
test_no_leak.py     offline tests
results_100/        committed results of the n = 100 run above
```

---

## Tests

`pytest -q test_no_leak.py`: **16 tests, all passing**, offline with the mock model. They also run automatically on GitHub for every push and pull request.

- All six setups run end to end with the leak check active (6 tests)
- The original leak, planted on purpose, is detected
- Wilson interval values
- Answer normalisation and comparison
- Result files are written as UTF-8 and the ratio column is labeled as tokens
- Latency times only the API call (not the `--delay` wait), survives cache replays, and is `n/a` when unknown (2 tests)
- GSM-Hard answers convert to plain numbers the scorer can compare, and unknown dataset names are rejected (2 tests)
- GSM-Hard keeps only positive whole-number answers, and tiny answers cannot match a wrong answer by accident (2 tests)

**Not covered by tests yet:** the real Gemini API path, the statistics in the summary table beyond the Wilson interval, and downloading GSM-Hard itself (tests use sample rows in the same format).

---

## Known limitations

- **Math word problems only, one provider.** GSM8K and GSM-Hard, with Google Gemini.
- **GSM-Hard has known quirks.** Its numbers were swapped in automatically, so many answers make no real-world sense (negative money, fractions of a photo). EvalHub keeps only the 896 of 1,319 questions whose answer is a positive whole number (146 answers are negative and 303 are decimals; some are both). The kept questions are harder arithmetic, not harder reasoning. When it is used, retrieved examples (setup B and later) still come from the GSM8K train split, because GSM-Hard has only one split.
- **Small sample.** n = 100 gives wide confidence intervals, and GSM8K is near the ceiling for this model.
- **Latency is approximate.** Only the API call itself is timed (not the `--delay` wait or retry pauses), and the time is saved in the cache so reruns report the original value. It still depends on network and server load at the time of the run. Replies cached before latency tracking was added have no timing, so their latency shows as `n/a`, as do mock runs. The committed `results_100` run predates this, so it has no latency data.
- **No dollar costs.** Token counts only.
- **Simple retrieval.** Retrieved examples use TF-IDF similarity, not embeddings.
- **Exact-match scoring only.** Fine for numeric answers. Open-ended answers would need a different scorer (for example an LLM judge).
- **Leak tests run in mock mode only.** They protect the identified paths, not every possible one.
- **Module name.** `evalhub/datasets.py` shares its name with the Hugging Face `datasets` library. It works when the package is imported normally, but the file should not be run directly.

---

## Roadmap

Planned, **not implemented**:

1. Run setups C, E and F for real, on a harder benchmark or a weaker model, with more questions
2. Store runs and results in a database (SQLite locally, PostgreSQL when deployed)
3. FastAPI service with background runs
4. Connectors for external systems: an HTTP endpoint, or any Python function
5. Streamlit dashboard: comparison table and a failure browser
6. Regression alerts when a new version scores worse
7. Docker and cloud deployment

---

## Legacy notebooks

`gsm8k.ipynb`, `arc.ipynb`, `boolq.ipynb`, `analysis.ipynb`, and the `analysis/` and `plots/` folders come from the earlier version of this project, built with Semantic Kernel. **Their results were produced with the answer-key leak described above** and on small samples (50 GSM8K, 200 ARC-Challenge and 50 BoolQ questions). They are kept for reference only and should not be read as valid measurements of the pipeline.

---

## Author

**Dharani Punniyamoorthi** · [LinkedIn](https://linkedin.com/in/dharanipunniyamoorthi)

Released under the MIT License (see [LICENSE](LICENSE)).
