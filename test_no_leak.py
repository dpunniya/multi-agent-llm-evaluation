"""Offline tests: the answer key must never reach a prompt, failure reason, or failure memory.

Run:  pytest -q test_no_leak.py      (no API key needed; uses the mock model)
"""
import pytest

from evalhub.datasets import (extract_gt, format_target, gsm_hard_items, load_gsm8k, mock_data,
                              positive_whole)
from evalhub.llm import LLM, Trace
from evalhub.report import wilson, write_report
from evalhub.scoring import normalize_answer, same
from evalhub.systems import SYSTEMS, Ctx, FailureMemory, Retriever, _pipeline


def _setup(tmp_path, n=40):
    test, tq, ta = mock_data(n)
    llm = LLM("mock", str(tmp_path / "cache.jsonl"), delay=0, mock=True)
    ret = Retriever(tq, ta)
    return test, llm, ret


def _run_system(fn, test, llm, ret, check_leaky=False):
    mem = FailureMemory(ret)
    rows = []
    for sample in test:
        q, gt = sample["question"], extract_gt(sample["answer"])
        llm.begin_question(gt)
        ctx = Ctx(llm, ret, mem, Trace(), 2)
        res = fn(ctx, q, check=lambda a, gt=gt: same(a, gt))
        rows.append((res, gt))
    return rows, mem


@pytest.mark.parametrize("name", list("ABCDEF"))
def test_every_system_runs_without_leaking(tmp_path, name):
    test, llm, ret = _setup(tmp_path)
    rows, mem = _run_system(SYSTEMS[name][1], test, llm, ret)
    assert len(rows) == len(test)
    # Prompts are the only channel memory can leak through, and LLM.ask() already raises if the
    # key reaches one. Structurally, memory has no field that could hold the correct answer.
    for item in mem.items:
        assert set(item) == {"q", "wrong", "type", "reason"}


def test_detector_catches_a_planted_leak(tmp_path):
    """If someone reintroduces `expected {ground_truth}` into the oracle's reason, we must notice."""
    test, llm, ret = _setup(tmp_path)

    def leaky_sys_E(ctx, q, check=None):
        gt = extract_gt(next(s["answer"] for s in test if s["question"] == q))
        def oracle(qq, a):
            ok = check(a)
            return (not ok), f"got {a}, expected {gt}"      # <- the original notebook bug
        return _pipeline(ctx, q, oracle)

    with pytest.raises(AssertionError, match="LEAKED"):
        _run_system(leaky_sys_E, test, llm, ret)


def test_wilson_interval_sane():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson(0, 0) == (0.0, 0.0)


def test_normalize_and_compare():
    assert normalize_answer("The answer is $1,250.") == "1250"
    assert same("18", "18.0") and not same("18", "19") and not same("", "5")
    assert extract_gt("blah #### 1,000") == "1000"


def test_report_is_utf8_and_labels_tokens(tmp_path):
    """Result files must be UTF-8 on every OS, and the ratio column must say tokens, not cost."""
    row = {"system": "A", "idx": 0, "ground_truth": "5", "final": "5", "correct": True,
           "first_correct": True, "attempts": 1, "flagged_first": False, "ftypes": "",
           "tin": 10, "tout": 5, "calls": 1, "secs": 0.0,
           "question": "Jordan\u2019s baby needs 5 changes"}       # curly apostrophe, not in ASCII
    summary = write_report(str(tmp_path), [row], ["A"], "header")
    assert "Tokens x A" in summary and "Cost" not in summary
    text = (tmp_path / "results.csv").read_bytes().decode("utf-8")  # raises if not UTF-8
    assert "Jordan\u2019s" in text


def test_latency_times_the_call_only_and_survives_the_cache(tmp_path):
    """Latency = the API call itself: not the --delay wait, and not ~0 when replayed from cache."""
    llm = LLM("fake", str(tmp_path / "cache.jsonl"), delay=0.3, mock=True)
    llm.mock = False                                   # take the real-API code path (sleeps --delay)
    llm._call = lambda prompt, temperature, salt: ("42", 10, 5, 0.25)   # pretend the call took 0.25s

    first = Trace()
    llm.ask("What is 6 x 7?", first)
    assert first.secs == 0.25 and first.secs_known     # the 0.3s --delay sleep is not counted

    replay = Trace()
    llm.ask("What is 6 x 7?", replay)                  # now served from the cache
    assert replay.secs == 0.25                         # original latency, not ~0


def test_old_cache_entries_have_unknown_latency(tmp_path):
    cache = tmp_path / "cache.jsonl"
    llm = LLM("fake", str(cache), delay=0, mock=True)
    llm._call = lambda prompt, temperature, salt: ("42", 10, 5, None)
    old = Trace()
    llm.ask("What is 6 x 7?", old)                     # stored without a latency, like old runs
    assert not old.secs_known


def test_gsm_hard_rows_become_gsm8k_shape():
    """GSM-Hard answers are numbers; they must survive as plain digits the scorer can compare."""
    rows = [{"input": "A farm has 5,412,786 cows ...", "code": "...", "target": 5412790},
            {"input": "Split 7 apples among 2 ...", "code": "...", "target": 3.5},
            {"input": "Ages ...", "code": "...", "target": -12.0},
            {"input": "Big ...", "code": "...", "target": 12345678901234.0}]
    items = gsm_hard_items(rows)
    assert items[0] == {"question": "A farm has 5,412,786 cows ...", "answer": "#### 5412790"}
    assert [extract_gt(it["answer"]) for it in items] == ["5412790", "3.5", "-12", "12345678901234"]
    assert format_target(1 / 3) == "0.3333333333"           # never scientific notation
    assert same(extract_gt(items[1]["answer"]), "3.50")


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError):
        load_gsm8k(5, 42, mock=True, dataset="gsm-easy")


def test_tiny_answers_cannot_match_by_accident():
    """The old fixed tolerance (0.000001) let a wrong answer of 0 match a true answer of 0.0000059749."""
    assert not same("0", "0.0000059749")
    assert same("0.0000059749", "0.0000059749")
    assert not same("132079517", "132079518")      # big numbers must still match exactly
    assert same("1250", "1,250".replace(",", ""))


def test_gsm_hard_keeps_only_positive_whole_answers():
    assert positive_whole(15) and positive_whole(5.0) and positive_whole("896")
    for bad in (0.0000059749, 132079517.5, -342927260, 0):
        assert not positive_whole(bad)
