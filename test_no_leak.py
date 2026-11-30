"""Offline tests: the answer key must never reach a prompt, failure reason, or failure memory.

Run:  pytest -q test_no_leak.py      (no API key needed; uses the mock model)
"""
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run_gsm8k", os.path.join(HERE, "run_gsm8k.py"))
rg = importlib.util.module_from_spec(spec)
sys.modules["run_gsm8k"] = rg
spec.loader.exec_module(rg)


def _setup(tmp_path, n=40):
    test, tq, ta = rg.mock_data(n)
    llm = rg.LLM("mock", str(tmp_path / "cache.jsonl"), delay=0, mock=True)
    ret = rg.Retriever(tq, ta)
    return test, llm, ret


def _run_system(fn, test, llm, ret, check_leaky=False):
    mem = rg.FailureMemory(ret)
    rows = []
    for sample in test:
        q, gt = sample["question"], rg.extract_gt(sample["answer"])
        llm.begin_question(gt)
        ctx = rg.Ctx(llm, ret, mem, rg.Trace(), 2)
        res = fn(ctx, q, check=lambda a, gt=gt: rg.same(a, gt))
        rows.append((res, gt))
    return rows, mem


@pytest.mark.parametrize("name", list("ABCDEF"))
def test_every_system_runs_without_leaking(tmp_path, name):
    test, llm, ret = _setup(tmp_path)
    rows, mem = _run_system(rg.SYSTEMS[name][1], test, llm, ret)
    assert len(rows) == len(test)
    # Prompts are the only channel memory can leak through, and LLM.ask() already raises if the
    # key reaches one. Structurally, memory has no field that could hold the correct answer.
    for item in mem.items:
        assert set(item) == {"q", "wrong", "type", "reason"}


def test_detector_catches_a_planted_leak(tmp_path):
    """If someone reintroduces `expected {ground_truth}` into the oracle's reason, we must notice."""
    test, llm, ret = _setup(tmp_path)

    def leaky_sys_E(ctx, q, check=None):
        gt = rg.extract_gt(next(s["answer"] for s in test if s["question"] == q))
        def oracle(qq, a):
            ok = check(a)
            return (not ok), f"got {a}, expected {gt}"      # <- the original notebook bug
        return rg._pipeline(ctx, q, oracle)

    with pytest.raises(AssertionError, match="LEAKED"):
        _run_system(leaky_sys_E, test, llm, ret)


def test_wilson_interval_sane():
    lo, hi = rg.wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert rg.wilson(0, 0) == (0.0, 0.0)


def test_normalize_and_compare():
    assert rg.normalize_answer("The answer is $1,250.") == "1250"
    assert rg.same("18", "18.0") and not rg.same("18", "19") and not rg.same("", "5")
    assert rg.extract_gt("blah #### 1,000") == "1000"
