"""LLM wrapper: Gemini client, disk cache, token accounting, and the offline mock model.

In mock mode, LLM.ask() also acts as the leak detector: it raises if the answer key
reaches a prompt before any model reply has produced that number.
"""
import hashlib
import json
import os
import time
from dataclasses import dataclass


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
            with open(cache_path, encoding="utf-8") as f:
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
            with open(self.cache_path, "a", encoding="utf-8") as f:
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


# --------------------------------------------------------------------------- mock (offline self-test)
def mock_llm(prompt, temperature, salt, gt):
    """Deterministic fake model (leak detection is done in LLM.ask)."""
    from .systems import FAILURE_TYPES  # imported here: systems.py imports this module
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
