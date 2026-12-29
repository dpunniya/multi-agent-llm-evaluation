"""Dataset loading (GSM8K, GSM-Hard, mock) and ground-truth extraction."""
import random

from .scoring import normalize_answer


def extract_gt(answer_text: str) -> str:
    return normalize_answer(answer_text.split("####")[-1])


def mock_data(n):
    test = [{"question": f"Q{i}: a tank holds {20 + i} liters, {3 + i % 7} are added {2 + i % 5} times. Total?",
             "answer": f"reasoning #### {70000 + 97 * i}"} for i in range(n)]
    train_q = [f"T{j}: a basket has {j + 2} apples and {j % 5 + 1} more are added. How many?" for j in range(30)]
    train_a = [f"{j + 2} + {j % 5 + 1} = {j + 3 + j % 5}\n#### {j + 3 + j % 5}" for j in range(30)]
    return test, train_q, train_a


DATASETS = ("gsm8k", "gsm-hard")


def format_target(t) -> str:
    """Write a numeric answer as plain digits (no scientific notation), e.g. 2.0 -> "2"."""
    if isinstance(t, int):
        return str(t)
    x = float(t)
    if x.is_integer():
        return str(int(x))
    return f"{x:.10f}".rstrip("0").rstrip(".")


def positive_whole(t) -> bool:
    """GSM-Hard swapped numbers in automatically; many answers became negative or fractional
    (negative money, fractions of a photo). Only positive whole-number answers are kept."""
    x = float(t)
    return x > 0 and x.is_integer()


def gsm_hard_items(rows):
    """Convert GSM-Hard rows ({"input", "target"}) to the GSM8K shape the rest of EvalHub uses."""
    return [{"question": r["input"], "answer": f"#### {format_target(r['target'])}"} for r in rows]


def load_gsm8k(n, seed, mock=False, dataset="gsm8k"):
    """Return (test sample of size n, train questions, train answers).

    dataset="gsm-hard" swaps the test questions for GSM-Hard (GSM8K questions with larger,
    less common numbers), keeping only questions with positive whole-number answers. The worked examples for retrieval still come from the GSM8K
    train split, because GSM-Hard has only one split.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    if mock:
        test, tq, ta = mock_data(n)
    else:
        from datasets import load_dataset  # Hugging Face `datasets` (absolute import, not this module)
        if dataset == "gsm-hard":
            raw = load_dataset("reasoning-machines/gsm-hard", split="train")
            kept = [r for r in raw if positive_whole(r["target"])]
            print(f"GSM-Hard: kept {len(kept)} of {len(raw)} questions (positive whole-number answers only)")
            test = gsm_hard_items(kept)
        else:
            test = list(load_dataset("openai/gsm8k", "main", split="test"))
        train = load_dataset("openai/gsm8k", "main", split="train")
        tq, ta = list(train["question"]), list(train["answer"])
    random.Random(seed).shuffle(test)
    return test[:n], tq, ta
