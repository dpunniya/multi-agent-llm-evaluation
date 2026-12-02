"""GSM8K loading (real and mock) and ground-truth extraction."""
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


def load_gsm8k(n, seed, mock=False):
    """Return (test sample of size n, train questions, train answers)."""
    if mock:
        test, tq, ta = mock_data(n)
    else:
        from datasets import load_dataset  # Hugging Face `datasets` (absolute import, not this module)
        test = list(load_dataset("openai/gsm8k", "main", split="test"))
        train = load_dataset("openai/gsm8k", "main", split="train")
        tq, ta = list(train["question"]), list(train["answer"])
    random.Random(seed).shuffle(test)
    return test[:n], tq, ta
