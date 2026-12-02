"""Answer normalisation and comparison. The ground truth is used ONLY here, for scoring."""
import re


def normalize_answer(text: str) -> str:
    text = re.sub(r"[$,€£%]", "", text or "")
    nums = re.findall(r"-?\d+\.?\d*", text)
    return nums[-1].rstrip(".") if nums else ""


def same(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False
