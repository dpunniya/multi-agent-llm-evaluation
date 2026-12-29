"""Answer normalisation and comparison. The ground truth is used ONLY here, for scoring."""
import re


def normalize_answer(text: str) -> str:
    text = re.sub(r"[$,€£%]", "", text or "")
    nums = re.findall(r"-?\d+\.?\d*", text)
    return nums[-1].rstrip(".") if nums else ""


def same(a: str, b: str) -> bool:
    """True if two numeric answers match. The tolerance scales with the numbers' size, so a tiny
    true answer (e.g. 0.0000059749) can't be matched by a wrong answer like 0."""
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))
