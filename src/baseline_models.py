"""
src/baseline_models.py
======================
Extractive baseline summarizers for dialogue text.
These serve as lower-bound benchmarks for the transformer model.
"""

from src.utils import get_logger

logger = get_logger(__name__)


def first_sentence_baseline(dialogue: str) -> str:
    """Extract the first line/turn of the dialogue as summary."""
    lines = [l.strip() for l in dialogue.split("\n") if l.strip()]
    if not lines:
        return ""
    # Remove speaker tag if present
    line = lines[0]
    if ":" in line:
        line = line.split(":", 1)[1].strip()
    return line


def last_sentence_baseline(dialogue: str) -> str:
    """Extract the last line/turn of the dialogue as summary."""
    lines = [l.strip() for l in dialogue.split("\n") if l.strip()]
    if not lines:
        return ""
    line = lines[-1]
    if ":" in line:
        line = line.split(":", 1)[1].strip()
    return line


def longest_sentence_baseline(dialogue: str) -> str:
    """Extract the longest line/turn by word count."""
    lines = [l.strip() for l in dialogue.split("\n") if l.strip()]
    if not lines:
        return ""
    # Find longest by word count
    longest = max(lines, key=lambda l: len(l.split()))
    if ":" in longest:
        longest = longest.split(":", 1)[1].strip()
    return longest


def lead_3_baseline(dialogue: str) -> str:
    """Concatenate the first 3 lines/turns as summary."""
    lines = [l.strip() for l in dialogue.split("\n") if l.strip()]
    if not lines:
        return ""
    selected = lines[:3]
    # Remove speaker tags and join
    cleaned = []
    for line in selected:
        if ":" in line:
            line = line.split(":", 1)[1].strip()
        cleaned.append(line)
    return " ".join(cleaned)


# Registry of all baselines
BASELINES = {
    "First Sentence":   first_sentence_baseline,
    "Last Sentence":    last_sentence_baseline,
    "Longest Sentence": longest_sentence_baseline,
    "Lead-3 Sentences": lead_3_baseline,
}


def run_all_baselines(dialogues: list) -> dict:
    """
    Run all baseline methods on a list of dialogues.

    Args:
        dialogues: List of dialogue strings.

    Returns:
        dict mapping baseline name → list of predicted summaries.
    """
    results = {}
    for name, func in BASELINES.items():
        results[name] = [func(d) for d in dialogues]
        logger.info(f"  ✅ {name}: generated {len(dialogues)} summaries")
    return results


if __name__ == "__main__":
    sample = (
        "Amanda: Hi John, did you complete the homework?\n"
        "John: No, I didn't. It was extremely hard.\n"
        "Amanda: I can help you with it tonight."
    )
    for name, func in BASELINES.items():
        print(f"{name}: {func(sample)}")
