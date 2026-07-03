"""
src/dialogue_formatter.py
=========================
Simple functions to clean, format, and validate chat dialogues for model input.
"""

def format_for_t5(dialogue: str) -> str:
    """Format the dialogue by adding the 'summarize: ' prefix required by T5."""
    cleaned = _normalize_whitespace(dialogue)
    return f"summarize: {cleaned}"


def format_for_bart(dialogue: str) -> str:
    """Clean dialogue without any prefix (BART doesn't need a prefix)."""
    return _normalize_whitespace(dialogue)


def truncate_dialogue(dialogue: str, tokenizer, max_length: int = 512) -> str:
    """Truncate the dialogue to fit within the model's maximum input token length."""
    # Convert text to tokens (limiting to max_length) and convert back to text
    tokens = tokenizer.encode(dialogue, max_length=max_length, truncation=True)
    return tokenizer.decode(tokens, skip_special_tokens=True)


def validate_format(dialogue: str) -> dict:
    """Check if the dialogue follows the 'Name: Message' format."""
    lines = [line.strip() for line in dialogue.split("\n") if line.strip()]
    
    # Check how many lines contain a colon (indicating 'Name: Message')
    valid_lines = [line for line in lines if ":" in line]
    is_valid = len(valid_lines) == len(lines) and len(lines) > 0

    warnings = []
    if not is_valid:
        warnings.append("Some lines do not follow the 'Speaker Name: Message' format.")

    return {
        "is_valid": is_valid,
        "num_turns": len(lines),
        "warnings": warnings,
    }


def extract_speakers(dialogue: str) -> list:
    """Extract a sorted list of unique speaker names from the dialogue."""
    speakers = set()
    for line in dialogue.split("\n"):
        if ":" in line:
            name = line.split(":", 1)[0].strip()
            speakers.add(name)
    return sorted(list(speakers))


def get_turn_count(dialogue: str) -> int:
    """Count the total number of dialogue turns (non-empty lines)."""
    return len([line for line in dialogue.split("\n") if line.strip()])


def _normalize_whitespace(text: str) -> str:
    """Clean up whitespace: strip lines, collapse extra spaces, remove empty lines."""
    if not text:
        return ""
    
    cleaned_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            # Collapse multiple spaces to a single space
            collapsed = " ".join(stripped.split())
            cleaned_lines.append(collapsed)
            
    return "\n".join(cleaned_lines)
