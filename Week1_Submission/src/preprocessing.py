import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
import pandas as pd

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize
except ImportError:
    raise ImportError("nltk is required. Please install it using: pip install nltk")

# Ensure required NLTK resources are available locally
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

# Import project config paths
try:
    from src.config import PROCESSED_DIR
except ImportError:
    from config import PROCESSED_DIR

def clean_text(text: str) -> str:
    """
    Cleans raw text by normalizing unicode characters, converting to lowercase,
    removing URLs, and removing unnecessary whitespaces.
    
    Args:
        text (str): The raw input text.
        
    Returns:
        str: Cleaned, normalized, and lowered text.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Normalize unicode (NFKD decomposes characters)
    text = unicodedata.normalize("NFKD", text)
    
    # 2. Convert to lowercase
    text = text.lower()
    
    # 3. Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    
    # 4. Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)
    
    # 5. Clean whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def tokenize_words(text: str) -> list[str]:
    """Tokenize text into words using NLTK."""
    if not isinstance(text, str) or not text.strip():
        return []
    return word_tokenize(text)

def tokenize_sentences(text: str) -> list[str]:
    """Tokenize text into sentences using NLTK."""
    if not isinstance(text, str) or not text.strip():
        return []
    return sent_tokenize(text)

def get_word_frequency(texts: list[str], top_n: int = 50) -> list[tuple[str, int]]:
    """
    Computes frequency of words across a list of texts, excluding NLTK English stopwords.
    
    Args:
        texts (list[str]): List of clean text documents.
        top_n (int): Number of top frequent words to return.
        
    Returns:
        list[tuple[str, int]]: List of tuples containing (word, count).
    """
    stop_words = set(stopwords.words("english"))
    counter = Counter()
    
    for text in texts:
        words = tokenize_words(text)
        # Filter alphanumeric words and exclude stopwords
        filtered_words = [w for w in words if w.isalnum() and w not in stop_words]
        counter.update(filtered_words)
        
    return counter.most_common(top_n)

def preprocess_dialogue(dialogue: str) -> dict:
    """
    Preprocesses a single dialogue by removing speaker IDs, cleaning the dialogue lines,
    and tokenizing into words and sentences.
    
    Args:
        dialogue (str): The raw dialogue string.
        
    Returns:
        dict: Processed dialogue metadata containing:
              - 'cleaned_dialogue': cleaned string without speaker tags
              - 'dialogue_turns': list of clean turns
              - 'word_count': total word count of cleaned text
              - 'sentence_count': total sentence count of cleaned text
    """
    if not isinstance(dialogue, str) or not dialogue.strip():
        return {
            "cleaned_dialogue": "",
            "dialogue_turns": [],
            "word_count": 0,
            "sentence_count": 0
        }
        
    # Split by line and process individual turns
    lines = [line.strip() for line in dialogue.split("\n") if line.strip()]
    cleaned_turns = []
    
    for line in lines:
        # Match speaker tag (e.g. "Amanda: ...")
        parts = line.split(":", 1)
        if len(parts) == 2:
            turn_text = parts[1].strip()
        else:
            turn_text = line.strip()
            
        cleaned_turn = clean_text(turn_text)
        if cleaned_turn:
            cleaned_turns.append(cleaned_turn)
            
    full_cleaned = " ".join(cleaned_turns)
    words = tokenize_words(full_cleaned)
    sents = tokenize_sentences(full_cleaned)
    
    return {
        "cleaned_dialogue": full_cleaned,
        "dialogue_turns": cleaned_turns,
        "word_count": len(words),
        "sentence_count": len(sents)
    }

def check_missing_values(df: pd.DataFrame) -> dict:
    """Checks for missing or empty fields in dataset columns."""
    missing_stats = {}
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        empty_count = int((df[col].astype(str).str.strip() == "").sum())
        missing_stats[col] = {
            "null_values": null_count,
            "empty_strings": empty_count,
            "total_missing": null_count + empty_count
        }
    return missing_stats

def analyze_noise(df: pd.DataFrame) -> dict:
    """
    Analyzes potential dialogue noise such as very short turns,
    unusual characters, empty values, or excessive punctuation.
    """
    total_samples = len(df)
    short_dialogues = 0
    excessive_punctuation = 0
    empty_dialogues = 0
    
    for diag in df["dialogue"].astype(str):
        clean_diag = diag.strip()
        if not clean_diag:
            empty_dialogues += 1
            continue
            
        # Count words
        word_cnt = len(clean_diag.split())
        if word_cnt < 5:
            short_dialogues += 1
            
        # Punctuation ratio
        punc_chars = len(re.findall(r"[!?.#@*$%^&()]", clean_diag))
        if len(clean_diag) > 0 and (punc_chars / len(clean_diag)) > 0.15:
            excessive_punctuation += 1
            
    return {
        "total_samples": total_samples,
        "empty_dialogues": empty_dialogues,
        "short_dialogues_under_5_words": short_dialogues,
        "excessive_punctuation_samples": excessive_punctuation
    }

def preprocess_dataset(dataset: dict) -> dict:
    """
    Applies clean text, normalizes data, and builds a cleaned structure for each split.
    
    Args:
        dataset (dict): Dictionary of splits containing list[dict].
        
    Returns:
        dict: Preprocessed splits containing dataframes with additional stats columns.
    """
    preprocessed_splits = {}
    for split_name, data in dataset.items():
        df = pd.DataFrame(data)
        
        # Add basic cleaned dialogue & stats
        cleaned_dialogues = []
        cleaned_summaries = []
        dialogue_word_counts = []
        dialogue_sent_counts = []
        summary_word_counts = []
        
        for idx, row in df.iterrows():
            diag_stats = preprocess_dialogue(row["dialogue"])
            sum_clean = clean_text(row["summary"])
            sum_words = len(tokenize_words(sum_clean))
            
            cleaned_dialogues.append(diag_stats["cleaned_dialogue"])
            cleaned_summaries.append(sum_clean)
            dialogue_word_counts.append(diag_stats["word_count"])
            dialogue_sent_counts.append(diag_stats["sentence_count"])
            summary_word_counts.append(sum_words)
            
        df["cleaned_dialogue"] = cleaned_dialogues
        df["cleaned_summary"] = cleaned_summaries
        df["dialogue_word_count"] = dialogue_word_counts
        df["dialogue_sentence_count"] = dialogue_sent_counts
        df["summary_word_count"] = summary_word_counts
        
        preprocessed_splits[split_name] = df
        
    return preprocessed_splits

def save_preprocessed_data(preprocessed_splits: dict, save_dir: Path = PROCESSED_DIR):
    """Saves the preprocessed dataframes as CSV files to the processed directory."""
    os.makedirs(save_dir, exist_ok=True)
    for split_name, df in preprocessed_splits.items():
        save_path = save_dir / f"{split_name}_processed.csv"
        df.to_csv(save_path, index=False, encoding="utf-8")

if __name__ == "__main__":
    test_text = "Check out our website at https://samsum.org! It is fantastic, Amanda: Hi! John: Great."
    print("Test Cleaning URL & text:", clean_text(test_text))
    print("Test Preprocess Single Dialogue:", preprocess_dialogue(test_text))
    print("✅ src/preprocessing.py completed successfully")
