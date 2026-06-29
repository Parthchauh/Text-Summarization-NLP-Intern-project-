"""
Rule-based baseline models for dialogue summarization:
1. First Sentence Baseline
2. Last Sentence Baseline
3. Longest Sentence Baseline
4. Lead-3 Sentences Baseline
"""

import time
import pandas as pd
from tqdm import tqdm

try:
    from src.preprocessing import tokenize_sentences, tokenize_words
except ImportError:
    from preprocessing import tokenize_sentences, tokenize_words

def first_sentence_baseline(dialogue: str) -> str:
    """
    Extracts the first sentence from the dialogue as summary.
    
    Args:
        dialogue (str): Input dialogue string.
        
    Returns:
        str: Summary (first sentence).
    """
    sentences = tokenize_sentences(dialogue)
    if not sentences:
        return ""
    return sentences[0].strip()

def last_sentence_baseline(dialogue: str) -> str:
    """
    Extracts the last sentence from the dialogue as summary.
    
    Args:
        dialogue (str): Input dialogue string.
        
    Returns:
        str: Summary (last sentence).
    """
    sentences = tokenize_sentences(dialogue)
    if not sentences:
        return ""
    return sentences[-1].strip()

def longest_sentence_baseline(dialogue: str) -> str:
    """
    Finds and extracts the longest sentence by word count.
    
    Args:
        dialogue (str): Input dialogue string.
        
    Returns:
        str: Summary (longest sentence).
    """
    sentences = tokenize_sentences(dialogue)
    if not sentences:
        return ""
    
    longest_sent = ""
    max_len = -1
    
    for sentence in sentences:
        words = tokenize_words(sentence)
        word_count = len(words)
        if word_count > max_len:
            max_len = word_count
            longest_sent = sentence
            
    return longest_sent.strip()

def lead_3_sentences_baseline(dialogue: str) -> str:
    """
    Extracts the first three sentences from the dialogue as summary.
    
    Args:
        dialogue (str): Input dialogue string.
        
    Returns:
        str: Summary (lead-3 sentences).
    """
    sentences = tokenize_sentences(dialogue)
    if not sentences:
        return ""
    return " ".join(sentences[:3]).strip()

def run_all_baselines(df: pd.DataFrame, text_column: str = "cleaned_dialogue") -> dict[str, list[str]]:
    """
    Runs all four baseline methods on a given DataFrame and returns predictions.
    
    Args:
        df (pd.DataFrame): Dataframe containing the dialogue column.
        text_column (str): Target text column name.
        
    Returns:
        dict[str, list[str]]: Dictionary with baseline names as keys and predictions as list of strings.
    """
    baselines = {
        "first_sentence": [],
        "last_sentence": [],
        "longest_sentence": [],
        "lead_3": []
    }
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Running baselines"):
        dialogue = str(row[text_column])
        
        baselines["first_sentence"].append(first_sentence_baseline(dialogue))
        baselines["last_sentence"].append(last_sentence_baseline(dialogue))
        baselines["longest_sentence"].append(longest_sentence_baseline(dialogue))
        baselines["lead_3"].append(lead_3_sentences_baseline(dialogue))
        
    return baselines

if __name__ == "__main__":
    dialogue = "Amanda: Hi John, did you complete the homework? John: No, I didn't. It was extremely hard. I spent hours but couldn't solve it. Amanda: I can help you with it tonight."
    print("Dialogue:", dialogue)
    print("First Sentence:", first_sentence_baseline(dialogue))
    print("Last Sentence:", last_sentence_baseline(dialogue))
    print("Longest Sentence:", longest_sentence_baseline(dialogue))
    print("Lead-3 Sentences:", lead_3_sentences_baseline(dialogue))
    print("✅ src/baseline_models.py completed successfully")
