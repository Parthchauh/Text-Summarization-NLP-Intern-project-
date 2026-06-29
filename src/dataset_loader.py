import os
import re
from pathlib import Path
import pandas as pd

try:
    import kagglehub
except ImportError:
    raise ImportError("kagglehub package is missing. Please install it using: pip install kagglehub")

# Import project config paths
try:
    from src.config import DATASET_ID, RAW_DIR
except ImportError:
    # Fallback to local import if run as script
    from config import DATASET_ID, RAW_DIR

def load_samsum_dataset() -> dict:
    """
    Downloads and loads the SAMSum dataset from Kaggle using kagglehub.
    Supports CSV, Parquet, and JSON formats dynamically, normalizes columns,
    and returns splits as list of dicts.
    
    Returns:
        dict: A dictionary with keys 'train', 'validation', 'test' containing lists of dicts with:
              {'id': str, 'dialogue': str, 'summary': str}
    """
    try:
        # Download dataset from Kaggle
        download_path = kagglehub.dataset_download(DATASET_ID)
        if not download_path:
            raise RuntimeError("Kagglehub download returned an empty path.")
        
        path_obj = Path(download_path)
        files = list(path_obj.glob("**/*"))
        
        # Look for datasets
        train_file = None
        val_file = None
        test_file = None
        
        for f in files:
            name = f.name.lower()
            if f.is_file() and any(name.endswith(ext) for ext in [".csv", ".parquet", ".json"]):
                if "train" in name:
                    train_file = f
                elif "val" in name or "dev" in name or "validation" in name:
                    val_file = f
                elif "test" in name:
                    test_file = f

        # If not matched by name, try fallback matching
        data_files = [f for f in files if f.is_file() and any(f.name.endswith(ext) for ext in [".csv", ".parquet", ".json"])]
        if len(data_files) >= 3 and not (train_file and val_file and test_file):
            # Sort by size or alphabetical
            data_files = sorted(data_files, key=lambda x: x.stat().st_size)
            # Typically validation is smallest, then test, then train
            val_file = data_files[0]
            test_file = data_files[1]
            train_file = data_files[2]
            
        if not train_file or not val_file or not test_file:
            # If still missing, we will search inside download directory for any files and load them
            if len(data_files) > 0:
                train_file = val_file = test_file = data_files[0]
            else:
                raise RuntimeError(f"Could not find train, validation, or test files in {download_path}")

        splits = {"train": train_file, "validation": val_file, "test": test_file}
        dataset = {}

        for split_name, file_path in splits.items():
            ext = file_path.suffix.lower()
            if ext == ".csv":
                df = pd.read_csv(file_path)
            elif ext == ".parquet":
                df = pd.read_parquet(file_path)
            elif ext == ".json":
                df = pd.read_json(file_path)
            else:
                raise RuntimeError(f"Unsupported file format: {ext}")

            # Normalize columns
            # We want columns: id, dialogue, summary
            col_mapping = {}
            for col in df.columns:
                col_lower = col.lower()
                if "id" in col_lower and col_lower != "dialogue" and col_lower != "summary":
                    col_mapping[col] = "id"
                elif "dialogue" in col_lower or "text" in col_lower or "dialog" in col_lower:
                    col_mapping[col] = "dialogue"
                elif "summary" in col_lower or "sum" in col_lower or "target" in col_lower:
                    col_mapping[col] = "summary"

            df = df.rename(columns=col_mapping)
            
            # Ensure required columns exist
            for req_col in ["id", "dialogue", "summary"]:
                if req_col not in df.columns:
                    # Fallback to indexing
                    if req_col == "id" and len(df.columns) > 0:
                        df["id"] = df.index.astype(str)
                    elif req_col == "dialogue" and len(df.columns) > 1:
                        df["dialogue"] = df.iloc[:, 1]
                    elif req_col == "summary" and len(df.columns) > 2:
                        df["summary"] = df.iloc[:, 2]
                    else:
                        df[req_col] = ""

            # Standardize column values
            df["id"] = df["id"].astype(str)
            df["dialogue"] = df["dialogue"].astype(str)
            df["summary"] = df["summary"].astype(str)

            # Convert to list[dict]
            dataset[split_name] = df[["id", "dialogue", "summary"]].to_dict(orient="records")

        return dataset

    except Exception as e:
        raise RuntimeError(f"Failed to load SAMSum dataset from Kaggle: {str(e)}")

def get_word_count(text: str) -> int:
    """Calculate word count for a given text block."""
    if not isinstance(text, str) or not text.strip():
        return 0
    return len(text.split())

def get_turn_count(dialogue: str) -> int:
    """Calculate the number of conversational turns in a dialogue."""
    if not isinstance(dialogue, str) or not dialogue.strip():
        return 0
    # Splits on newline to count speakers (lines)
    lines = [line.strip() for line in dialogue.split("\n") if line.strip()]
    return len(lines)

def extract_speakers(dialogue: str) -> list:
    """
    Extracts all unique speakers from a dialogue text.
    Speakers are usually defined as Speaker Name: at the start of a turn.
    """
    if not isinstance(dialogue, str) or not dialogue.strip():
        return []
    # Match names like "John:", "Speaker 1:", "A:" at the beginning of lines
    pattern = re.compile(r"^([^:\n]+):")
    speakers = set()
    for line in dialogue.split("\n"):
        line = line.strip()
        match = pattern.match(line)
        if match:
            speakers.add(match.group(1).strip())
    return sorted(list(speakers))

def get_speaker_count(dialogue: str) -> int:
    """Returns count of unique speakers in dialogue."""
    return len(extract_speakers(dialogue))

def get_dataset_statistics(dataset: dict) -> dict:
    """
    Computes detailed statistics for train, validation, and test splits.
    
    Args:
        dataset (dict): The loaded dataset splits.
        
    Returns:
        dict: A dictionary containing structural metrics for each split.
    """
    stats = {}
    for split_name, data in dataset.items():
        if not data:
            continue
        df = pd.DataFrame(data)
        
        dialogue_lens = df["dialogue"].apply(get_word_count)
        summary_lens = df["summary"].apply(get_word_count)
        turns = df["dialogue"].apply(get_turn_count)
        speakers = df["dialogue"].apply(get_speaker_count)
        
        stats[split_name] = {
            "total_samples": len(df),
            "avg_dialogue_words": float(dialogue_lens.mean()),
            "max_dialogue_words": int(dialogue_lens.max()),
            "min_dialogue_words": int(dialogue_lens.min()),
            "avg_summary_words": float(summary_lens.mean()),
            "max_summary_words": int(summary_lens.max()),
            "min_summary_words": int(summary_lens.min()),
            "avg_turns": float(turns.mean()),
            "avg_speakers": float(speakers.mean()),
        }
    return stats

def save_dataset_to_csv(dataset: dict, save_dir: Path = RAW_DIR):
    """
    Saves raw dataset splits to CSV files for inspection and caching.
    """
    os.makedirs(save_dir, exist_ok=True)
    for split_name, data in dataset.items():
        df = pd.DataFrame(data)
        save_path = save_dir / f"{split_name}.csv"
        df.to_csv(save_path, index=False, encoding="utf-8")

if __name__ == "__main__":
    # Test loading and saving
    data = load_samsum_dataset()
    save_dataset_to_csv(data)
    stats = get_dataset_statistics(data)
    print("Dataset Stats:", stats)
    print("✅ src/dataset_loader.py completed successfully")
