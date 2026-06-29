import os
import random
import time
import shutil
import zipfile
from contextlib import contextmanager
from pathlib import Path

try:
    import numpy as np
except ImportError:
    pass

try:
    import torch
except ImportError:
    pass

try:
    from src.config import PROJECT_ROOT, SUBMISSION_ROOT, LOGS_DIR
except ImportError:
    from config import PROJECT_ROOT, SUBMISSION_ROOT, LOGS_DIR

def set_random_seed(seed: int = 42):
    """
    Sets random seed for random, numpy, and PyTorch for code reproducibility.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    try:
        import numpy as np
        np.random.seed(seed)
    except NameError:
        pass
        
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except NameError:
        pass

@contextmanager
def timer_context(name: str):
    """
    Context manager to profile block execution times.
    """
    start_time = time.perf_counter()
    print(f"⌛ Starting: {name}...")
    yield
    elapsed = (time.perf_counter() - start_time) * 1000.0
    print(f"✨ Completed: {name} | Time: {elapsed:.2f} ms")

def print_section_header(title: str):
    """
    Prints a beautiful, eye-catching text divider header for terminal logs.
    """
    divider = "=" * 60
    print(f"\n{divider}")
    print(f" {title.upper()}")
    print(f"{divider}")

def format_rouge(scores: dict[str, float]) -> str:
    """
    Pretty formats a dictionary of ROUGE score floats.
    """
    return f"ROUGE-1: {scores.get('rouge1', 0.0):.4f} | ROUGE-2: {scores.get('rouge2', 0.0):.4f} | ROUGE-L: {scores.get('rougeL', 0.0):.4f}"

def write_run_log(message: str, log_dir: Path = LOGS_DIR):
    """
    Appends a timestamped log line to results/experiment_logs/run.log.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = log_dir / "run.log"
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")

def copy_files_for_submission(root_dir: Path = PROJECT_ROOT, target_dir: Path = SUBMISSION_ROOT):
    """
    Copies key project files (src/, notebooks/, results/, requirements.txt, run_week1.py)
    into the Week1_Submission deliverable folder.
    """
    # Create target directories
    os.makedirs(target_dir, exist_ok=True)
    
    components = ["src", "notebooks", "results"]
    for comp in components:
        source_path = root_dir / comp
        dest_path = target_dir / comp
        
        # Clear existing to avoid duplicate copies
        if dest_path.exists():
            shutil.rmtree(dest_path)
            
        if source_path.exists():
            # Copy tree, avoiding temporary or IDE files
            shutil.copytree(
                source_path, 
                dest_path, 
                ignore=shutil.ignore_patterns(
                    "__pycache__", 
                    "*.pyc", 
                    ".ipynb_checkpoints", 
                    "*.zip", 
                    "raw",
                    "interim",
                    "predictions"
                )
            )
            
    # Copy file assets
    for fn in ["requirements.txt", "run_week1.py"]:
        src_file = root_dir / fn
        if src_file.exists():
            shutil.copy2(src_file, target_dir / fn)

def create_submission_zip(source_dir: Path = SUBMISSION_ROOT, zip_name: str = "Week1_Submission.zip") -> Path:
    """
    Packages the Week1_Submission directory into a standard zip archive at the project root.
    """
    zip_path = source_dir.parent / zip_name
    if zip_path.exists():
        os.remove(zip_path)
        
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                file_path = Path(root) / file
                # Get path relative to the submission parent directory
                arcname = file_path.relative_to(source_dir.parent)
                zipf.write(file_path, arcname)
                
    return zip_path

if __name__ == "__main__":
    print("✅ src/utils.py completed successfully")
