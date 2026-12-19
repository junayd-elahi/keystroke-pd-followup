from src.config import keys_dir

files = list(keys_dir.glob("*.txt"))
print(len(files), "Keystroke files found")