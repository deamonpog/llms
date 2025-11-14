#!/usr/bin/env python3
from pathlib import Path

# ==== Hardcoded paths ====
INPUT_FOLDER = Path(r"D:/Program Files/NetLogo 6.4.0/models/Sample Models")  # change this
OUTPUT_FILE = Path(r"D:/PROJECTS/LLM/all_models.txt")  # change this

DELIM = "@#$#@#$#@"  # NetLogo's section separator

def extract_code(text: str) -> str:
    """Extract only the Code section from a NetLogo file."""
    if DELIM in text:
        return text.split(DELIM, 1)[0].rstrip()
    return text.rstrip()

def main():
    all_code_parts = []

    for file_path in INPUT_FOLDER.rglob("*"):
        if file_path.suffix.lower() in {".nlogo", ".nlogo3d"}:
            try:
                raw = file_path.read_text(encoding="utf-8", errors="replace")
                code = extract_code(raw)
                # Optional: mark where each file's code starts
                all_code_parts.append(f"### BEGIN {file_path.name} ###\n{code}\n### END {file_path.name} ###\n")
                print(f"[OK] Extracted {file_path}")
            except Exception as e:
                print(f"[WARN] Failed to read {file_path}: {e}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text("\n".join(all_code_parts), encoding="utf-8")
    print(f"\n[DONE] Wrote concatenated code to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
