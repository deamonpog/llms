import os

root_dir = r"D:/Program Files/NetLogo 6.4.0/models/Sample Models"
output_file = "D:/PROJECTS/LLM/all_models.txt"

with open(output_file, "w", encoding="utf-8") as outfile:
    for folder, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".nlogo"):
                path = os.path.join(folder, f)
                outfile.write(f"\n--- FILE: {path} ---\n")
                with open(path, "r", encoding="utf-8", errors="ignore") as infile:
                    outfile.write(infile.read())
print(f"Saved concatenated models to {output_file}")
