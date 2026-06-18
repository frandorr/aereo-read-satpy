import os
import shutil

# Rename directories
dirs_to_rename = [
    ("components/aereo/extract_satpy", "components/aereo/read_satpy"),
    ("test/components/aereo/extract_satpy", "test/components/aereo/read_satpy"),
    ("projects/aereo-extract-satpy", "projects/aereo-read-satpy")
]
for old, new in dirs_to_rename:
    if os.path.exists(old):
        os.rename(old, new)
        print(f"Renamed {old} to {new}")

# Replace text
replacements = [
    ("extract_satpy", "read_satpy"),
    ("extract-satpy", "read-satpy"),
    ("ExtractSatpy", "ReadSatpy")
]

for root, dirs, files in os.walk("."):
    if ".git" in root or ".venv" in root or "__pycache__" in root:
        continue
    for file in files:
        if file in ("uv.lock", "rename_script.py"): continue
        path = os.path.join(root, file)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            new_content = content
            for old, new in replacements:
                new_content = new_content.replace(old, new)
            if new_content != content:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(new_content)
                print(f"Updated {path}")
        except Exception as e:
            pass

