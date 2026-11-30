
from huggingface_hub import HfApi
from pathlib import Path

REPO_ID = "aditya0810/credit_card"
DATA_DIR = Path("Data")

api = HfApi()

# Automatically find every CSV in Data/
csv_files = list(DATA_DIR.glob("*.csv"))

if not csv_files:
    print("No CSV files found!")
    exit()

for file_path in csv_files:
    print(f"Uploading: {file_path.name}")

    api.upload_file(
        path_or_fileobj=str(file_path),
        path_in_repo=file_path.name,
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message=f"Upload/update {file_path.name}"
    )

print(f"\nSuccessfully processed {len(csv_files)} CSV files!")
