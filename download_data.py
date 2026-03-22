"""Download LawBench zero-shot data files from GitHub."""

import os
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/open-compass/LawBench/main/data/zero_shot"

TASK_IDS = [
    "1-1", "1-2",
    "2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8", "2-9", "2-10",
    "3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8",
]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "zero_shot")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for task_id in TASK_IDS:
        url = f"{BASE_URL}/{task_id}.json"
        output_path = os.path.join(OUTPUT_DIR, f"{task_id}.json")
        if os.path.exists(output_path):
            print(f"  {task_id}.json already exists, skipping")
            continue
        print(f"  Downloading {task_id}.json ...")
        urllib.request.urlretrieve(url, output_path)
    print(f"Done. {len(TASK_IDS)} files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
