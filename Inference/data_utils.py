import os

from datasets import load_dataset


def load_travel_planner_split(split: str):
    """优先加载仓库内本地 TravelPlanner CSV；本地不存在时回退到 HuggingFace。"""
    local_csv = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data",
        "TravelPlanner",
        f"{split}.csv",
    )
    if os.path.exists(local_csv):
        print(f"Loading local TravelPlanner split '{split}' from {local_csv}")
        return load_dataset("csv", data_files={split: local_csv})[split]

    print(f"Local TravelPlanner split '{split}' not found, downloading from HuggingFace...")
    return load_dataset("osunlp/TravelPlanner", split, download_mode="force_redownload")[split]
