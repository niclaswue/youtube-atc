from typing import List

def parse_video_ids(file_path: str) -> List[str]:
    """
    Parse video IDs from a file, handling various formats.
    """
    with open(file_path, "r") as f:
        lines = f.read().strip().splitlines()

    video_ids = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):  # Skip empty lines and comments
            continue

        # Extract video ID from various formats
        if "?v=" in line:
            line = line.split("v=")[-1]
        if "&" in line:
            line = line.split("&")[0]
        if " " in line:
            line = line.split(" ")[0]

        video_id = line.strip()
        if video_id:
            video_ids.append(video_id)

    return video_ids

