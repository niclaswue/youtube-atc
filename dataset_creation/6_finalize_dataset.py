import json
import csv
import re
from pathlib import Path
import random
import sys

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import config

random.seed(0)


def parse_duration_from_name(filename):
    time_parts = filename[18:].split("_")
    start = float(f"{time_parts[0]}.{time_parts[1]}")
    end = float(f"{time_parts[2]}.{time_parts[3]}")
    return end - start


def clean_transcript(transcript):
    transcript = re.sub(r"\[.*?\]", "", transcript)
    transcript = transcript.replace("*", "").replace("-", "").replace("'", "")
    transcript = transcript.replace("?", "").replace(",", " ")
    transcript = re.sub(r"\s+", " ", transcript).strip()
    return transcript.lower()


def load_training_data():
    dataset = []
    for file in config.TRANSCRIPTIONS_DIR.rglob("*.json"):
        with open(file) as f:
            data = json.load(f)

        llm_result = data.get("llm_result")

        if llm_result and llm_result.get("classification") in config.KEEP_CLASSES:
            transcript = llm_result.get("combined_transcript")
            if not transcript:
                continue

            video_id = file.parent.name
            audio_file = config.SEGMENTS_DIR / video_id / f"{file.stem}.wav"
            cleaned_transcript = clean_transcript(transcript)

            if cleaned_transcript and re.fullmatch(r"[a-z ]+", cleaned_transcript):
                duration = parse_duration_from_name(file.stem)
                if len(cleaned_transcript) < config.MIN_CHARACTERS or len(cleaned_transcript) > config.MAX_CHARACTERS:
                    continue
                dataset.append(
                    {
                        "wav_filename": str(audio_file),
                        "transcript": cleaned_transcript,
                        "duration": duration,
                        "origin": video_id,
                    }
                )

    return dataset

def write_csv(data, filename):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["wav_filename", "transcript", "duration", "origin"]
        )
        writer.writeheader()
        writer.writerows(data)


def main():
    # Load training data
    training_data = load_training_data()

    duration = sum(d["duration"] for d in training_data)
    print(f"Total training samples: {len(training_data)}")
    print(f"Total duration: {duration/3600:.2f} hours")

    # Write to CSV
    write_csv(training_data, config.DATASET_SAVE_PATH)
    print(f"Final dataset saved to {config.DATASET_SAVE_PATH}")


if __name__ == "__main__":
    main()
