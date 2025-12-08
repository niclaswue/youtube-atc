import json
import sys
import os
import numpy as np
import soundfile as sf
from pathlib import Path
from multiprocessing import Pool
from scipy import signal
from tqdm import tqdm

# Add parent dir to path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import config


def duration_filter(segments):
    """Keeps segments within min and max duration."""
    return [
        s
        for s in segments
        if config.MIN_DURATION <= (s["end"] - s["start"]) <= config.MAX_DURATION
    ]


def overlap_filter(segments):
    """Removes segments that overlap with others from different speakers."""
    segments.sort(key=lambda x: x["start"])
    remove_indices = set()
    for i, s1 in enumerate(segments):
        for j in range(i + 1, len(segments)):
            s2 = segments[j]
            if s2["start"] >= s1["end"]:
                break  # Optimization: No more overlaps possible

            # Check overlap logic: max(start) < min(end)
            if s1["speaker"] != s2["speaker"] and max(s1["start"], s2["start"]) < min(
                s1["end"], s2["end"]
            ):
                remove_indices.add(i)
                remove_indices.add(j)

    return [s for i, s in enumerate(segments) if i not in remove_indices]


def isolation_filter(segments):
    """Removes segments that are isolated (no other segment from same speaker within window)."""
    final_kept = []
    # Group by speaker for O(N) lookup
    by_spk = {
        k: [x for x in segments if x["speaker"] == k]
        for k in set(s["speaker"] for s in segments)
    }

    for s in segments:
        is_isolated = True
        for other in by_spk[s["speaker"]]:
            if s is other:
                continue
            # Check if 'other' is within window before or after 's'
            if (
                other["end"] <= s["start"]
                and s["start"] - other["end"] <= config.ISOLATION_WINDOW
            ) or (
                s["end"] <= other["start"]
                and other["start"] - s["end"] <= config.ISOLATION_WINDOW
            ):
                is_isolated = False
                break
        if not is_isolated:
            final_kept.append(s)

    return final_kept


def filter_segments(segments):
    """Filters by Duration, Overlaps, and Isolation."""
    # 1. Filter Duration
    result = duration_filter(segments)

    # 2. Remove Overlapping Segments (Different Speakers)
    result = overlap_filter(result)

    # 3. Remove Isolated Segments
    result = isolation_filter(result)
    return result

def load_and_resample(audio_path: Path):
    """Loads and resamples audio to target sample rate."""
    audio, sr = sf.read(str(audio_path), dtype="float32")

    # Convert to Mono
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    # Resample to target sample rate, if needed
    if sr != config.SAMPLE_RATE:
        num_samples = int(len(audio) * config.SAMPLE_RATE / sr)
        audio = signal.resample(audio, num_samples)
    return audio

def process_video(args):
    """Worker function: Filter metadata first, then load and split audio."""
    json_path, audio_path = args

    try:
        # --- PHASE 1: FILTERING (Fast, Metadata only) ---
        with open(json_path) as f:
            data = json.load(f)

        clean_segments = filter_segments(data.get("segments", []))

        if not clean_segments:
            return 0  # Skip file if no good segments remain

        # --- PHASE 2: AUDIO PROCESSING (Heavy, only if needed) ---
        audio = None

        # Create Output Video Directory
        video_id = audio_path.stem
        save_dir = config.SEGMENTS_DIR / video_id
        save_dir.mkdir(parents=True, exist_ok=True)

        exist_count = 0
        saved_count = 0
        for seg in clean_segments:
            # Format filename
            fname = f"seg__{video_id}__{seg['start']:.3f}_{seg['end']:.3f}_{seg['speaker']}".replace(
                ".", "_"
            )
            if (save_dir / f"{fname}.wav").exists():
                exist_count += 1
                continue  # Skip if already exists
            
            if audio is None: # load and resample only once and only if needed
                audio = load_and_resample(audio_path)

            # Slice audio
            start_idx = max(0, int(seg["start"] * config.SAMPLE_RATE))
            end_idx = min(len(audio), int(seg["end"] * config.SAMPLE_RATE))

            if start_idx < end_idx:
                sf.write(save_dir / f"{fname}.wav", audio[start_idx:end_idx], config.SAMPLE_RATE)
                saved_count += 1

        print(f"✅ Extracted {saved_count} segments from {audio_path.name}, skipped {exist_count} existing segments.")
        return saved_count

    except Exception as e:
        print(f"❌ Error on {audio_path.name}: {e}")
        return 0


def main():
    print("\n\nStarting segment creation from diarization results...\n\n")

    # Gather pairs of (JSON, Audio)
    tasks = []
    for jf in config.DIARIZATION_RESULTS_DIR.glob("diarization_*.json"):
        try:
            with open(jf) as f:
                d = json.load(f)
            audio_file = config.AUDIO_DIR / d["file"]
            if audio_file.exists():
                tasks.append((jf, audio_file))
        except:
            continue

    # Run Parallel Processing
    cpu_count = max(1, config.NUM_WORKERS)
    print(f"🚀 Processing {len(tasks)} videos using {cpu_count} workers...")
    if cpu_count == 1:
        results = [process_video(task) for task in tqdm(tasks)]
    else:
        with Pool(cpu_count) as pool:
            results = list(
                tqdm(pool.imap_unordered(process_video, tasks), total=len(tasks))
            )
    print(f"\n🎉 Segment creation complete! Total segments created: {sum(results)}\n")

    


if __name__ == "__main__":
    main()
