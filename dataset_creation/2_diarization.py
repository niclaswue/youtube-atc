import json
import random
import sys
from pathlib import Path
import torch
from pyannote.audio import Pipeline
from tqdm import tqdm
import torchaudio
from pyannote.audio.pipelines.utils.hook import ProgressHook

# Add parent dir to path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import config


def run_diarization(pipeline, audio_path):
    """Runs inference and returns list of segments."""
    with torch.inference_mode():
        waveform, sample_rate = torchaudio.load(audio_path)
        with ProgressHook() as hook:
            diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate}, min_speakers=config.MIN_SPEAKERS, max_speakers=config.MAX_SPEAKERS, hook=hook)
    return [
        {"start": turn.start, "end": turn.end, "speaker": speaker}
        for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True)
    ]


def main():
    print("\n\nYou started the diarization process. This script will run one instance of the diarization model." \
    " However, it may be faster to run multiple instances in parallel if you have enough GPU resources. " \
    "To do this, simply run this script multiple times in separate terminal windows or use GNU parallel.\n\n")
    # Map available .wav files to video IDs
    available_audio = {p.stem: p for p in config.AUDIO_DIR.glob("*.wav")}
    process_queue = [vid for vid in config.VIDEO_IDS if vid in available_audio]

    if not process_queue:
        print("❌ No matching audio files found to process.")
        return

    # Load Model
    print("Loading Diarization Pipeline...")
    pipeline = Pipeline.from_pretrained(
        config.DIARIZATION_MODEL, token=config.HUGGINGFACE_TOKEN
    ).to(config.TORCH_DEVICE)

    # we shuffle to prevent processing the same videos if multiple instances are running
    random.shuffle(process_queue) 

    print(f"🎬 Processing {len(process_queue)} videos...")

    for video_id in tqdm(process_queue, unit="video"):
        output_file = config.DIARIZATION_RESULTS_DIR / f"diarization_{video_id}.json"
        if output_file.exists():
            print(f"⚠️  Diarization for {video_id} already exists. Skipping...")
            continue

        try:
            segments = run_diarization(pipeline, available_audio[video_id])
            result = {
                "file": available_audio[video_id].name,
                "video_id": video_id,
                "video_url": f"https://www.youtube.com/watch?v={video_id}",
                "segments": segments,
            }
            with open(output_file, "w") as f:
                json.dump(result, f, indent=2)

        except Exception as e:
            tqdm.write(f"❌ Error processing {video_id}: {e}")


if __name__ == "__main__":
    main()
