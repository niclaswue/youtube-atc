import argparse
import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

from mistral_common.audio import Audio
from mistral_common.protocol.instruct.chunk import RawAudio
from mistral_common.protocol.transcription.request import TranscriptionRequest
from openai import AsyncOpenAI
from tqdm import tqdm


sys.path.append(str(Path(__file__).parent.parent))
from config import config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--port", type=int, default=8000, help="Port number for the API server"
    )
    return parser.parse_args()


def check_and_load_audio(audio_path, model_name):
    """Check if transcription needed and load audio if so."""
    relative_path = audio_path.relative_to(config.SEGMENTS_DIR)
    json_path = (
        config.TRANSCRIPTIONS_DIR / relative_path.parent / f"{audio_path.stem}.json"
    )

    # Skip if already transcribed
    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
        if model_name in data.get("transcripts", {}):
            return audio_path, None, "Already transcribed"

    # Load and validate audio
    try:
        audio = Audio.from_file(str(audio_path), strict=False)
        if audio.duration > config.MAX_DURATION or audio.duration < config.MIN_DURATION:
            return (
                audio_path,
                None,
                f"Audio duration {audio.duration:.2f}s out of bounds",
            )
        return audio_path, RawAudio.from_audio(audio), None
    except Exception as e:
        return audio_path, None, str(e)


async def transcribe_audio(client, model, audio):
    """Transcribe audio using the API."""
    req = TranscriptionRequest(
        model=model, audio=audio, language="en", temperature=0.0
    ).to_openai(exclude=("top_p", "seed"))
    response = await client.audio.transcriptions.create(**req)
    return response.text


def save_transcript(audio_path, model, transcript):
    """Save transcript to JSON file."""
    relative_path = audio_path.relative_to(config.SEGMENTS_DIR)
    json_path = (
        config.TRANSCRIPTIONS_DIR / relative_path.parent / f"{audio_path.stem}.json"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)

    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
    else:
        data = {"file": str(relative_path), "transcripts": {}}

    data.setdefault("transcripts", {})[model] = transcript

    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)


async def transcribe_and_process(client, audio_path, model, semaphore, pbar, executor):
    """Load, transcribe, and save one audio file."""
    async with semaphore:
        # Check and load audio in thread pool
        loop = asyncio.get_running_loop()
        path, audio, error = await loop.run_in_executor(
            executor, check_and_load_audio, audio_path, model
        )

        if error == "Already transcribed":
            pbar.update(1)
            return

        if error:
            tqdm.write(f"Skipping {path.name}: {error}")
            pbar.update(1)
            return

        # Transcribe
        try:
            transcript = await transcribe_audio(client, model, audio)
            save_transcript(path, model, transcript)
        except Exception as e:
            tqdm.write(f"Error processing {path.name}: {e}")
        finally:
            pbar.update(1)


async def main():
    args = parse_args()
    client = AsyncOpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{args.port}/v1")

    print("Initializing...")
    model_list = await client.models.list()
    model = model_list.data[0].id
    print(f"Model: {model}")

    audio_files = list(config.SEGMENTS_DIR.rglob("*.wav"))
    random.shuffle(audio_files)
    print(f"Total files: {len(audio_files)}")
    print(f"Max concurrent requests: {config.MAX_CONCURRENT_REQUESTS_TRANSCRIPTION}\n")

    if not audio_files:
        print("No files to process.")
        return

    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS_TRANSCRIPTION)

    with ThreadPoolExecutor() as executor, tqdm(
        total=len(audio_files), desc="Transcribing"
    ) as pbar:
        tasks = [
            transcribe_and_process(client, path, model, semaphore, pbar, executor)
            for path in audio_files
        ]
        await asyncio.gather(*tasks)

    print("\nProcessing complete!")


if __name__ == "__main__":
    asyncio.run(main())
