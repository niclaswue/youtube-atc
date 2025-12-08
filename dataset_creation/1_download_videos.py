import subprocess
import time
import random
from typing import List
from pathlib import Path
import sys

from tqdm import tqdm

# Load configuration
sys.path.append(str(Path(__file__).parent.parent))
from config import config


def check_files_exist(video_id: str, output_dir: Path) -> tuple[bool, bool]:
    """
    Check if both wav and info.json files exist for a video.
    """
    audio_file = output_dir / f"{video_id}.wav"
    info_file = output_dir / f"{video_id}.info.json"
    return audio_file.exists(), info_file.exists()


def download_audio(video_id: str, output_dir: Path, force_redownload: bool = False):
    """
    Downloads audio and metadata from YouTube video using yt-dlp.
    """
    wav_exists, json_exists = check_files_exist(video_id, output_dir)

    if not force_redownload and wav_exists and json_exists:
        print(f"✅ Both files for {video_id} already exist. Skipping download.")
        return True

    # Add random delay to avoid rate limiting
    time.sleep(random.uniform(1, 10))

    print(f"⬇️  Downloading audio and metadata for video ID: {video_id}")

    try:
        subprocess.run(
            [
                config.YTDLP_PATH.as_posix(),
                "-f",
                "bestaudio/best",
                "--extract-audio",
                "--audio-format",
                "wav",
                "--audio-quality",
                "0",
                "--write-info-json",
                "-o",
                str(output_dir / f"{video_id}.%(ext)s"),
                f"https://www.youtube.com/watch?v={video_id}",
            ],
            check=True,
            capture_output=True,
            timeout=config.DOWNLOAD_TIMEOUT,
        )

        if all(check_files_exist(video_id, output_dir)):
            print(f"✅ Successfully downloaded both files for {video_id}")
            return True
    except subprocess.TimeoutExpired:
        print(f"❌ Timeout downloading video {video_id}")
        return False
    except subprocess.CalledProcessError as e:
        err_output = e.stderr.decode("utf-8", "ignore") if e.stderr else "Unknown error"
        print(f"❌ Failed to download {video_id}: {err_output}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error downloading {video_id}: {e}")
        return False


def main():
    print("=" * 50)
    print(f"🎬 Found {len(config.VIDEO_IDS)} video IDs to download")
    print("=" * 50)

    # Check current status
    success = 0

    for video_id in tqdm(config.VIDEO_IDS, desc="Downloading videos", unit="video"):
        print(f"\n📹 Processing video: {video_id}")
        success += download_audio(video_id, config.AUDIO_DIR, force_redownload=config.FORCE_REDOWNLOAD)

    # Summary
    print("\n" + "=" * 50)
    print(f"✅ Successfully downloaded: {success} videos")
    print(f"❌ Failed to download: {len(config.VIDEO_IDS) - success} videos")
    print(f"📊 Total: {len(config.VIDEO_IDS)}")


if __name__ == "__main__":
    main()
