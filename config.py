import os
from typing import List
from pathlib import Path
from dataclasses import dataclass, field
import torch
from dotenv import load_dotenv

from helpers import parse_video_ids

load_dotenv()  # Load environment variables from .env file

@dataclass
class Config:
    # --- 📂 Directory Setup ---
    BASE_DIR: Path = Path("/data/youtube_clean")
    AUDIO_DIR: Path = BASE_DIR / "raw_audio" # directory to store raw, long downloaded wav files extracted from YouTube videos
    SEGMENTS_DIR: Path = BASE_DIR / "audio_segments" # directory to store audio segments after voice activity detection
    DIARIZATION_RESULTS_DIR: Path = BASE_DIR / "diarization_results" # directory to store diarization results (json files)
    TRANSCRIPTIONS_DIR: Path = BASE_DIR / "transcriptions" # directory to store transcription results (json files)
    DATA_DIR: Path = Path(__file__).parent / "data" 


    # video download config
    YTDLP_PATH: Path = Path("yt-dlp") # you may need to adjust this path if yt-dlp is not in your PATH
    DOWNLOAD_TIMEOUT: int = 900  # seconds, increase for slower connections or longer videos
    VIDEO_IDS_FILE: Path = DATA_DIR / "video_ids.txt"
    FORCE_REDOWNLOAD: bool = False  # set to True to re-download videos even if files exist

    # diarization config
    TORCH_DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # set to "cpu" or "cuda", defaults to cuda if available
    DIARIZATION_MODEL: str = "pyannote/speaker-diarization-community-1" # you need to accept the model terms on huggingface
    HUGGINGFACE_TOKEN: str = os.environ.get("HF_TOKEN") # hf.co/settings/tokens
    MIN_SPEAKERS: int = 2 # minimum number of speakers expected in the audio
    MAX_SPEAKERS: int = 99 # maximum number of speakers expected in the audio
    
    # segment creation config
    NUM_WORKERS: int = os.cpu_count() - 1  # number of parallel workers for segment creation
    SAMPLE_RATE: int = 16000  # target sample rate for audio segments
    MIN_DURATION: float = 1.0  # min segment duration in seconds
    MAX_DURATION: float = 20.0 # max segment duration in seconds
    ISOLATION_WINDOW: float = 30.0 # if no other speaker within this window, segment is discarded

    # transcription config
    MAX_CONCURRENT_REQUESTS_TRANSCRIPTION: int = 100  # max concurrent transcription requests

    # LLM fusion config
    MAX_CONCURRENT_REQUESTS_LLM: int = 100  # max concurrent LLM classification requests
    PROMPT_FILE: Path = DATA_DIR / "llm_system_prompt.txt"  # path to the prompt file for LLM fusion

    # finalize dataset config
    MIN_CHARACTERS: int = 3  # minimum characters in cleaned transcript to be included
    MAX_CHARACTERS: int = 250  # maximum characters in cleaned transcript to be included
    KEEP_CLASSES: List[str] = field(default_factory=lambda: ["atco", "pilot", "unsure"]) # classes to keep in the final dataset
    DATASET_SAVE_PATH: Path = DATA_DIR / "youtube_atc.csv"  # path to save the final dataset


    def __post_init__(self):
        # check and create directories if they don't exist
        self.BASE_DIR.mkdir(parents=True, exist_ok=True)
        self.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        self.DIARIZATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
        self.TRANSCRIPTIONS_DIR.mkdir(parents=True, exist_ok=True)

        assert self.VIDEO_IDS_FILE.exists(), f"Video IDs file not found at {self.VIDEO_IDS_FILE}"
        self.VIDEO_IDS: List[str] = parse_video_ids(self.VIDEO_IDS_FILE.as_posix()) # we parse the video IDs from the file here
        assert len(self.VIDEO_IDS) > 0, "No video IDs found in the provided file."



config = Config()