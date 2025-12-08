from pathlib import Path
import wave
from tqdm import tqdm
import argparse

argparser = argparse.ArgumentParser(description="Delete faulty WAV files in a directory.")
argparser.add_argument(
    "directory",
    type=str,
    help="Path to the directory containing wav files to check.",
)
args = argparser.parse_args()
directory = Path(args.directory)

delete_count = 0
for wav_path in tqdm(list(directory.rglob('*.wav')), desc="Checking wav files"):
    try:
        # Attempt to open the WAV file
        with wave.open(str(wav_path), 'rb') as wav_file:
            # Try to read some basic properties to verify file
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            
            # If frames or rate is 0, file is corrupt
            if frames == 0 or rate == 0:
                print(f"Deleting corrupt file: {wav_path}")
                wav_path.unlink()
                delete_count += 1
    except (wave.Error, EOFError, OSError) as e:
        print(f"Error with {wav_path}: {repr(e)}")
        print(f"Deleting faulty file: {wav_path}")
        wav_path.unlink()

if delete_count == 0:
    print(f"No faulty WAV files found in {directory}") 
else:
    print(f"Deleted {delete_count} faulty WAV files.")