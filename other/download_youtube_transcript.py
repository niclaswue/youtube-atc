#!/usr/bin/env python3
"""
Download automatically generated transcripts from YouTube videos.
"""

import argparse
import sys
import os
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)
from pathlib import Path
import json

files = Path("/data/youtube/testset/").rglob("*.wav")
testset_video_ids = set([f.stem.replace("seg__", "")[:11] for f in files])

def download_transcript(video_id, output_file=None, language='en', include_timestamps=True):
    """
    Download the automatically generated transcript for a YouTube video.
    
    Args:
        video_id: YouTube video ID
        output_file: Optional file path to save transcript
        language: Language code for transcript (default: 'en')
        include_timestamps: Whether to include timestamps (default: True)
    
    Returns:
        List of transcript segments
    """
    try:
        # Create API instance
        api = YouTubeTranscriptApi()
        
        # Get the transcript list
        transcript_list = api.list(video_id)
        
        # Try to get auto-generated transcript in specified language
        try:
            transcript = transcript_list.find_generated_transcript([language])
            print(f"Found auto-generated transcript in '{language}'")
        except NoTranscriptFound:
            # If not found, get any available auto-generated transcript
            print(f"No auto-generated transcript in '{language}', trying other languages...")
            # Try to find any generated transcript
            for trans in transcript_list:
                if trans.is_generated:
                    transcript = trans
                    print(f"Found auto-generated transcript in '{transcript.language_code}'")
                    break
            else:
                raise NoTranscriptFound(video_id, [language], transcript_list)
        
        # Fetch the actual transcript data
        transcript_data = transcript.fetch()
        
        # Create default output directory and file if not specified
        if output_file is None:
            output_dir = 'youtube_transcripts'
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, f'{video_id}.txt')
        else:
            # Ensure the directory for the output file exists
            output_dir = os.path.dirname(output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
        
        # Format the transcript
        formatted_transcript = format_transcript(transcript_data, include_timestamps)
        
        # Save to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(formatted_transcript)
        print(f"Transcript saved to: {output_file}")
        
        return transcript_data
        
    except TranscriptsDisabled:
        print(f"Error: Transcripts are disabled for video '{video_id}'", file=sys.stderr)
        # sys.exit(1)
    except NoTranscriptFound:
        print(f"Error: No auto-generated transcript found for video '{video_id}'", file=sys.stderr)
        # sys.exit(1)
    except VideoUnavailable:
        print(f"Error: Video '{video_id}' is unavailable", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        # write the video id to a file /tmp/failed_videos.txt
        with open('/tmp/failed_videos.txt', 'a') as f:
            f.write(f"{video_id}\n")

        # import traceback
        # traceback.print_exc()
        # sys.exit(1)


def format_transcript(transcript_data, include_timestamps=True):
    """
    Format transcript data into readable text.
    
    Args:
        transcript_data: List of transcript segments
        include_timestamps: Whether to include timestamps
    
    Returns:
        Formatted transcript string
    """
    lines = []
    
    for segment in transcript_data:
        text = segment.text
        
        if include_timestamps:
            start = segment.start
            json_obj = {
                "start": start,
                "text": text
            }
            
            lines.append(json.dumps(json_obj))
        else:
            lines.append(text)
    
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Download automatically generated transcripts from YouTube videos.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s dQw4w9WgXcQ
  %(prog)s dQw4w9WgXcQ -o transcript.txt
  %(prog)s dQw4w9WgXcQ -l es --no-timestamps
  
By default, transcripts are saved to youtube_transcripts/<video_id>.txt
        """
    )
    
    parser.add_argument(
        'video_id',
        help='YouTube video ID (e.g., dQw4w9WgXcQ from https://youtube.com/watch?v=dQw4w9WgXcQ)'
    )
    
    parser.add_argument(
        '-o', '--output',
        dest='output_file',
        help='Output file path to save the transcript (default: youtube_transcripts/<video_id>.txt)'
    )
    
    parser.add_argument(
        '-l', '--language',
        default='en',
        help='Preferred language code for transcript (default: en)'
    )
    
    parser.add_argument(
        '--no-timestamps',
        action='store_true',
        help='Exclude timestamps from the output'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='%(prog)s 1.0'
    )
    
    # args = parser.parse_args()
    
    # Download the transcript
    # transcript_data = download_transcript(
    #     args.video_id,
    #     args.output_file,
    #     args.language,
    #     not args.no_timestamps
    # )
    for vid in testset_video_ids:
        out_path = Path("/home/wues_ni/Projects/youtube_atc/youtube_transcripts") / f"{vid}.txt"
        if out_path.exists():
            print(f"Transcript for {vid} already exists, skipping download.")
            continue
        download_transcript(
            vid,
            str(out_path),
            "en",
            True
        )
        


if __name__ == '__main__':
    main()