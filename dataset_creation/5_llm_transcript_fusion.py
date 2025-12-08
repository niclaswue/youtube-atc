import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
from config import config

def load_json(path: Path) -> dict:
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


async def get_model_name(client):
    """Safely fetch model name, handling potential NoneTypes in API response."""
    models = await client.models.list()
    return models.data[0].id

async def process_file(client, file_path, model, prompt_template, semaphore):
    """Pipeline: Load -> Check -> Classify -> Save."""
    loop = asyncio.get_running_loop()

    # 1. Load Transcript (in thread to avoid blocking loop)
    data = await loop.run_in_executor(None, load_json, file_path)
    
    # Skip if invalid or already classified
    if not data or data.get("llm_result"):
        return

    async with semaphore:
        try:
            # 2. Load Context Metadata
            video_id = "__".join(file_path.stem.replace("seg__", "").split("__")[:-1])
            meta_path = config.AUDIO_DIR / f"{video_id}.info.json"
            metadata = await loop.run_in_executor(None, load_json, meta_path)

            context = f"Title: {metadata.get('title', '')} | Description: {metadata.get('description', '')}"[:1000]
            transcript_str = json.dumps(data.get("transcripts", {}), indent=4)
            
            user_content = (
                f"<INPUT>\n{transcript_str}\n</INPUT>"
                f"<SOURCE_CONTEXT_MAY_HELP>{context}</SOURCE_CONTEXT_MAY_HELP>"
            )

            # 3. Call LLM
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt_template},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.15,
                max_tokens=16384,
            )
            
            content = response.choices[0].message.content.strip()

            # 4. Parse Result
            if "<RESULT>" in content and "</RESULT>" in content:
                result_str = content.split("<RESULT>")[1].split("</RESULT>")[0].strip()
                classification = json.loads(result_str)
            else:
                classification = {"combined_transcript": ""}

            # 5. Save Result
            data["llm_result"] = classification
            await loop.run_in_executor(None, lambda: file_path.write_text(json.dumps(data, indent=4)))

        except Exception as e:
            print(f"Error processing {file_path.name}: {e}")

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    client = AsyncOpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{args.port}/v1")
    model_name = await get_model_name(client)
    prompt_text = Path(config.PROMPT_FILE).read_text(encoding='utf-8').strip()

    # Gather files
    files = list(config.TRANSCRIPTIONS_DIR.rglob("*.json"))
    random.shuffle(files)
    print(f"Processing {len(files)} files using model: {model_name}")

    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS_LLM)
    
    # Create tasks and run with progress bar
    tasks = [process_file(client, f, model_name, prompt_text, semaphore) for f in files]
    
    # Run tasks and update tqdm as they complete
    for _ in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Classifying"):
        await _

if __name__ == "__main__":
    asyncio.run(main())