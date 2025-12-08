# YouTube-ATC Dataset

Python code for our paper "Can YouTube Stream Recordings Improve Automatic Speech Recognition for Air Traffic Control?"


NOTE: This repository is not finalized. Things may break or change in the future.

## Usage
Create a conda environment and install the necessary dependencies:
```bash
conda create -n yt-atc python=3.12 -y
conda activate yt-atc
pip install uv
uv pip install -r requirements.txt
```

We use vllm for inference of the transcription models and the LLM. You may want to install vllm in a separate environment to benefit from the latest improvements without changing the torch version of the yt-atc environment.

```bash
conda create -n vllm python=3.12 -y
conda activate vllm
pip install uv
uv pip install vllm
```

You can now start a vllm server using the `vllm_server.bash` script.
