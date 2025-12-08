if [ "$1" == "voxtral" ]; then
  GPU="$2"
  MODEL_NAME=mistralai/Voxtral-Mini-3B-2507
  INFERENCE_SETTINGS="--tokenizer_mode mistral --config_format mistral --load_format mistral --max-num-seqs 64 --max-model-len 2K --gpu-memory-utilization 0.98 --enable-chunked-prefill --disable-log-requests"
elif [ "$1" == "openai" ]; then
  GPU="$2"
  MODEL_NAME=openai/whisper-large-v3-turbo
  INFERENCE_SETTINGS="--max-num-seqs 64 --gpu-memory-utilization 0.98 --enable-chunked-prefill --disable-log-requests"
elif [ "$1" == "openai2" ]; then
  GPU="$2"
  MODEL_NAME=openai/whisper-large-v2
  INFERENCE_SETTINGS="--max-num-seqs 64 --gpu-memory-utilization 0.98 --enable-chunked-prefill --disable-log-requests"
elif [ "$1" == "whisper-atc" ]; then
  GPU="$2"
  MODEL_NAME=jacktol/whisper-medium.en-fine-tuned-for-ATC
  INFERENCE_SETTINGS="--max-num-seqs 64 --gpu-memory-utilization 0.98 --enable-chunked-prefill --disable-log-requests"
elif [ "$1" == "mistral" ]; then
  GPU="$2"
  MODEL_NAME=stelterlab/Mistral-Small-3.2-24B-Instruct-2506-FP8
  INFERENCE_SETTINGS="--tokenizer-mode mistral --config-format mistral --load-format mistral --tool-call-parser mistral --enable-auto-tool-choice --gpu-memory-utilization 0.98 --max-model-len 16384  --max_num_seqs 16 --disable-log-requests --enable-prefix-caching"
elif [ "$1" == "kill" ]; then
  GPU="$2"
  SESSION_NAME=vllm-*-gpu-${GPU}
  echo "Killing session ${SESSION_NAME}"
  tmux kill-session -t ${SESSION_NAME}
  exit 0
else
  echo "Usage: $0 {voxtral|openai|whisper-atc|mistral} <GPU_ID>"
  exit 1
fi

INFERENCE_PORT=800${GPU}
SESSION_NAME=vllm-$1-gpu-${GPU}
VLLM_PATH=${HOME}/miniforge3/envs/vllm/bin/vllm

# terminate existing session on GPU if it exists
tmux kill-session -t vllm-*-gpu-${GPU} 2>/dev/null

# start new tmux session with vllm server
tmux new-session -d -s ${SESSION_NAME} "CUDA_VISIBLE_DEVICES=${GPU} ${VLLM_PATH} serve ${MODEL_NAME} ${INFERENCE_SETTINGS} --port ${INFERENCE_PORT}"