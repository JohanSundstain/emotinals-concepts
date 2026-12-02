docker run -d --gpus all \
  -v ~/kopylovmatvey/Qwen3-32B-FP8:/app/model \
  -p 8000:8000 \
  --shm-size 32G \
  --name vllm-qwen3-fp8 \
  vllm/vllm-openai:latest \
  /app/model \
  --served-model-name qwen3-32b-fp8 \
  --quantization fp8 \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
