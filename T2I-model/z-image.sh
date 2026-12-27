export CUDA_VISIBLE_DEVICES=5,6

vllm serve ./z-image \
  --omni \
  --port 4011 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.9 \
  --dtype bfloat16 \
  --served-model-name z-image