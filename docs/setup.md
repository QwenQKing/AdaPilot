# AdaPilot setup

Run all commands from the repository root. Start only the services needed for your task.

| Task | Required services |
| --- | --- |
| Training | Image generator, four reward services and Qwen2.5-VL-72B-Instruct |
| Inference | Image generator |
| Evaluation | Four scoring services and Qwen4-35B-A3B-FP8 |

The policy launchers use four GPUs. Check that Ray ports 6565, 6566 and 8268 are free before launching, as the scripts can stop processes using those ports.

## Policy environment

```bash
conda create -n adapilot python=3.12 -y
conda activate adapilot
pip install -r adapilot_pip_freeze.txt
```

The [dependency snapshot](../adapilot_pip_freeze.txt) pins vLLM 0.8.2, which requires xgrammar 0.1.16 on Linux x86-64. That release is currently unavailable on public PyPI. To reproduce the pinned environment, use a compatible archived wheel or an existing environment with that version installed.

If FlashAttention fails to build, install the matching [`2.7.4.post1` wheel](https://github.com/Dao-AILab/flash-attention/releases) and retry.

## Image generator

Serve Qwen-Image-2512 in a separate environment. The generator and policy launchers both default to GPUs 0–3. Use separate hosts or edit the GPU assignments before starting both on one machine. The model directory in the launcher defaults to `./Qwen-Image-2512`.

```bash
conda create -n vllm-omni python=3.12 -y
conda activate vllm-omni
pip install vllm==0.20.0 vllm-omni==0.20.0
bash T2I-model/qwen-image.sh
```

The other vLLM-Omni launchers in [`T2I-model/`](../T2I-model/) cover FLUX.2, LongCat, Ovis, Z-Image, and GLM-Image. For ERNIE-Image, install `sglang[all]` in a separate environment and run `bash T2I-model/start_ernie.sh`.

## Reward and scoring services

Download the models to the paths below. Run each service in its own terminal. Use the `adapilot` environment for CLIP, HPS and GroundingDINO. For GLM-OCR, use a separate environment with ModelScope and a Transformers version that supports GLM-OCR. Adjust the GPU IDs to match your hardware.

| Service | Model | Local path | Port |
|---|---|---|---:|
| CLIP | [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) | `models/clip-vit-large-patch14` | 8030 |
| HPS v2.1 | [ViT-H-14 + HPS checkpoint](https://huggingface.co/xswu/HPSv2) | `models/HPSv2` | 8020 |
| GroundingDINO | [GroundingDINO Base](https://huggingface.co/IDEA-Research/grounding-dino-base) | `models/GroundingDINO` | 8010 |
| GLM-OCR | [GLM-OCR](https://modelscope.cn/models/ZhipuAI/GLM-OCR) | `models/GLM-OCR` | 4512 |

```bash
CUDA_VISIBLE_DEVICES=7 CLIP_MODEL_PATH=models/clip-vit-large-patch14 python rewardmodel/clip_server.py
CUDA_VISIBLE_DEVICES=6 HPS_MODEL_DIR=models/HPSv2 python rewardmodel/hps_server.py
CUDA_VISIBLE_DEVICES=5 GDINO_MODEL_PATH=models/GroundingDINO uvicorn --app-dir rewardmodel gdino_server:app --host 0.0.0.0 --port 8010
CUDA_DEVICE=4 GLM_OCR_MODEL_PATH=models/GLM-OCR bash rewardmodel/glm-ocr.sh
```

## Configure the policy shell

Use an OpenAI-compatible endpoint for each judge. During training, Qwen2.5-VL-72B-Instruct supplies reward signals. During evaluation, Qwen4 scores image quality and extracts references for GroundingDINO and OCR.

Set the following variables in the shell where you will run AdaPilot. Replace `localhost` with the corresponding service host when running across machines.

```bash
conda activate adapilot
export IMAGE_GEN_BASE_URL=http://localhost:4011

# Reward and scoring services
export CLIP_SERVER_URL=http://localhost:8030
export HPS_SERVER_URL=http://localhost:8020
export GDINO_SERVER_URL=http://localhost:8010
export GLM_OCR_API_BASE=http://localhost:4512

# Training judge
export VLM_API_BASE=http://localhost:18080
export VLM_MODEL=Qwen2.5-VL-72B-Instruct

# Evaluation judge
export QWEN4_API_BASE=http://localhost:4874
```

Return to the [Quick Start](../README.md#quick-start) to train or run inference.

## Checkpoints and results

- Training reads `train-data/train.parquet` and `train-data/val.parquet`. The default checkpoint directory is `checkpoints/adapilot/adapilot_train`.
- vLLM reads `$CKPT_DIR/latest_checkpointed_iteration.txt`. Keep the full four-rank FSDP checkpoint, including optimizer and extra state files.
- To run a subset, set `export DATASETS_FILTER=DPG-bench,FinMME` before vLLM inference. Use `unset DATASETS_FILTER` to restore all ten benchmarks.
- Inference writes `$RESULT_ROOT/<dataset>/val_raw_step<step>.json`. Use a fresh results directory per run. The evaluator picks the highest step in each dataset directory and can include older scores in its summary.
- Evaluation writes `eval_metrics.json` in each dataset directory and `all_datasets_summary.xlsx` in `$RESULT_ROOT`.

## Experimental PyTorch inference

The paper used vLLM for training and inference. The [PyTorch launcher](../adapilot/scripts/inference_torch.sh) is an experimental alternative. It defaults to GPUs 3 and 2.

Set `BASE_MODEL`, `CKPT_DIR` and `DATA_ROOT` as in the [Quick Start](../README.md#quick-start). Select a checkpoint step with `GLOBAL_STEP`. The launcher looks for a Hugging Face model in `$CKPT_DIR/global_step_<step>/actor/huggingface/`. To merge FSDP shards, place or symlink the matching verl checkout at `$PROJECT_ROOT/verl` so the launcher can run `verl/scripts/model_merger.py`.

```bash
export PROJECT_ROOT="$PWD"
export GLOBAL_STEP=120
export RESULT_ROOT="$PWD/results/torch-$(date +%Y%m%d-%H%M%S)"
bash adapilot/scripts/inference_torch.sh
```
