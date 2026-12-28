<div align="center">

### **AdaPilot**: Towards Scene-Adaptive Policy Learning for Cross-Generator Text-to-Image Quality Optimization

**🎉 Accepted at AAAI 2027**

[📄 Paper](https://arxiv.org/abs/2609.29517) | [🏠 Homepage](https://qwenqking.github.io/AdaPilot/) | [🚀 Quick Start](#quick-start) | [💬 Contact](mailto:wenjinliu23@outlook.com)

</div>

---

## Overview

<div align="center">
  <img src="figs/fig-1.png" width="85%" alt="AdaPilot uses visual feedback to refine a poster for The Office"/>
</div>

AdaPilot trains a Qwen2.5-VL-7B agent to refine prompts through multi-turn visual feedback from a frozen image generator. AdaReward selects quality metrics by scene and rewards improvements across turns. The trained agent can also drive unseen generators without retraining.

<div align="center">
  <img src="figs/framework.png" width="95%" alt="Figure 3. AdaPilot’s feedback loop and reward components"/>
</div>

**Initial prompts for generation and refinement (Figure 4)**

<div align="center">
  <img src="figs/initial_prompt.png" width="100%" alt="Phase 1 optimizes the prompt. Phase 2 evaluates the generated image and decides whether to refine it."/>
</div>

## Experimental Results

The paper reports results on six in-distribution and four out-of-distribution benchmarks.

**With and without AdaPilot.** Each pair shows the same prompt on Qwen-Image, GPT-Image-1, or Gemini-3-pro-Image-Preview.

<div align="center">
  <img src="figs/generator_comparison.png" width="100%" alt="Figure 2. Playground, savanna and geometric scenes generated with and without AdaPilot"/>
</div>

**Cross-generator transfer on four unseen generators (Figures 5 and 6)**

Average scores on out-of-distribution datasets

<div align="center">
  <img src="figs/ood_radar_4.png" width="100%" alt="Scores with AdaPilot improve by 2.50 points on FLUX.2, 3.66 on LongCat, 2.49 on Ovis and 2.48 on Z-Image"/>
</div>

Average scores on in-distribution datasets

<div align="center">
  <img src="figs/id_avg_bar.png" width="80%" alt="In-distribution scores with and without AdaPilot for the same four generators"/>
</div>

**Scores across three rounds on all ten benchmarks (Figure 7)**

<div align="center">
  <img src="figs/rounds.png" width="100%" alt="AdaPilot scores by round. Stars and dashed lines mark the best-of-N baseline."/>
</div>

**Comparison with baselines.** The prompt asks for a balloon on the right of a butterfly.

<div align="center">
  <img src="figs/case_study.png" width="95%" alt="Figure 10. Images from AdaPilot and nine baselines for the butterfly and balloon prompt"/>
</div>

## Quick Start

Run the commands from the repository root.

### Environment

```bash
conda create -n adapilot python=3.12 -y
conda activate adapilot
pip install -r adapilot_pip_freeze.txt
```

If FlashAttention fails to build, install the matching [`2.7.4.post1` wheel](https://github.com/Dao-AILab/flash-attention/releases) and retry.

### Image generator

Serve Qwen-Image-2512 in a separate environment. The model directory in the launcher defaults to `./Qwen-Image-2512`.

```bash
conda create -n vllm-omni python=3.12 -y
conda activate vllm-omni
pip install vllm==0.20.0 vllm-omni==0.20.0
bash T2I-model/qwen-image.sh
```

The other vLLM-Omni launchers in [`T2I-model/`](T2I-model/) cover FLUX.2, LongCat, Ovis, Z-Image, and GLM-Image. For ERNIE-Image, install `sglang[all]` in a separate environment and run `bash T2I-model/start_ernie.sh`.

### Reward and scoring services

Download the models to the paths below. In the `adapilot` environment, run one service per terminal and adjust device IDs as needed.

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

Set these URLs in the shell used for training or scoring.

```bash
conda activate adapilot
export IMAGE_GEN_BASE_URL=http://localhost:4011
export CLIP_SERVER_URL=http://localhost:8030
export HPS_SERVER_URL=http://localhost:8020
export GDINO_SERVER_URL=http://localhost:8010
export GLM_OCR_API_BASE=http://localhost:4512
```

### Training

The training script uses `train-data/train.parquet` and `train-data/val.parquet`. Set `VLM_API_BASE` to an OpenAI-compatible endpoint serving the training-time VLM judge.

```bash
export BASE_MODEL=/path/to/Qwen2.5-VL-7B-Instruct
export VLM_API_BASE=http://localhost:18080
export VLM_MODEL=Qwen2.5-VL-72B-Instruct
bash adapilot/scripts/train_adapilot.sh
```

### Inference

Use `eval_data/` for evaluation on ten benchmarks of 128 samples each. Point `CKPT_DIR` to the directory containing the `global_step_*` checkpoints.

```bash
export BASE_MODEL=/path/to/Qwen2.5-VL-7B-Instruct
export CKPT_DIR=/path/to/checkpoints/adapilot/adapilot_train
export DATA_ROOT="$PWD/eval_data"
export RESULT_ROOT="$PWD/results/eval"
```

Choose one inference backend. Both write `$RESULT_ROOT/<dataset>/val_raw_step<step>.json`. To compare backends, set a different `RESULT_ROOT` for each run and use the same directory when scoring that run.

**vLLM** uses the checkpoint specified by `$CKPT_DIR/latest_checkpointed_iteration.txt`. Set `CUDA_VISIBLE_DEVICES` to match the checkpoint's FSDP rank count. To run a subset, export `DATASETS_FILTER=DPG-bench,FinMME`.

```bash
bash adapilot/scripts/inference_vllm.sh
```

**PyTorch** loads the Hugging Face checkpoint from `$CKPT_DIR/global_step_<step>/actor/huggingface/` when it contains `config.json`. Set `GLOBAL_STEP` to the checkpoint step you want to evaluate. To merge FSDP shards, place or symlink the matching verl checkout at `$PROJECT_ROOT/verl` so the launcher can run `verl/scripts/model_merger.py`. The launcher sets `CUDA_VISIBLE_DEVICES=3,2`. Adjust that line in [inference_torch.sh](adapilot/scripts/inference_torch.sh) if needed.

```bash
export PROJECT_ROOT="$PWD"
export GLOBAL_STEP=120
bash adapilot/scripts/inference_torch.sh
```

### Evaluation

Start the scoring services and point `QWEN4_API_BASE` to an OpenAI-compatible endpoint serving `Qwen4-35B-A3B-FP8`. Qwen4 provides visual scores and prompt references for DINO and OCR.

```bash
export QWEN4_API_BASE=http://localhost:4874
bash adapilot/eval_score.sh
```

The evaluator defaults to `results/eval/` for both backends. If you used a custom `RESULT_ROOT`, export it in the scoring shell before running the command. The evaluator writes `eval_metrics.json` in each dataset directory and `all_datasets_summary.xlsx` in the results directory.

## Acknowledgement

This repo benefits from [verl](https://github.com/volcengine/verl) and [vllm-omni](https://github.com/vllm-project/vllm-omni). Thanks for their wonderful works.

---

## BibTeX

If you find this work helpful, please cite:

```bibtex
@misc{adapilot2026,
      title={AdaPilot: Towards Scene-Adaptive Policy Learning for Cross-Generator Text-to-Image Quality Optimization},
      author={Wenjin Liu and Fayuan Ke and Yue Lu and Zhe Cui and Anh Tuan Luu and Haoran Luo},
      year={2026},
      eprint={2609.29517},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.29517},
}
```

---

## License

This project is released under the [Apache License 2.0](LICENSE).
