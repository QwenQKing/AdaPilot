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

## Experimental Results

Each pair shows the same prompt without AdaPilot (left) and with AdaPilot (right). See the [paper](https://arxiv.org/abs/2609.29517) for results across all ten benchmarks.

<div align="center">
  <img src="figs/generator_comparison.png" width="100%" alt="Figure 2. Playground, savanna and geometric scenes generated with and without AdaPilot"/>
</div>

## Quick Start

Follow the [setup guide](docs/setup.md) to install dependencies, start the required services and configure endpoints. Run the commands below from the repository root in the same shell.

### 1. Set the model paths

```bash
export BASE_MODEL=/path/to/Qwen2.5-VL-7B-Instruct
export CKPT_DIR="$PWD/checkpoints/adapilot/adapilot_train"
```

### 2. Train the policy

If you already have a trained checkpoint, point `CKPT_DIR` to its directory and skip to step 3.

```bash
bash adapilot/scripts/train_adapilot.sh
```

### 3. Run vLLM inference

The launcher uses the latest checkpoint and generates images for 128 prompts per benchmark.

```bash
export DATA_ROOT="$PWD/eval_data"
export RESULT_ROOT="$PWD/results/eval-$(date +%Y%m%d-%H%M%S)"
bash adapilot/scripts/inference_vllm.sh
```

### 4. Evaluate the images

```bash
bash adapilot/eval_score.sh
```

Find the benchmark scores in `$RESULT_ROOT/all_datasets_summary.xlsx` and the per-image scores in each dataset’s `eval_metrics.json`.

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
