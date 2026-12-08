# [AAAI-AISI 2027] DisasterSAGE

## Evidence-to-Action Learning for Disaster Response from Remote Sensing

[![arXiv paper 2612.10599](https://img.shields.io/badge/arXiv-2612.10599-b31b1b.svg)](https://arxiv.org/pdf/2612.10599)

**Yuhang Yan<sup>&#42;</sup>, Xuning Tan<sup>&#42;</sup>, Junsheng Yao, Bokang Yang, Qingyu Li<sup>&dagger;</sup>**<br>
The Chinese University of Hong Kong, Shenzhen

**<sup>&#42;</sup> Equal Contributions &nbsp; <sup>&dagger;</sup> Corresponding Author**

[Model Weights](https://huggingface.co/Ireliya/DisasterSAGE-7B) |
[Quick Start](#quick-start) |
[Benchmark Inference](#benchmark-inference) |
[Evaluation](docs/evaluation.md)

**DisasterSAGE** connects visual disaster evidence to rule-constrained answers through Evidence-to-Action (E2A) learning. **DisasterSAGE-7B** combines a vision-code initialization with E2A supervised fine-tuning, Grounding RL, and Action RL.

![DisasterSAGE-7B framework](assets/framework.png)

## Highlights

- **Evidence-to-Action reasoning:** numerical, spatial, connectivity, and optimization tasks over disaster imagery.
- **Terrestrial and marine coverage:** DisasterSAGE-Bench contains 75,843 tasks across 13 disaster types, 42 events, and five reasoning levels.
- **Image-conditioned inference:** single images and ordered pre/post-disaster pairs, without masks, reference traces, or external code execution at inference time.

[![Five DisasterSAGE-Bench reasoning examples and a map of 42 disaster events](assets/e2a_samples.png)](assets/e2a_samples.png)

*Figure 3. Representative E2A samples from mask-complete evidence to categorical, binary, and quantitative targets across five levels.*

## Release Plan

- [x] Inference and evaluation code.
- [x] **DisasterSAGE-7B** model weights.
- [ ] **Full training code: Coming Soon.** Model initialization, E2A SFT, Grounding RL, and Action RL.
- [ ] **DisasterSAGE-Bench dataset: Coming Soon.**

## News

- **Accepted to AAAI-AISI 2027.**
- **2026-12-07:** inference code and the final **DisasterSAGE-7B** checkpoint released.

## Model

| Model | Checkpoint | Architecture | Download |
| --- | --- | --- | --- |
| **DisasterSAGE-7B** | Final Action RL, following E2A SFT and Grounding RL | Qwen2.5-VL-compatible | [Hugging Face](https://huggingface.co/Ireliya/DisasterSAGE-7B) |

The release pins Hugging Face revision `94e15fb1720117b4ebd42ef457425d41a49a1a72`. The four PyTorch `.bin` shards are approximately 16.6 GB in total. Their SHA-256 hashes and integrity verification are recorded in [the checkpoint manifest](docs/checkpoint_manifest.json). This is the complete final model, not a LoRA adapter or raw merged initialization.

## Environment

Use Python 3.10 or newer. A CUDA GPU is recommended; the weights alone require approximately 16.6 GB, with additional memory needed for image processing and generation.

```bash
git clone https://github.com/Ireliya/DisasterSAGE.git
cd DisasterSAGE
python -m venv .venv
source .venv/bin/activate

# Install a matching torch/torchvision pair for your CUDA version first.
# See https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install -r requirements.txt
```

The release uses `transformers==4.57.6`, `accelerate==1.7.0`, and `qwen-vl-utils==0.0.14`. **PyTorch >= 2.6 is required** to load the unchanged `.bin` checkpoint with Transformers' security checks. SDPA is the default attention implementation; FlashAttention is optional and is not required. No `trust_remote_code=True` or training framework is needed.

## Quick Start

Run commands from the repository root. Substitute your own image paths and question.

### Single Image

```bash
CUDA_VISIBLE_DEVICES=0 python -m pyscripts.run_inference \
  --image path/to/rgb.png \
  --question "Are any roads visibly blocked in this image? Return Yes or No." \
  --answer-type yes_no \
  --device cuda:0
```

### Pre/Post-Disaster Pair

```bash
CUDA_VISIBLE_DEVICES=0 python -m pyscripts.run_inference \
  --image path/to/pre_disaster.png path/to/post_disaster.png \
  --question "Does the post-disaster image show visible building damage? Return Yes or No." \
  --answer-type yes_no \
  --device cuda:0 \
  --output-dir outputs/example
```

The order is **pre-disaster first, post-disaster second**. One image is labeled as the current image by default. For other combinations, pass one label per image through `--image-labels`. These questions illustrate the interface; they are not benchmark examples or claimed results.

The response is returned as JSON containing the unmodified `prediction`, generated token count, token-limit flag, and answer-block flag. With `--output-dir`, responses are written to `predictions.jsonl`, together with `run_config.json`. The prompt requests exactly one `<answer>...</answer>` block; the inference script does not repair or fabricate one when it is absent.

### Local or Offline Weights

```bash
hf download Ireliya/DisasterSAGE-7B \
  --revision 94e15fb1720117b4ebd42ef457425d41a49a1a72 \
  --local-dir weights/DisasterSAGE-7B

python -m pyscripts.verify_checkpoint --model-dir weights/DisasterSAGE-7B

python -m pyscripts.run_inference \
  --model weights/DisasterSAGE-7B --local-files-only \
  --image path/to/rgb.png \
  --question "Are any roads visibly blocked? Return Yes or No." \
  --answer-type yes_no --device cuda:0
```

For GPU memory errors, use a larger GPU, make multiple GPUs visible with `--device auto`, or provide smaller images. Changing image resolution changes the evaluation setting. CPU inference is supported with `--device cpu --dtype float32`, but is slow and needs substantially more RAM.

## Benchmark Inference

**DisasterSAGE-Bench dataset: Coming Soon.** Until the dataset release, use an authorized local copy of DisasterSAGE-Bench, or prepare your own JSON/JSONL in the [documented format](docs/input_format.md). The provided [input example](examples/input.example.json) contains placeholder paths, not real images or ground-truth answers.

For a benchmark copy containing `dataset/disaster_test.json` and image folders under `dataset/`:

```bash
# Validate all paths and ids before loading a model.
python -m pyscripts.run_inference \
  --data dataset/disaster_test.json --dataset-root dataset --dry-run

# Small, level-stratified smoke run.
CUDA_VISIBLE_DEVICES=0 python -m pyscripts.run_inference \
  --data dataset/disaster_test.json --dataset-root dataset \
  --max-samples 10 --sample-strategy stratified \
  --device cuda:0 --dtype float16 --max-new-tokens 256 \
  --output-dir outputs/smoke

# Full split (7,587 tasks for the paper's test set).
CUDA_VISIBLE_DEVICES=0 python -m pyscripts.run_inference \
  --data dataset/disaster_test.json --dataset-root dataset \
  --device cuda:0 --dtype float16 --max-new-tokens 256 \
  --output-dir outputs/test
```

Resume by rerunning the **same command** with `--resume`. Configuration mismatches, duplicate ids, and malformed prediction files are rejected. Two or more GPUs can run disjoint shards; use a different output directory for each shard:

```bash
# GPU 0; run the second command in another terminal.
CUDA_VISIBLE_DEVICES=0 python -m pyscripts.run_inference \
  --data dataset/disaster_test.json --dataset-root dataset \
  --num-shards 2 --shard-index 0 --device cuda:0 --dtype float16 \
  --output-dir outputs/test/shard0

# GPU 1 is mapped to cuda:0 inside this process.
CUDA_VISIBLE_DEVICES=1 python -m pyscripts.run_inference \
  --data dataset/disaster_test.json --dataset-root dataset \
  --num-shards 2 --shard-index 1 --device cuda:0 --dtype float16 \
  --output-dir outputs/test/shard1
```

### Prediction Scoring

```bash
python -m pyscripts.evaluate \
  --data dataset/disaster_test.json \
  --predictions outputs/test/predictions.jsonl \
  --answer-policy legacy --output outputs/test/metrics_legacy.json
```

For shards, pass all JSONL paths after `--predictions`. The evaluator checks completeness and reports both **L1-L5 macro** and **13-disaster macro** scores, plus counts and sample-weighted accuracy. It also prints LaTeX rows.

**Scoring policies matter:** `legacy` retains the original evaluator's permissive answer repair for historical comparisons. The default `strict` policy requires exactly one explicit answer block and does not repair missing answers. Both retain the historical primary numerical tolerance; **units and trace-field correctness are not scored** by this utility. Do not mix policies, prompts, dtypes, or generation budgets in a comparison. See [evaluation details](docs/evaluation.md).

## Dataset Construction Overview

![DisasterSAGE dataset construction](assets/dataset_construction.png)

The figures describe the full research framework. **Full training code and the DisasterSAGE-Bench dataset are coming soon.**

## Repository Structure

```text
DisasterSAGE/
  disastersage/          # model loading, prompts, input resolution, primary metrics
  pyscripts/             # inference and offline evaluation entry points
  examples/              # input schema example (no dataset imagery)
  assets/                # paper framework figures
  docs/                  # input/evaluation contracts and checkpoint hashes
  tests/                 # CPU-only regression tests
  requirements.txt
  LICENSE
```

Run the lightweight tests without a GPU or model download:

```bash
python -m unittest discover -s tests -v
```

## Acknowledgments

We thank the developers of [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), Qwen2.5, Qwen2.5-Coder, Transformers, LLaMA-Factory, and EasyR1/veRL. DisasterSAGE-Bench builds on [DisasterM3](https://github.com/Junjue-Wang/DisasterM3) and [MADOS](https://github.com/gkakogeorgiou/mados). The organization of this inference release is inspired by DisasterM3's public repository.

## License and Responsible Use

Inference code is released under [Apache-2.0](LICENSE). Model weights retain the license stated in their [model card](https://huggingface.co/Ireliya/DisasterSAGE-7B). Dataset imagery and third-party materials remain subject to their original terms and are not relicensed by this repository.

**Research use, not operational advice.** Predictions may contain visual, numerical, and reasoning errors. Do not treat template-based outputs as field-ready emergency recommendations or use this model as the sole basis for disaster-response decisions. Appropriate experts and responsible agencies must independently verify any proposed real-world use.
