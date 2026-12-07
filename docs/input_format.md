# Input Format

## Benchmark JSON

The original test file is a JSON object keyed by sample id:

```json
{
  "sample_001": {
    "image": "fire/event_patch_001",
    "question": "Your task definition, thresholds, options, and spatial scale.",
    "answer_type": "mcq",
    "answer": "B: the reference option text",
    "level": "L1",
    "disaster": "fire"
  }
}
```

`image` is relative to `--dataset-root`. Automatic resolution prefers a complete `pre_disaster.png` / `post_disaster.png` pair (or `pre.png` / `post.png`). Otherwise it tries, in order: `rgb.png`, `post_disaster.png`, `post.png`, `sar_post.png`, `pre_disaster.png`, and `pre.png`. A direct image-file path is also accepted.

The model receives **only the image(s), question, answer-type formatting instruction, and image-role labels**. Masks, reference answers, and reference traces are not passed to the model. A question must contain the task-specific definitions and scale needed to solve it; the inference code does not retrieve hidden templates or annotations.

## Custom JSON/JSONL

A JSON list or JSONL is also accepted. Every row must have a unique `id` and nonempty `question`. Use `images` for explicit paths:

```json
{
  "id": "custom_001",
  "images": ["pre.png", "post.png"],
  "image_labels": ["pre-disaster image", "post-disaster image"],
  "question": "Are roads visibly blocked after the event? Return Yes or No.",
  "answer_type": "yes_no"
}
```

Paths may be absolute or relative to `--dataset-root`; only local files are read. An explicit `images` list takes precedence over `image`. With two explicit images and no labels, the first is treated as pre-disaster and the second as post-disaster; use `image_labels` to override that assumption. The script does not search recursively or automatically read masks.

Supported `answer_type` values are `mcq`, `yes_no`, and `numerical`. `answer_type` may be omitted for custom inference, but scoring requires it together with `answer`. Metadata `level` and `disaster` are used only for grouped scoring, not model input.

## Output JSONL

Each record includes `id`, `prediction` (the unchanged decoded response), the exact prompt/version, image paths/labels, model/revision, token counts, token-limit flag, and latency. If references are present, they are copied to `gold` **after generation** for inspection, never into the prompt. The offline evaluator always uses the reference file's `answer`, not a prediction file's `gold`.

`run_config.json` records the input-file SHA-256, selected ids, revision, prompt version, dtype, generation budget, shard selection, and sampling settings. Resume requires a matching configuration and valid, nonduplicated completed rows. Image contents are not hashed for resume: do not change image files, local model weights, or local processor files during a run.

Greedy generation uses `do_sample=False`, one beam, and 256 new tokens by default. `--seed` controls subset sampling, not stochastic decoding. Floating-point kernels and software/hardware differences can still affect outputs.
