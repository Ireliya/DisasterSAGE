"""Single-example and resumable benchmark inference with DisasterSAGE-7B."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from disastersage import DEFAULT_MODEL, DEFAULT_REVISION
from disastersage.data import load_records, resolve_images, select_records
from disastersage.metrics import answer_blocks
from disastersage.prompts import PROMPT_VERSION, build_prompt


def positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--question", help="Single-example question (requires --image).")
    inputs.add_argument("--data", type=Path, help="Benchmark JSON or JSONL.")
    p.add_argument("--image", nargs="+", help="One image, or ordered pre/post images.")
    p.add_argument("--image-labels", nargs="+", help="Optional label per --image.")
    p.add_argument("--answer-type", choices=["mcq", "yes_no", "numerical"])
    p.add_argument("--dataset-root", type=Path, default=Path("."))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", help="HF revision; defaults to the pinned release for the official model.")
    p.add_argument("--device", default="auto", help="auto, cuda:0, cuda:1, or cpu.")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--attention", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--max-new-tokens", type=positive, default=256)
    p.add_argument("--output-dir", type=Path, help="Required for dataset inference.")
    p.add_argument("--max-samples", type=positive)
    p.add_argument("--sample-strategy", choices=["first", "random", "stratified"], default="first")
    p.add_argument("--seed", type=int, default=20260520)
    p.add_argument("--num-shards", type=positive, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Skip completed ids only when the run configuration matches.")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs without loading weights or writing predictions.")
    return p


def existing_predictions(path: Path, selected_ids: set[str]) -> set[str]:
    seen = set()
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_id = str(row["id"])
                if sample_id not in selected_ids or sample_id in seen or not isinstance(row.get("prediction"), str):
                    raise ValueError(f"Invalid, duplicate, or unexpected prediction at {path}:{line_number}")
                seen.add(sample_id)
        if path.stat().st_size:
            with path.open("rb") as stream:
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    raise ValueError("Prediction file has no final newline; inspect the interrupted last record before resuming")
    return seen


def main(argv: list[str] | None = None) -> None:
    p = parser()
    args = p.parse_args(argv)
    if not 0 <= args.shard_index < args.num_shards:
        p.error("--shard-index must be in [0, --num-shards)")
    if args.data:
        if args.image or args.image_labels or args.answer_type:
            p.error("--image, --image-labels and --answer-type are single-example options")
        if not args.output_dir and not args.dry_run:
            p.error("--output-dir is required for dataset inference")
        rows = load_records(args.data)
    else:
        if not args.image:
            p.error("--question requires --image")
        if args.resume and not args.output_dir:
            p.error("--resume requires --output-dir")
        rows = [{"id": "example", "question": args.question, "images": args.image, "answer_type": args.answer_type}]
        if args.image_labels:
            rows[0]["image_labels"] = args.image_labels
        if not args.question.strip():
            p.error("--question must not be empty")
    selected = select_records(rows, args.max_samples, args.sample_strategy, args.seed)[args.shard_index::args.num_shards]
    if not selected:
        p.error("No records selected for this shard")
    resolved = {row["id"]: resolve_images(row, args.dataset_root) for row in selected}
    if args.dry_run:
        print(json.dumps({"selected_samples": len(selected), "total_samples": len(rows), "image_counts": sorted({len(v) for v in resolved.values()}), "ids": [r["id"] for r in selected]}, indent=2))
        return
    config = {
        "model": args.model,
        "revision": args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else None),
        "device": args.device,
        "dtype": args.dtype,
        "attention": args.attention,
        "max_new_tokens": args.max_new_tokens,
        "prompt_version": PROMPT_VERSION,
        "dataset_root": str(args.dataset_root.resolve()),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest() if args.data else None,
        "single_example": rows if not args.data else None,
        "sample_strategy": args.sample_strategy,
        "seed": args.seed,
        "selected_ids": [row["id"] for row in selected],
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
    }
    completed = set()
    prediction_path = None
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config_path = args.output_dir / "run_config.json"
        prediction_path = args.output_dir / "predictions.jsonl"
        if config_path.exists():
            if not args.resume:
                p.error("Output directory already contains a run. Use --resume or a new directory.")
            if json.loads(config_path.read_text()) != config:
                p.error("Resume configuration differs from the original run")
            completed = existing_predictions(prediction_path, set(config["selected_ids"]))
        elif prediction_path.exists():
            p.error("Predictions exist without run_config.json; use a new output directory")
        else:
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    pending = [row for row in selected if row["id"] not in completed]
    if not pending:
        print(f"All {len(selected)} predictions are complete; no model loaded.", file=sys.stderr)
        return
    from disastersage.model import DisasterSAGE

    runner = DisasterSAGE(args.model, args.revision, args.device, args.dtype, args.attention, args.local_files_only)
    stream = prediction_path.open("a", encoding="utf-8") if prediction_path else None
    try:
        for index, item in enumerate(pending, len(completed) + 1):
            images = resolved[item["id"]]
            prompt = build_prompt(item, [label for label, _ in images])
            result = runner.generate(prompt, [path for _, path in images], args.max_new_tokens)
            row = {
                "id": item["id"],
                "model": args.model,
                "revision": runner.revision,
                "prompt_version": PROMPT_VERSION,
                "question": item["question"],
                "prompt": prompt,
                "images": [str(path) for _, path in images],
                "image_labels": [label for label, _ in images],
                **{key: item[key] for key in ("answer_type", "level", "disaster") if key in item},
                **result,
                "answer_block_present": len(answer_blocks(result["prediction"])) == 1,
            }
            if "answer" in item:
                row["gold"] = item["answer"]
            encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
            if stream:
                stream.write(encoded + "\n")
                stream.flush()
            else:
                print(encoded)
            print(f"[{index}/{len(selected)}] id={item['id']} tokens={result['generated_tokens']} answer_block={row['answer_block_present']}", file=sys.stderr, flush=True)
    finally:
        if stream:
            stream.close()


if __name__ == "__main__":
    main()
