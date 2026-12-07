"""Score saved predictions without loading a model or requiring a GPU."""

import argparse
import json
from pathlib import Path

from disastersage.data import load_records
from disastersage.metrics import primary_score, summarize


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Reference test JSON or JSONL.")
    p.add_argument("--predictions", type=Path, nargs="+", required=True, help="One or more prediction JSONL shards.")
    p.add_argument("--output", type=Path, required=True, help="Metrics JSON path.")
    p.add_argument("--answer-policy", choices=["strict", "legacy"], default="strict")
    p.add_argument("--allow-partial", action="store_true", help="Explicitly permit incomplete smoke evaluations.")
    args = p.parse_args(argv)
    references = {row["id"]: row for row in load_records(args.data)}
    predictions = {}
    for path in args.predictions:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_id = str(row["id"])
                if sample_id not in references or sample_id in predictions:
                    p.error(f"Unexpected or duplicated prediction id: {sample_id}")
                if not isinstance(row.get("prediction"), str):
                    p.error(f"Missing string prediction for {sample_id}")
                predictions[sample_id] = row
    missing = set(references) - set(predictions)
    if missing and not args.allow_partial:
        p.error(f"Missing {len(missing)}/{len(references)} predictions. Use --allow-partial only for smoke tests.")
    if not predictions:
        p.error("No predictions to evaluate")
    rows = []
    for sample_id, prediction in predictions.items():
        reference = references[sample_id]
        if "answer" not in reference or not reference.get("answer_type"):
            p.error(f"Reference {sample_id} needs answer and answer_type")
        # Historical files sometimes contain both a repaired and a raw response.
        raw = prediction.get("raw_prediction", prediction["prediction"])
        if not isinstance(raw, str):
            p.error(f"Invalid raw_prediction for {sample_id}")
        rows.append({
            "id": sample_id,
            "prediction": raw,
            **{k: reference[k] for k in ("level", "disaster") if k in reference},
            "primary_score": primary_score(reference["answer_type"], raw, reference["answer"], args.answer_policy),
        })
    metrics = {
        **summarize(rows),
        "answer_policy": args.answer_policy,
        "reference_count": len(references),
        "missing_predictions": len(missing),
        "complete": not missing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for field in ("by_level", "by_disaster"):
        table = metrics[field]
        print(field + " (0-100)")
        print(" | ".join(f"{row['key']}: {row['score']:.2f} (n={row['n']})" if row["score"] is not None else f"{row['key']}: -- (n=0)" for row in table["scores"]))
        print(f"Avg.: {table['avg']:.2f}")
        values = [row["score"] for row in table["scores"]] + [table["avg"]]
        print(" & ".join("--" if v is None else f"{v:.2f}" for v in values) + r" \\")
    print(f"Coverage: {len(predictions)}/{len(references)}; answer policy: {args.answer_policy}")


if __name__ == "__main__":
    main()
