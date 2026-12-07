"""Read benchmark records and resolve visual inputs without reading masks."""

import json
import random
from collections import defaultdict
from pathlib import Path

IMAGE_PAIRS = (
    ("pre_disaster.png", "post_disaster.png"),
    ("pre.png", "post.png"),
)
SINGLE_IMAGES = (
    ("rgb.png", "current image"),
    ("post_disaster.png", "post-disaster image"),
    ("post.png", "post-disaster image"),
    ("sar_post.png", "post-disaster SAR image"),
    ("pre_disaster.png", "pre-disaster image"),
    ("pre.png", "pre-disaster image"),
)


def load_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            data = [json.loads(line) for line in stream if line.strip()]
    else:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    if isinstance(data, dict):
        rows = []
        for sample_id, value in data.items():
            if not isinstance(value, dict):
                raise ValueError(f"Record {sample_id} is not an object")
            if "id" in value and str(value["id"]) != str(sample_id):
                raise ValueError(f"Conflicting id in record {sample_id}")
            rows.append({**value, "id": str(sample_id)})
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError("Expected a JSON object keyed by id, a JSON list, or JSONL")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"Record {index} must be an object with an id")
        if isinstance(row["id"], (bool, dict, list)) or row["id"] is None:
            raise ValueError(f"Record {index} has an invalid id")
        row["id"] = str(row["id"])
        if not row["id"] or row["id"] in seen:
            raise ValueError(f"Empty or duplicate id: {row['id']!r}")
        seen.add(row["id"])
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Missing question for {row['id']}")
        if row.get("answer_type") not in (None, "mcq", "yes_no", "numerical"):
            raise ValueError(f"Unknown answer_type for {row['id']}")
    if not rows:
        raise ValueError("Input dataset is empty")
    return rows


def resolve_images(item: dict, dataset_root: Path) -> list[tuple[str, Path]]:
    if "images" in item:
        images = item["images"]
        if not isinstance(images, list) or not images or not all(isinstance(p, str) for p in images):
            raise ValueError("images must be a nonempty list of file paths")
        labels = item.get("image_labels")
        if labels is None:
            labels = (
                ["pre-disaster image", "post-disaster image"]
                if len(images) == 2 else ["current image"] * len(images)
            )
        if not isinstance(labels, list) or len(labels) != len(images) or not all(isinstance(s, str) for s in labels):
            raise ValueError("image_labels must contain one string per image")
        result = [(label, dataset_root / path) for label, path in zip(labels, images)]
    else:
        image = item.get("image")
        if not isinstance(image, str) or not image:
            raise ValueError(f"Missing image/images for {item.get('id')}")
        base = dataset_root / image
        if base.is_file():
            result = [("current image", base)]
        else:
            for pre, post in IMAGE_PAIRS:
                if (base / pre).is_file() and (base / post).is_file():
                    return [("pre-disaster image", base / pre), ("post-disaster image", base / post)]
            result = [(label, base / name) for name, label in SINGLE_IMAGES if (base / name).is_file()][:1]
    if not result:
        raise FileNotFoundError(f"No supported image found for {item.get('id')}: {item.get('image')}")
    for _, path in result:
        if not path.is_file():
            raise FileNotFoundError(path)
    return result


def select_records(rows: list[dict], max_samples: int | None, strategy: str, seed: int) -> list[dict]:
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    if max_samples is None or max_samples >= len(rows):
        return list(rows)
    if strategy == "first":
        return rows[:max_samples]
    rng = random.Random(seed)
    if strategy == "random":
        return rng.sample(rows, max_samples)
    if strategy != "stratified":
        raise ValueError(f"Unknown sample strategy: {strategy}")
    buckets = defaultdict(list)
    for row in rows:
        buckets[str(row.get("level", "unknown"))].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected = []
    keys = sorted(buckets)
    while len(selected) < max_samples:
        for key in keys:
            if buckets[key] and len(selected) < max_samples:
                selected.append(buckets[key].pop())
    return selected
