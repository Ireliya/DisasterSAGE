"""Verify the downloaded release's four weight shards without loading them."""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "docs/checkpoint_manifest.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    failed = False
    for weight in manifest["weights"]:
        path = args.model_dir / weight["filename"]
        if not path.is_file() or path.stat().st_size != weight["size"]:
            print(f"FAIL {path.name}: missing or incorrect size")
            failed = True
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != weight["sha256"]:
            print(f"FAIL {path.name}: SHA-256 mismatch")
            failed = True
        else:
            print(f"OK {path.name}: {digest.hexdigest()}")
    if failed:
        raise SystemExit(1)
    print("All weight shards match the unchanged DisasterSAGE-7B release.")


if __name__ == "__main__":
    main()
