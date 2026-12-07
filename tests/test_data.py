import json
import tempfile
import unittest
from pathlib import Path

from disastersage.data import load_records, resolve_images, select_records


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def touch(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_terrestrial_pair_excludes_masks(self):
        for name in ("pre_disaster.png", "post_disaster.png", "masks/road.png"):
            self.touch("event/" + name)
        result = resolve_images({"id": "x", "image": "event"}, self.root)
        self.assertEqual([label for label, _ in result], ["pre-disaster image", "post-disaster image"])
        self.assertEqual([p.name for _, p in result], ["pre_disaster.png", "post_disaster.png"])

    def test_marine_rgb(self):
        path = self.touch("marine/rgb.png")
        self.assertEqual(resolve_images({"image": "marine"}, self.root), [("current image", path)])

    def test_explicit_images_and_labels(self):
        path = self.touch("one.png")
        self.assertEqual(resolve_images({"images": [str(path)], "image_labels": ["SAR"]}, self.root), [("SAR", path)])
        with self.assertRaises(ValueError):
            resolve_images({"images": [str(path)], "image_labels": []}, self.root)

    def test_missing_images_are_errors(self):
        with self.assertRaises(FileNotFoundError):
            resolve_images({"image": "not_here"}, self.root)

    def test_json_dict_and_jsonl_ids(self):
        path = self.root / "data.json"
        path.write_text(json.dumps({"42": {"question": "q", "image": "a"}}))
        self.assertEqual(load_records(path)[0]["id"], "42")
        path = self.root / "data.jsonl"
        path.write_text(json.dumps({"id": 42, "question": "q", "image": "a"}) + "\n")
        self.assertEqual(load_records(path)[0]["id"], "42")

    def test_duplicate_and_conflicting_ids_rejected(self):
        path = self.root / "data.json"
        for value in ([{"id": 1, "question": "q"}, {"id": "1", "question": "q"}], {"1": {"id": "2", "question": "q"}}):
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                load_records(path)

    def test_stratified_sampling_is_deterministic_and_covers_levels(self):
        rows = [{"id": str(i), "level": f"L{i % 5 + 1}"} for i in range(100)]
        selected = select_records(rows, 10, "stratified", 123)
        self.assertEqual(selected, select_records(rows, 10, "stratified", 123))
        self.assertEqual(len({r["id"] for r in selected}), 10)
        self.assertEqual({r["level"] for r in selected}, {"L1", "L2", "L3", "L4", "L5"})
        shards = [selected[i::4] for i in range(4)]
        self.assertEqual(sum(map(len, shards)), 10)
        self.assertEqual(len({r["id"] for s in shards for r in s}), 10)
