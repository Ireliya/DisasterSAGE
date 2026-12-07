"""Portable primary metrics from the original DisasterSAGE evaluation scripts.

Legacy mode deliberately retains the historical extraction and numerical
semantics. Strict mode requires an explicit answer block and performs no repair.
Neither mode verifies units or intermediate trace fields.
"""

import ast
import json
import math
import re
from collections import defaultdict

CHOICES = ["A", "B", "C", "D"]
LEVELS = ["L1", "L2", "L3", "L4", "L5"]
DISASTERS = [
    "landslide", "earthquake", "tornado", "conflict", "fire", "explosion",
    "tsunami", "hurricane", "volcano", "flooding", "oilspill",
    "debrispollution", "ecologicalbloom",
]
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def answer_blocks(text: str) -> list[str]:
    return [s.strip() for s in ANSWER_PATTERN.findall(str(text))]


def extract_answer_text(text: str) -> str:
    blocks = answer_blocks(text)
    if blocks:
        return blocks[0]
    text = str(text).strip()
    return text.splitlines()[-1].strip() if text else ""


def normalize_choice(text: str) -> str:
    ans = extract_answer_text(text).strip().upper()
    if ans in CHOICES:
        return ans
    match = re.search(r"^\s*[\(\[]?([A-D])[\)\]]?\s*[:\uFF1A]\s*.+$", ans, re.DOTALL)
    if match:
        return match.group(1)
    match = re.search(r"^\s*[\(\[]?([A-D])[\)\].:\uFF1A\u3001]?\s*$", ans)
    if match:
        return match.group(1)
    match = re.search(r"(?:ANSWER\s*(?:IS|:)?\s*|OPTION\s*)\b([A-D])\b", ans)
    return match.group(1) if match else ""


def normalize_yes_no(text: str) -> str:
    ans = extract_answer_text(text).strip().lower()
    if ans in {"yes", "no"}:
        return ans
    match = re.search(r"\b(yes|no)\b", ans, re.IGNORECASE)
    return match.group(1).lower() if match else ""


def parse_numeric_values(value) -> list[float] | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, list):
        vals = [parse_numeric_values(item) for item in value]
        flat = [number for sublist in vals if sublist for number in sublist]
        return flat or None
    if isinstance(value, dict):
        if "value" in value:
            return parse_numeric_values(value["value"])
        vals = []
        for key in sorted(value):
            if key == "unit":
                continue
            parsed = parse_numeric_values(value[key])
            if parsed:
                vals.extend(parsed)
        return vals or None
    text = extract_answer_text(str(value)).strip()
    for candidate in (text, text.replace("'", '"')):
        try:
            return parse_numeric_values(json.loads(candidate))
        except (ValueError, TypeError):
            pass
    try:
        return parse_numeric_values(ast.literal_eval(text))
    except (ValueError, SyntaxError, TypeError):
        pass
    matches = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    return [float(match) for match in matches] if matches else None


def repair_legacy_answer(answer_type: str, prediction: str) -> str:
    """Historical v4 repair, opt-in via the evaluator's legacy policy."""
    text = str(prediction or "").strip()
    if answer_blocks(text):
        return text
    if answer_type == "mcq":
        for pattern in (
            r"(?:final\s+answer|answer)\s*(?:is|:|=)?\s*([A-D]\s*[:\uFF1A]\s*[^\n<]+)",
            r"^\s*([A-D]\s*[:\uFF1A]\s*[^\n<]+)\s*$",
        ):
            matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
            if matches:
                return f"<answer>{matches[-1].group(1).strip()}</answer>"
        patterns = [
            r"<answer>\s*([A-D])\s*</answer>",
            r"(?:final\s+answer|answer|option|choice|bin)\s*(?:is|:|=)?\s*[\(\[]?([A-D])\b",
            r"(?:therefore|thus|so|falls?\s+into)\D{0,40}\b([A-D])\b",
            r"\b([A-D])\s*(?:is\s+the\s+)?(?:correct|best)\b",
            r"^\s*[\(\[]?([A-D])[\)\].:\uFF1A\u3001]?\s*$",
        ]
        matches = [
            (match.start(), match.group(1).upper())
            for pattern in patterns
            for match in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
        ]
        return f"<answer>{sorted(matches, key=lambda item: item[0])[-1][1]}</answer>" if matches else text
    if answer_type == "yes_no":
        value = normalize_yes_no(text)
        if value:
            return f"<answer>{value.capitalize()}</answer>"
    if answer_type == "numerical":
        for candidate in (text, text.replace("'", '"')):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, (dict, list)):
                    return f"<answer>{json.dumps(parsed, ensure_ascii=False)}</answer>"
            except (ValueError, TypeError):
                pass
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (dict, list)):
                return f"<answer>{json.dumps(parsed, ensure_ascii=False)}</answer>"
        except (ValueError, SyntaxError, TypeError):
            pass
        values = parse_numeric_values(text)
        if values and all(math.isfinite(v) for v in values):
            payload = {"value": values[0], "unit": "SI"} if len(values) == 1 else {"values": values, "unit": "SI"}
            return f"<answer>{json.dumps(payload, ensure_ascii=False)}</answer>"
    return text


def primary_score(answer_type: str, prediction: str, gold, policy: str = "strict") -> float:
    if policy == "strict":
        blocks = answer_blocks(prediction)
        if len(blocks) != 1 or not blocks[0]:
            return 0.0
        prediction = blocks[0]
    elif policy == "legacy":
        prediction = repair_legacy_answer(answer_type, prediction)
    else:
        raise ValueError(f"Unknown answer policy: {policy}")
    if answer_type == "mcq":
        pv, gv = normalize_choice(prediction), normalize_choice(str(gold))
        return float(bool(gv) and pv == gv)
    if answer_type == "yes_no":
        pv, gv = normalize_yes_no(prediction), normalize_yes_no(str(gold))
        return float(bool(gv) and pv == gv)
    if answer_type != "numerical":
        raise ValueError(f"Unknown answer_type: {answer_type}")
    pv, gv = parse_numeric_values(prediction), parse_numeric_values(gold)
    if not pv or not gv or len(pv) != len(gv) or any(not math.isfinite(v) for v in pv + gv):
        return 0.0
    return float(all(
        (abs(p - g) <= 0.2 if abs(g) < 1e-6 else abs(p - g) / abs(g) <= 0.2)
        for p, g in zip(pv, gv)
    ))


def group_scores(rows: list[dict], field: str, order: list[str]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get(field, "unknown"))].append(row["primary_score"])
    keys = order + sorted(set(groups) - set(order))
    scores = [
        {"key": key, "n": len(groups[key]), "score": 100 * sum(groups[key]) / len(groups[key]) if groups[key] else None}
        for key in keys
    ]
    populated = [s["score"] for s in scores if s["score"] is not None]
    return {"scores": scores, "avg": sum(populated) / len(populated) if populated else None}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No scored predictions")
    return {
        "n": len(rows),
        "score_scale": "0-100",
        "micro_avg": 100 * sum(r["primary_score"] for r in rows) / len(rows),
        "answer_block_rate": sum(len(answer_blocks(r["prediction"])) == 1 for r in rows) / len(rows),
        "by_level": group_scores(rows, "level", LEVELS),
        "by_disaster": group_scores(rows, "disaster", DISASTERS),
        "score_definition": "Exact MCQ letter / yes-no accuracy; all numerical components within 20% relative error (absolute 0.2 for |GT| < 1e-6). Units and trace fields are not scored. Avg. is the unweighted mean over populated groups.",
    }
