# Evaluation Contract

## Inputs and Coverage

`pyscripts.evaluate` runs on saved predictions and does not load a model. Pass the original reference split and all prediction shards. Duplicate or unknown ids are errors. By default, every reference id must have a prediction; use `--allow-partial` only for explicitly labeled smoke tests. Missing outputs must not silently disappear from the denominator of a full evaluation.

The reference split has 7,587 tasks. This code release does not redistribute that split or its imagery. A different local reference file will naturally have different counts.

## Answer Extraction

- **`strict` (default):** exactly one complete, nonempty `<answer>...</answer>` block is required. Missing/multiple blocks score zero. No final answer is synthesized from intermediate trace text. This policy changes extraction only; it is not a complete JSON-schema or unit validator.
- **`legacy`:** reproduces the historical v4 answer-repair behavior. It may infer an MCQ answer from phrases such as "final answer", normalize yes/no, or wrap parsed numerical values in an answer block. Without an answer block, numerical repair can read numbers from explanatory text. Use this explicitly for comparisons with the original evaluator, not as evidence of valid output formatting.

Inference always saves the unmodified response. For historical prediction files containing both `prediction` and `raw_prediction`, evaluation starts from `raw_prediction`. The reported answer-block rate is measured before repair. Keep strict and legacy results separately named.

```bash
# Full, historical-primary-metric evaluation.
python -m pyscripts.evaluate \
  --data dataset/disaster_test.json \
  --predictions outputs/test/shard0/predictions.jsonl outputs/test/shard1/predictions.jsonl \
  --answer-policy legacy --output outputs/test/metrics_legacy.json

# Formatting-sensitive evaluation of the same raw responses.
python -m pyscripts.evaluate \
  --data dataset/disaster_test.json \
  --predictions outputs/test/shard0/predictions.jsonl outputs/test/shard1/predictions.jsonl \
  --answer-policy strict --output outputs/test/metrics_strict.json
```

## Primary Sample Scores

- **MCQ:** exact normalized option-letter accuracy (A-D); option text does not enter the primary score.
- **Yes/no:** exact normalized yes/no accuracy.
- **Numerical:** every parsed component must be finite and within 20% relative error of its reference. When `abs(reference) < 1e-6`, the absolute-error threshold is 0.2. Vectors require equal component counts. Named numeric dictionaries are flattened in sorted key order, ignoring `unit`; a `value` field takes precedence, as in the original evaluator.

**Scope:** the historical primary metric does not validate units, dictionary-key semantics, trace-field correctness, or action safety. In particular, matching numeric values with inconsistent units can pass. These metrics must not be described as a unit-correctness or trace-validity evaluation. This release preserves the implemented primary metric rather than silently changing it to match a broader prose description.

## Aggregation

All reported scores use a **0-100** scale:

- Each level/disaster score is the mean primary sample score in that group.
- `by_level.avg` is the unweighted mean across populated levels.
- `by_disaster.avg` is the unweighted mean across populated disaster categories.
- `micro_avg` is the mean over all scored samples, so it need not equal either macro score.
- Unpopulated groups are `null` in JSON and `--` in the LaTeX output, never a fabricated zero.

The evaluator prints counts and LaTeX rows for both groupings. A partial evaluation cannot support claims about all five levels or all 13 disasters. Compare models only under the same split, visual inputs, prompt, extraction policy, dtype, and generation budget. A token-limit warning can indicate that no final answer was reached; increasing the budget is a different evaluation setting.

## Release Validation

CPU-only regression tests cover input resolution, pre/post ordering, exclusion of automatically discovered masks, nonleakage of reference answers into prompts, numerical tolerance, strict/legacy extraction, macro aggregation, shard coverage, and duplicate/incomplete prediction rejection:

```bash
python -m unittest discover -s tests -v
```

The framework figures show the full research method, including training rewards. The scoring utility here implements only the primary final-answer metric described above, not the training rewards.
