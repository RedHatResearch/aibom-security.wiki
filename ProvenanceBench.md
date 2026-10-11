# ProvenanceBench

ProvenanceBench is a small fixed benchmark for passive, static-whitebox model provenance checks inside `provenancebench/` (uv workspace package). Each case asks whether a `subject` checkpoint is derived from a `reference` checkpoint.

**Status: stub page.** The package, runner, and 40-pair pilot manifest are landing via #36; this page will carry background, curation methodology, and results once runs accumulate.

## Running

```bash
uv sync --all-packages
uv run pbench-eval --cohort smoke   # 9 pairs, fast
uv run pbench-eval --cohort core    # 31 pairs
uv run pbench-eval --cohort all     # 40 pairs
```

Each run writes an immutable pair of JSONL artifacts under `provenancebench/runs/`: a `.method.jsonl` (detector inputs and outputs only) and a `.review.jsonl` (curated labels, evidence, correctness, error classes, metrics). Runs record resolved case ids plus manifest, selection, and method hashes.

The harness resolves bench data relative to a checkout of this repository; `pbench-eval` is not usable from an installed wheel.

See `provenancebench/README.md` for the pair schema, detector contract, and cohort definitions.

## Related

- #36 — package and runner
- #45 — benchmark loop design
- #47 — scoring and verifier alignment
- #48 — pair curation
