# Results

| Folder | Experiment |
|---|---|
| `round1/` | block partitions, cleaning audit, exposure ledger, first ablations |
| `round2/` | 212 runs: 10-seed main configurations, matched designs, controls, baselines, bootstrap tables |
| `x1_original_release/` | original CICIDS2017 release analyses (20 runs) |
| `round3/` | 138 runs: matched-FPR comparison, near-duplicate grouping, paired LOTO, exact re-timing (tables M1 to M8) |

Each round folder holds:

- `runs.jsonl`: one record per trained model
- `config_manifest.json`: settings, seeds, input hashes and versions
- `tables/`: the CSVs used in the paper

See `../docs/RESULTS_MAP.md` for the mapping to paper tables and figures.
