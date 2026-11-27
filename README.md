# Low False-Positive Transfer of Flow-Feature Slow-Rate HTTP Detectors across CIC Benchmarks

Code, notebooks and results for the paper (repository: https://github.com/syedhabib7779-cyber/slowrate-http-transfer-P3):

> Syed Habib Ullah Shah, Sheeraz Akram, M. Arfan Jaffar. *Low False-Positive Transfer of Flow-Feature Slow-Rate HTTP Detectors across CIC Benchmarks: A Block-Level Evaluation.* Manuscript under preparation, 2026.

The study trains flow-feature detectors for slow-rate HTTP denial-of-service attacks (Slowloris, slowhttptest, RUDY) on one public benchmark and tests them on others. It reports recall at matched low false-positive rates (0.1%, 1%, 5%) under leakage-controlled block partitions.

## Main findings

| Source → target | FGSAN | MLP |
|---|---|---|
| CICIDS2017 → CSE-CIC-IDS2018 | 96.8% | 96.6% |
| CSE-CIC-IDS2018 → CICIDS2017 | 86.8% | 91.1% |
| CICIDS2017 → CIC-DoS2017 | 13.3% | 20.3% |
| CSE-CIC-IDS2018 → CIC-DoS2017 | 0.01% | 2.0% |

*Slowloris recall at a matched 0.09% false-positive rate, 10 seeds.*

- **Within the corrected CIC releases**, Slowloris detection transfers at about the level of same-dataset block cross-validation.
- **Untrained tools** are detected much less often, both between datasets and inside CIC-DoS2017.
- **On CIC-DoS2017**, transfer stays low under several conditions:
  - near-duplicate-grouped splits
  - an original-release source
  - matched source designs
  - target benign baselines
- **At a 5% false-positive rate** the gap is much smaller.

## Repository layout

```
notebooks/   Kaggle notebooks, one per experiment round (run top to bottom)
src/         Python sources behind the notebooks
             fgsan_base.py  features, FGSAN/MLP models, focal loss, training loop
             round1.py      block partitions, exposure ledger, ablations
             round2.py      10-seed main runs, controls, baselines, bootstrap
             x1_original_release.py   original CICIDS2017 release analyses
             round3.py      matched-FPR analysis, near-duplicate grouping, paired LOTO, exact re-timing
figures/     scripts/ (plotting code) and output/ (PDF, PNG and source CSV per figure)
results/     tables, per-run records (runs.jsonl) and configuration manifests per round
docs/        reproduction guide, table/figure map, maintenance notes
```

## Data

The datasets are not redistributed here. All four are public Kaggle datasets:

| Role | Kaggle dataset | File |
|---|---|---|
| CICIDS2017 (corrected) | `dhoogla/distrinetcicids2017` | `DoS-Wednesday.parquet` |
| CSE-CIC-IDS2018 (corrected) | `dhoogla/distrinetcsecicids2018` | `Dos1-Thursday-15-02-2018.parquet` |
| CIC-DoS2017 | `dhoogla/cicdos2017` | `cicdos2017.parquet` |
| CICIDS2017 (original release) | `mdalamintalukder/cicids2017` | `MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv` |

SHA-256 hashes for every input file are listed in `results/round3/config_manifest.json`.

## Reproducing the results

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In short:

1. Import a notebook into Kaggle.
2. Attach the four datasets above.
3. Select a **GPU T4** accelerator (P100 is not supported by the pinned PyTorch build).
4. Run **Save & Run All**.

The round-3 notebook runs 138 models in about 3 hours. Runs are deterministic, and the round-2 experiment reproduced bit-identically in two independent sessions.

## Mapping to the paper

[`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) lists the result files behind every table and figure in the paper.

## Large files

Two kinds of file are attached to the GitHub release instead of the repository:

- split manifests (row-level partition assignments)
- per-flow score files

All of them can be regenerated deterministically by the notebooks.

## Citation

See [`CITATION.cff`](CITATION.cff). A DOI will be added once the release is archived on Zenodo.

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). The datasets remain under the terms of their original providers.

## Contact

Syed Habib Ullah Shah, su92-phcsw-f24-013@superior.edu.pk, ORCID [0009-0009-4749-8970](https://orcid.org/0009-0009-4749-8970)
