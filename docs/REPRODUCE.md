# Reproduction guide

All experiments run on Kaggle notebooks with an NVIDIA T4 GPU.

## 1. Set up a notebook

1. On Kaggle, choose **Create > New Notebook > File > Import Notebook** and upload one notebook from `notebooks/`.
2. Choose **Add Input** and attach the four datasets:
   - `dhoogla/distrinetcicids2017`
   - `dhoogla/distrinetcsecicids2018`
   - `dhoogla/cicdos2017`
   - `mdalamintalukder/cicids2017` (needed only for `02b_original_release_x1.ipynb`)
3. Under **Settings > Accelerator**, choose **GPU T4 x1**. Do not use P100: the pinned PyTorch build (2.11, CUDA 13.0) does not support it.
4. Choose **Save Version > Save & Run All (Commit)**. The run continues after the browser is closed.

## 2. Notebooks and outputs

| Notebook | Content | Runs | Output folder |
|---|---|---|---|
| `01_round1_block_partitions.ipynb` | block partitions, exposure ledger, first ablations | 53 | `/kaggle/working/revision` |
| `02_round2_main_controls_baselines.ipynb` | 10-seed main runs, matched designs, controls, baselines, bootstrap | 212 | `/kaggle/working/revision2` |
| `02b_original_release_x1.ipynb` | original CICIDS2017 release analyses | 20 | `/kaggle/working/revision2_x1` |
| `03_round3_matched_fpr_grouped_splits.ipynb` | matched-FPR analysis, near-duplicate grouping, paired LOTO, exact re-timing | 138 (about 3 h on a T4) | `/kaggle/working/revision3` |

Each notebook has two cells:

- **Cell 0** holds the shared feature, model and training code (`src/fgsan_base.py`).
- **Cell 1** holds the round-specific experiment (`src/round*.py`).

Runs are resumable through `runs.jsonl`: if a session stops, re-running skips the runs that already finished.

## 3. Downloading results

The `scores/` folder is large. To download only tables and records, attach the finished notebook's output to a new notebook (**Add Input > Your Work**) and run:

```python
import glob, os, zipfile
root = glob.glob('/kaggle/input/**/revision3', recursive=True)[0]
with zipfile.ZipFile('/kaggle/working/r3_tables.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(root + '/**/*', recursive=True):
        if os.path.isfile(p) and '/scores/' not in p:
            z.write(p, os.path.relpath(p, root))
```

## 4. Regenerating figures

```bash
python figures/scripts/diagrams.py figures/output            # Figures 1 and 3, graphical abstract
python figures/scripts/arch.py figures/output                # Figure 2 (FGSAN architecture)
python figures/scripts/r3figs.py results/round3/tables figures/output   # Figures 4, 6, 7, 11
```

Figures 5 and 8 to 10 and 12 come from round-2 and X1 outputs, using `figures/scripts/figs.py` and `resfigs.py`.

## 5. Determinism

- Splits use a fixed permutation seed (42).
- Model seeds are listed in each `config_manifest.json`.
- Input files are identified by SHA-256 hash.
- The round-2 experiment reproduced bit-identically in two independent sessions, and the round-3 main configurations reproduce the round-2 values exactly.
