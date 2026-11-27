# Map from paper tables and figures to result files

Paths are relative to `results/`. Figure source CSVs are in `figures/output/figNN_source.csv`.

## Tables

| Paper item | Content | Source files |
|---|---|---|
| Table 2 | dataset counts | `round1/R1_cleaning_audit.csv`, `round2/tables/audit_all_variants.csv` |
| Table 3 | training exposure | `round1/R2_exposure_ledger.csv` |
| Table 4 | Slowloris recall, native and matched FPR | `round3/tables/M1_matched_and_native_shared_ci.csv`, `round3/tables/seed_table_all.csv`, `round2/tables/threshold_free_all.csv` (pAUC) |
| Table 5 | per-tool recall, LOTO vs native | `round3/tables/seed_table_all.csv`, `round3/tables/M5_loto_vs_native_summary.csv` |
| Table 6 | same-tool references | `round3/tables/M4_grouped_cv_per_tool.csv`, `round3/tables/M4_grouped_vs_standard.csv`, `round2/tables/seed_table_all.csv` |
| Table 7 | matched source designs | `round2/tables/seed_table_all.csv` |
| Table 8 | original-release analyses | `x1_original_release/x1_summary.csv`, `x1_domain_auc.csv` |
| Table 9 | target benign baselines | `round2/tables/seed_table_all.csv`, `round2/tables/X5_oneclass_summary.csv`, `round3/tables/M7_qmap_matched_fpr.csv` |
| Table 10 | matched-FPR paired contrasts | `round3/tables/M1_paired_differences.csv`, `round3/tables/M1_holm_32_contrasts.csv` |
| Table 11 | exploratory ablations | `round2/tables/T5_ablation_seedsd_fpr.csv`, `round2/tables/T5_ablation_threshold_free.csv`, `round2/tables/T5_paired_contrasts.csv` |
| Table 12 | label, partition, near-duplicate sensitivity | `round2/tables/seed_table_all.csv`, `round2/tables/X7_near_duplicate_audit.csv`, `round3/tables/M3_overlap_summary.csv`, `round3/tables/M8_grouping_changes.csv` |
| Table 13 | error analysis | `round3/tables/M2_counts_by_seed.csv`, `round3/tables/M3_overlap_summary.csv`, `round3/tables/M8_rate_units.csv` |

## Figures

| Paper item | Source |
|---|---|
| Figures 1, 2, 3 | drawn by `figures/scripts/diagrams.py` and `arch.py` (no data) |
| Figure 4 | `fig04_source.csv` (round 3 M1) |
| Figure 5 | `fig05_source.csv` (round 2) |
| Figure 6 | `fig06_source.csv` (round 3 M5) |
| Figure 7 | `fig07_source.csv` (round 3 M4) |
| Figure 8 | `fig08_source.csv` (X1) |
| Figure 9 | `fig09_source.csv` (round 2 T5) |
| Figure 10 | `fig10_source.csv` (round 1 scores) |
| Figure 11 | `fig11_source.csv` (round 3 M1) |
| Figure 12 | `fig12_source.csv` (round 2 G1) |

## Round-3 analysis tables

| File | Content |
|---|---|
| `M1_*` | matched and native operating points with shared bootstrap draws, and paired differences |
| `M2` | counts and denominators by seed |
| `M3` | overlap with source training rows |
| `M4` | grouped partitions |
| `M5` | LOTO vs native, paired |
| `M6` | re-timing variants |
| `M7` | quantile mapping at matched FPR |
| `M8` | grouping changes and rate units |
