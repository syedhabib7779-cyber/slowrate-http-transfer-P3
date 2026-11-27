# Maintaining this repository

## Day-to-day workflow

```bash
git pull                          # start from the latest version
git checkout -b update-<topic>    # one branch per change, e.g. update-round4
# edit files, add new results
git add -A
git commit -m "Add round-4 tables"
git push -u origin update-<topic> # then open a pull request on GitHub and merge it
```

Small fixes to the README or docs can be committed directly to `main`.

## Adding a new experiment round

1. Add the notebook as `notebooks/NN_<short_name>.ipynb`.
2. Add its source as `src/<name>.py`.
3. Copy the round's `tables/`, `runs.jsonl` and `config_manifest.json` into `results/<round>/`. Do not copy `scores/` or `ckpt/`.
4. Update `docs/RESULTS_MAP.md` and `CHANGELOG.md`.

## Releases and DOI

1. Sign in to https://zenodo.org with GitHub and switch this repository on under **GitHub > Repositories**. Do this once.
2. On GitHub, open **Releases > Draft a new release** and create a tag such as `v1.0.0`.
3. Attach the large assets (split manifests, score archives) to the release.
4. Publish. Zenodo archives the release and issues a DOI.
5. Copy the DOI into `CITATION.cff`, `README.md` and Section 8 and the Data availability statement of the manuscript.

Make a new release, for example `v1.1.0`, whenever the manuscript is revised. Reviewers can then see exactly which code produced which version.

## Rules

- Never commit datasets, Kaggle API keys (`kaggle.json`) or other credentials.
- Keep every file under 50 MB. GitHub rejects files above 100 MB.
- Do not edit result tables by hand. Regenerate them from the notebooks.
