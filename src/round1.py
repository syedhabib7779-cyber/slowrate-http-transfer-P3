# =====================================================================
# PAPER 3 — REVISION CELL  (responds to supervisor review, 23 Nov 2026)
# "Within-Dataset Success, Cross-Dataset Collapse"
#
# HOW TO RUN (Kaggle, GPU T4 on):
#   1. Run the big cell (cell 0) and CELL A1 as before.
#   2. Attach the same three inputs: dhoogla/distrinetcicids2017,
#      dhoogla/distrinetcsecicids2018, dhoogla/cicdos2017.
#   3. Paste THIS whole file into one new cell and run it.
#
# It is RESUMABLE: every finished training run is written to
#   /kaggle/working/revision/runs.jsonl
# and skipped on re-run.  If the session dies, re-run cell 0, A1, then
# this cell and it continues where it stopped.  Click
# "Save Version -> Quick Save" at the end so /kaggle/working persists.
#
# Expected time on one T4: ~1.5-2.5 h for the full plan (PLAN below).
# Set QUICK = True for a ~10 min dry run (1 seed, 3 epochs).
#
# Review point -> section map
#   #1 exposure / 28.2% weighting ..... R1 audit, R2 exposure ledger, R7
#   #2 matched FPR, disjoint cal ...... R2 roles, R4 eval, R7, fig1
#   #3 extractor ...................... (no code possible without pcaps;
#                                        R6 domain AUC per group informs it)
#   #4 detector ablations, re-timing .. R3 arms, R5 invariance
#   #5 capture-level uncertainty ...... R2 time blocks, R4/R7 block bootstrap
#   #6 labels, score distributions .... R1 cleaning/conflicts, attempted=drop
#                                        runs, R8 distributions + misses
#   #7 auditable record ............... manifests, config.json, source CSVs
# =====================================================================

import os, json, time, hashlib, glob, math, platform, copy
import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.inspection import permutation_importance

for _n in ("set_seed", "TrainConfig", "make_model", "train_model", "predict_probs",
           "calibrate_threshold_at_fpr", "make_retime_aug", "build_dimensionless",
           "retime", "resolve_columns", "_norm", "RAW_NAMES", "DIM_FEATURES",
           "DIM_GROUPS", "n_params", "DEVICE", "SPLIT_SEED"):
    if _n not in globals():
        raise RuntimeError("run cell 0 first — missing " + _n)

# ---------------------------------------------------------------------
# R0 — configuration
# ---------------------------------------------------------------------
QUICK = False

_WORK = WORK if "WORK" in globals() else "/kaggle/working"
REV = os.path.join(_WORK, "revision")
for _s in ("", "scores", "ckpt", "figures", "tables", "manifests"):
    os.makedirs(os.path.join(REV, _s), exist_ok=True)

BASE = "/kaggle/input/datasets/dhoogla"


def _first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        if hits:
            return hits[0]
    return None


PATHS = {
    "2017": globals().get("P2017") or _first([
        BASE + "/distrinetcicids2017/DoS-Wednesday.parquet",
        "/kaggle/input/**/distrinetcicids2017/**/DoS-Wednesday.parquet"]),
    "2018": globals().get("P2018") or _first([
        BASE + "/distrinetcsecicids2018/Dos1-Thursday-15-02-2018.parquet",
        "/kaggle/input/**/distrinetcsecicids2018/**/Dos1-Thursday-15-02-2018.parquet"]),
    "cicdos": _first(["/kaggle/input/**/cicdos2017.parquet"]),
}
PATHS.update(globals().get("REV_PATH_OVERRIDE", {}))

RCFG = {
    "seeds_main": [1, 2, 3, 4, 5],
    "seeds_abl": [1, 2, 3],
    "fprs": [0.001, 0.01, 0.05],
    "n_blocks": 20,                 # contiguous time blocks per tool label
    "src_split": [0.6, 0.2, 0.2],   # train / val / test, by BLOCK
    "tgt_cal_frac": 0.5,            # target benign blocks used for calibration
    "train_cap": {"2017": None, "2018": 20, "cicdos": 20},  # benign:attack cap
    "boot": 2000,
    "prevalences": [0.001, 0.01, 0.05],
    "domain_n": 20000,
    "epochs": 30,
    "retime_k": [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    "split_seed": int(SPLIT_SEED),
    "save_score_seeds": [1, 2, 3, 4, 5],
}
if QUICK:
    RCFG.update(seeds_main=[1], seeds_abl=[1], epochs=3, boot=200,
                save_score_seeds=[1], domain_n=4000)

SOURCE_TOOLS = {"2017": ("slowloris", "slowhttptest"),
                "2018": ("slowloris",),
                "cicdos": ("slowloris", "slowheaders", "slowbody2", "slowread", "rudy")}
TARGETS = {"2017": ["2018", "cicdos"], "2018": ["2017", "cicdos"], "cicdos": []}
CICDOS_SLOW = ("slowloris", "slowheaders", "slowbody2", "slowread", "rudy")
CICDOS_FLOOD = ("ddossim", "hulk", "goldeneye")
SLOW_TOOLS = set(CICDOS_SLOW) | {"slowhttptest"}
FLOOD_TOOLS = set(CICDOS_FLOOD)

# Exposure of each TARGET tool given a SOURCE, with the evidence string that
# goes into the paper's Table 3.  "trained_tool" is only assigned when the
# ledger (R2) also shows n_train > 0 for that label.
EXPOSURE_RULE = {
    ("2017", "slowloris"): ("trained_tool", "Slowloris label present in 2017 training split"),
    ("2017", "slowheaders"): ("family_mode_unverified",
                              "2017 'DoS Slowhttptest' trained; slowhttptest mode used by CIC not documented"),
    ("2017", "slowbody2"): ("family_mode_unverified",
                            "2017 'DoS Slowhttptest' trained; slowhttptest mode used by CIC not documented"),
    ("2017", "slowread"): ("family_mode_unverified",
                           "2017 'DoS Slowhttptest' trained; slowhttptest mode used by CIC not documented"),
    ("2017", "rudy"): ("unseen_slow", "RUDY tool absent from 2017 labels"),
    ("2018", "slowloris"): ("trained_tool", "Slowloris label present in 2018 training split"),
    ("2018", "slowhttptest"): ("unseen_slow", "no slowhttptest flows in 2018 Thursday-15-02"),
}


def exposure(src, tool):
    if tool == "benign":
        return "benign", ""
    if tool in SOURCE_TOOLS.get(src, ()):
        return "trained_tool", "tool label present in source training split"
    if src == "cicdos":
        return ("trained_tool" if tool in SOURCE_TOOLS["cicdos"] else "unseen_flood"), "native"
    if tool in FLOOD_TOOLS or tool in ("hulk", "goldeneye", "ddossim"):
        return "unseen_flood", "flood labels filtered out before training (R1)"
    return EXPOSURE_RULE.get((src, tool), ("unseen_slow", "tool absent from source labels"))


ARMS = {
    "fgsan_retime_all": dict(model="fgsan", feats="all", aug=True),
    "fgsan_none_all": dict(model="fgsan", feats="all", aug=False),
    "mlp_retime_all": dict(model="mlp", feats="all", aug=True),
    "mlp_none_all": dict(model="mlp", feats="all", aug=False),
    "mlp_none_timing": dict(model="mlp", feats="timing", aug=False),
    "mlp_none_volume": dict(model="mlp", feats="volume", aug=False),
    "mlp_none_scale": dict(model="mlp", feats="scale", aug=False),
    "mlp_none_no_timing": dict(model="mlp", feats="no_timing", aug=False),
    "mlp_none_no_volume": dict(model="mlp", feats="no_volume", aug=False),
    "mlp_none_no_scale": dict(model="mlp", feats="no_scale", aug=False),
    "logreg_all": dict(model="logreg", feats="all", aug=False),
    "rf_all": dict(model="rf", feats="all", aug=False),
}
MAIN = "fgsan_retime_all"

_SM, _SA = RCFG["seeds_main"], RCFG["seeds_abl"]
PLAN = [
    # (source, arm, seeds, attempted-policy)
    ("2017", MAIN, _SM, "benign"),
    ("2018", MAIN, _SM, "benign"),
    *[("2017", a, _SA, "benign") for a in ARMS if a not in (MAIN, "logreg_all")],
    ("2017", "logreg_all", _SA[:1], "benign"),
    ("2017", MAIN, _SA, "drop"),
    ("2018", MAIN, _SA, "drop"),
    ("cicdos", MAIN, _SA, "benign"),          # independent-target native reference
    ("cicdos", "mlp_none_all", _SA, "benign"),
]

G_T = list(DIM_GROUPS["timing_shape"])
G_V = list(DIM_GROUPS["volume_shape"])
G_S = list(DIM_GROUPS["scale"])
SUBSETS = {"all": list(DIM_FEATURES), "timing": G_T, "volume": G_V, "scale": G_S,
           "no_timing": G_V + G_S, "no_volume": G_T + G_S, "no_scale": G_T + G_V}
SUBSET_IDX = {k: [DIM_FEATURES.index(f) for f in v] for k, v in SUBSETS.items()}

print("=" * 66)
print("REVISION CELL — output dir:", REV, "| QUICK =", QUICK)
for k, v in PATHS.items():
    print("  {:<7} {}".format(k, v))
assert all(PATHS.values()), "an input dataset is missing (see paths above)"

# ---------------------------------------------------------------------
# R1 — loading with a full cleaning audit, label conflicts and time blocks
# ---------------------------------------------------------------------


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _tool_lab(raw_norm, kind, attempted):
    if raw_norm in ("benign", "normal"):
        return "benign"
    if "attempted" in raw_norm:
        return "benign" if attempted == "benign" else "_attempted"
    if kind == "cicdos":
        return raw_norm if raw_norm in CICDOS_SLOW + CICDOS_FLOOD else "_other"
    if "slowloris" in raw_norm:
        return "slowloris"
    if "slowhttptest" in raw_norm:
        return "slowhttptest"
    return "_other"


DS = {}


def load_ds(name, attempted="benign", keep_raw=True):
    key = (name, attempted)
    if key in DS:
        return DS[key]
    kind = "cicdos" if name == "cicdos" else "cic"
    path = PATHS[name]
    t0 = time.time()
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, low_memory=False)
    mp, miss = resolve_columns(list(df.columns))
    if [m for m in miss if m != "label"] or "label" not in mp:
        raise RuntimeError("unresolved columns in {}: {}".format(path, miss))
    raw = df[mp["label"]].astype(str)
    df = df[raw.map(_norm) != "label"]
    raw = df[mp["label"]].astype(str).reset_index(drop=True)
    df = df.reset_index(drop=True)

    # ordering for time blocks: timestamp if present and parseable, else file row order
    order_src = "file_row_order"
    order = np.arange(len(df))
    if "timestamp" in mp:
        ts = pd.to_datetime(df[mp["timestamp"]], errors="coerce", dayfirst=True, format="mixed")
        if ts.notna().mean() > 0.95:
            order = np.argsort(ts.fillna(ts.min()).to_numpy(), kind="stable")
            order_src = "timestamp"
    df, raw = df.iloc[order].reset_index(drop=True), raw.iloc[order].reset_index(drop=True)

    rn = raw.map(_norm)
    tool = rn.map(lambda r: _tool_lab(r, kind, attempted))
    audit = pd.DataFrame({"raw_label": raw, "tool": tool})
    aud = audit.groupby(["raw_label", "tool"]).size().rename("n_raw").to_frame()

    keep = ~tool.str.startswith("_")
    df, raw, tool = df[keep], raw[keep], tool[keep]
    X = df[[mp[f] for f in RAW_NAMES]].apply(pd.to_numeric, errors="coerce")
    X.columns = RAW_NAMES
    A = X.to_numpy(dtype=np.float64)
    ok = np.isfinite(A).all(1) & (A >= 0).all(1)
    X = X[ok].reset_index(drop=True)
    raw = raw[ok].reset_index(drop=True)
    tool = tool[ok].reset_index(drop=True)
    aud["n_after_finite_nonneg"] = pd.DataFrame({"raw_label": raw, "tool": tool}) \
        .groupby(["raw_label", "tool"]).size()

    # time blocks: per tool label, contiguous chunks in (timestamp | row) order.
    # Assigned BEFORE de-duplication, as the review asks.
    nb = RCFG["n_blocks"]
    block = np.empty(len(tool), dtype=object)
    tv = tool.to_numpy()
    for t in np.unique(tv):
        pos = np.flatnonzero(tv == t)
        b = (np.arange(len(pos)) * nb) // max(len(pos), 1)
        block[pos] = np.array(["{}#{:02d}".format(t, int(i)) for i in b], dtype=object)

    # duplicate feature vectors and label conflicts (before dedup)
    hk = pd.util.hash_pandas_object(X, index=False).to_numpy()
    kd = pd.DataFrame({"h": hk, "tool": tv})
    nun = kd.groupby("h")["tool"].nunique()
    conflict_keys = set(nun.index[nun > 1])
    conf_mask = kd["h"].isin(conflict_keys).to_numpy()
    conflicts = {
        "n_conflicting_vectors": int(len(conflict_keys)),
        "n_rows_in_conflicting_vectors": int(conf_mask.sum()),
        "rows_by_tool": {k: int(v) for k, v in
                         pd.Series(tv[conf_mask]).value_counts().items()},
        "policy": "keep first occurrence (same as original pipeline)",
    }
    dup = pd.Series(hk).duplicated(keep="first").to_numpy()
    X = X[~dup].reset_index(drop=True)
    raw = raw[~dup].reset_index(drop=True)
    tv, block = tv[~dup], block[~dup]
    aud["n_after_dedup"] = pd.DataFrame({"raw_label": raw, "tool": tv}) \
        .groupby(["raw_label", "tool"]).size()
    aud = aud.fillna(0).astype(int).reset_index()
    aud.insert(0, "dataset", name)
    aud.insert(1, "attempted_policy", attempted)

    M, feats = build_dimensionless(X)
    assert feats == list(DIM_FEATURES)
    d = {"name": name, "attempted": attempted, "path": path, "X": X if keep_raw else None,
         "M": M, "tool": tv, "block": block, "order_src": order_src,
         "audit": aud, "conflicts": conflicts}
    _assign_roles(d)
    DS[key] = d
    print("  [R1] {:<7} att={:<6} clean {:>9,}  order={}  conflicts={} vectors  ({:.0f}s)".format(
        name, attempted, len(tv), order_src, conflicts["n_conflicting_vectors"], time.time() - t0))
    print("        tools:", dict(pd.Series(tv).value_counts()))
    return d


# ---------------------------------------------------------------------
# R2 — block-level roles + exposure ledger + manifests
# ---------------------------------------------------------------------


def _assign_roles(d):
    rng = np.random.default_rng(RCFG["split_seed"])
    tv, bl = d["tool"], d["block"]
    role_src = np.empty(len(tv), dtype=object)
    role_tgt = np.empty(len(tv), dtype=object)
    f_tr, f_va, _ = RCFG["src_split"]
    for t in sorted(np.unique(tv)):
        m = tv == t
        ub = np.array(sorted(set(bl[m])))
        ub = ub[rng.permutation(len(ub))]
        n_tr = int(round(f_tr * len(ub)))
        n_va = int(round(f_va * len(ub)))
        if len(ub) >= 3:
            n_tr, n_va = max(n_tr, 1), max(n_va, 1)
        r = {b: "train" for b in ub[:n_tr]}
        r.update({b: "val" for b in ub[n_tr:n_tr + n_va]})
        r.update({b: "test" for b in ub[n_tr + n_va:]})
        role_src[m] = [r[b] for b in bl[m]]
        if t == "benign":
            ub2 = ub[rng.permutation(len(ub))]
            n_cal = int(round(RCFG["tgt_cal_frac"] * len(ub2)))
            r2 = {b: ("cal" if i < n_cal else "test") for i, b in enumerate(ub2)}
            role_tgt[m] = [r2[b] for b in bl[m]]
        else:
            role_tgt[m] = "test"
    d["role_src"], d["role_tgt"] = role_src, role_tgt
    pd.DataFrame({"row": np.arange(len(tv)), "tool": tv, "block": bl,
                  "role_as_source": role_src, "role_as_target": role_tgt}) \
        .to_parquet(os.path.join(REV, "manifests",
                                 "split_{}_{}.parquet".format(d["name"], d["attempted"])))


def exposure_ledger(src, attempted):
    s = load_ds(src, attempted)
    rows = []
    for t in sorted(np.unique(s["tool"])):
        m = s["tool"] == t
        r = s["role_src"][m]
        rows.append({"source": src, "attempted": attempted, "dataset": src, "tool": t,
                     "used_in_training": t == "benign" or t in SOURCE_TOOLS[src],
                     "n_train": int((r == "train").sum()), "n_val": int((r == "val").sum()),
                     "n_src_test": int((r == "test").sum()),
                     "n_blocks": int(len(set(s["block"][m])))})
    for tg in TARGETS[src]:
        dt = load_ds(tg, attempted if tg != "cicdos" else "benign")
        for t in sorted(np.unique(dt["tool"])):
            m = dt["tool"] == t
            r = dt["role_tgt"][m]
            st, ev = exposure(src, t)
            if st == "trained_tool":
                ntr = next((x["n_train"] for x in rows if x["dataset"] == src and x["tool"] == t), 0)
                if ntr == 0:
                    st, ev = "unseen_slow", "label present but n_train = 0"
            rows.append({"source": src, "attempted": attempted, "dataset": tg, "tool": t,
                         "exposure": st, "evidence": ev,
                         "n_tgt_cal": int((r == "cal").sum()), "n_tgt_test": int((r == "test").sum()),
                         "n_blocks": int(len(set(dt["block"][m])))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# R3 — training one arm/seed
# ---------------------------------------------------------------------
SCALERS = {}


def scaler_for(src, attempted):
    k = (src, attempted)
    if k not in SCALERS:
        s = load_ds(src, attempted)
        M = s["M"][s["role_src"] == "train"].astype(np.float64)
        sd = M.std(0)
        SCALERS[k] = {"mean": M.mean(0), "scale": np.where(sd < 1e-8, 1.0, sd)}
    return SCALERS[k]


def scaled(sc, M, cols):
    out = (M.astype(np.float64) - sc["mean"]) / sc["scale"]
    return np.clip(out, -20, 20).astype(np.float32)[:, cols]


def train_arm(src, arm, seed, attempted):
    a = ARMS[arm]
    s = load_ds(src, attempted)
    sc = scaler_for(src, attempted)
    cols = SUBSET_IDX[a["feats"]]
    atk_tools = SOURCE_TOOLS[src]
    use = np.isin(s["tool"], ("benign",) + atk_tools)
    tr = np.flatnonzero(use & (s["role_src"] == "train"))
    va = np.flatnonzero(use & (s["role_src"] == "val"))
    y_all = (s["tool"] != "benign").astype(np.int64)
    cap = RCFG["train_cap"][src]
    if cap:
        rng = np.random.default_rng(0)
        pos, neg = tr[y_all[tr] == 1], tr[y_all[tr] == 0]
        neg = rng.choice(neg, min(len(neg), cap * len(pos)), replace=False)
        tr = rng.permutation(np.concatenate([pos, neg]))
    Xtr, ytr = scaled(sc, s["M"][tr], cols), y_all[tr]
    Xva, yva = scaled(sc, s["M"][va], cols), y_all[va]
    info = {"n_train": int(len(tr)), "n_train_attack": int(ytr.sum()),
            "n_val": int(len(va)), "n_val_attack": int(yva.sum()), "features": a["feats"]}
    set_seed(seed)
    if a["model"] in ("fgsan", "mlp"):
        cfg = TrainConfig()
        cfg.epochs = RCFG["epochs"]
        m = make_model(a["model"], cfg, d_in=len(cols))
        aug = None
        if a["aug"]:
            ridx = [cols.index(DIM_FEATURES.index("log_byts_per_s"))] \
                if DIM_FEATURES.index("log_byts_per_s") in cols else []
            aug = make_retime_aug(idx=ridx, scaler_scale=sc["scale"][cols]) if ridx else None
        m, hist = train_model(m, Xtr, ytr, Xva, yva, cfg, augment_fn=aug,
                              device=DEVICE, verbose=False)
        info.update(n_params=int(n_params(m)), best_epoch=int(hist["best_epoch"]),
                    epochs_run=int(hist["epochs_run"]))
        scorer = lambda X: predict_probs(m, X)
        model = m
    elif a["model"] == "rf":
        m = RandomForestClassifier(300, n_jobs=-1, random_state=seed,
                                   min_samples_leaf=2).fit(Xtr, ytr)
        scorer = lambda X: m.predict_proba(X)[:, 1].astype(np.float32)
        model = m
    elif a["model"] == "logreg":
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        scorer = lambda X: m.predict_proba(X)[:, 1].astype(np.float32)
        model = m
    else:
        raise ValueError(a["model"])
    return scorer, model, info, sc, cols


# ---------------------------------------------------------------------
# R4 — evaluation: transferred vs target-native thresholds (disjoint cal)
# ---------------------------------------------------------------------


def _thr(scores_benign, fpr):
    return float(calibrate_threshold_at_fpr(np.zeros(len(scores_benign)), scores_benign,
                                            target_fpr=fpr, warn=False))


def _rates(s, tool, thr):
    out = {}
    for t in np.unique(tool):
        m = tool == t
        out[t] = {"n": int(m.sum()), "hit": int((s[m] >= thr).sum())}
    return out


def _agg(per, src, which):
    tools = [t for t in per if t != "benign"]
    if which == "slow":
        tools = [t for t in tools if t in SLOW_TOOLS]
    elif which == "flood":
        tools = [t for t in tools if t in FLOOD_TOOLS]
    elif which == "trained_tool":
        tools = [t for t in tools if exposure(src, t)[0] == "trained_tool"]
    if not tools:
        return None, None, 0
    n = sum(per[t]["n"] for t in tools)
    h = sum(per[t]["hit"] for t in tools)
    macro = float(np.mean([per[t]["hit"] / per[t]["n"] for t in tools]))
    return h / n, macro, n


def eval_block(src, s, tool, thr_by):
    """thr_by: {(thr_type, fpr): threshold}. Returns long rows."""
    rows = []
    for (tt, fpr), thr in thr_by.items():
        per = _rates(s, tool, thr)
        bn = per.get("benign", {"n": 0, "hit": 0})
        base = {"thr_type": tt, "fpr_budget": fpr, "threshold": thr,
                "realized_fpr": bn["hit"] / bn["n"] if bn["n"] else np.nan, "n_benign": bn["n"]}
        for t, v in per.items():
            if t == "benign":
                continue
            rows.append({**base, "tool": t, "exposure": exposure(src, t)[0],
                         "n": v["n"], "recall": v["hit"] / v["n"]})
        for which in ("trained_tool", "slow", "flood"):
            fw, mac, n_ = _agg(per, src, which)
            if fw is not None:
                rows.append({**base, "tool": "AGG_" + which, "exposure": which,
                             "n": n_, "recall": fw, "recall_macro": mac})
    return rows


def _key(src, arm, seed, att):
    return "{}|{}|s{}|att={}".format(src, arm, seed, att)


RUNS_PATH = os.path.join(REV, "runs.jsonl")


def load_runs():
    out = {}
    if os.path.exists(RUNS_PATH):
        with open(RUNS_PATH) as f:
            for ln in f:
                r = json.loads(ln)
                out[r["key"]] = r
    return out


def run_one(src, arm, seed, att):
    key = _key(src, arm, seed, att)
    t0 = time.time()
    scorer, model, info, sc, cols = train_arm(src, arm, seed, att)
    s = load_ds(src, att)
    fprs = RCFG["fprs"]
    use = np.isin(s["tool"], ("benign",) + SOURCE_TOOLS[src] +
                  (CICDOS_FLOOD if src == "cicdos" else ()))
    va = np.flatnonzero((s["role_src"] == "val") & (s["tool"] == "benign"))
    sv = scorer(scaled(sc, s["M"][va], cols))
    thr_src = {f: _thr(sv, f) for f in fprs}

    rows, saved = [], {}
    te = np.flatnonzero(use & (s["role_src"] == "test"))
    st = scorer(scaled(sc, s["M"][te], cols))
    for r in eval_block(src, st, s["tool"][te], {("source_cal", f): thr_src[f] for f in fprs}):
        rows.append({**r, "target": src + "_selftest"})
    saved["selftest"] = (te, st)

    for tg in TARGETS[src]:
        dt = load_ds(tg, att if tg != "cicdos" else "benign")
        cal = np.flatnonzero(dt["role_tgt"] == "cal")
        tst = np.flatnonzero(dt["role_tgt"] == "test")
        sc_cal = scorer(scaled(sc, dt["M"][cal], cols))
        thr_nat = {f: _thr(sc_cal, f) for f in fprs}
        s_t = scorer(scaled(sc, dt["M"][tst], cols))
        thr_by = {("source_cal", f): thr_src[f] for f in fprs}
        thr_by.update({("target_native", f): thr_nat[f] for f in fprs})
        for r in eval_block(src, s_t, dt["tool"][tst], thr_by):
            rows.append({**r, "target": tg})
        saved[tg] = (tst, s_t)

    if seed in RCFG["save_score_seeds"] and arm in (MAIN, "fgsan_none_all"):
        np.savez_compressed(os.path.join(REV, "scores", key.replace("|", "__") + ".npz"),
                            **{k + "_idx": v[0] for k, v in saved.items()},
                            **{k + "_score": v[1] for k, v in saved.items()})
        if isinstance(model, torch.nn.Module):
            torch.save(model.state_dict(),
                       os.path.join(REV, "ckpt", key.replace("|", "__") + ".pt"))

    rec = {"key": key, "source": src, "arm": arm, "seed": seed, "attempted": att,
           "info": info, "thr_src": thr_src, "seconds": round(time.time() - t0, 1),
           "rows": rows}
    with open(RUNS_PATH, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    return rec


# ---------------------------------------------------------------------
# EXECUTE PLAN
# ---------------------------------------------------------------------
print("=" * 66)
print("R1/R2 — loading, audit, splits")
for nm in ("2017", "2018", "cicdos"):
    load_ds(nm, "benign")

ledgers = [exposure_ledger("2017", "benign"), exposure_ledger("2018", "benign"),
           exposure_ledger("cicdos", "benign")]

DONE = load_runs()
n_todo = sum(1 for (s_, a_, ss, at) in PLAN for sd in ss if _key(s_, a_, sd, at) not in DONE)
print("=" * 66)
print("R3/R4 — training plan: {} runs to do, {} already done".format(n_todo, len(DONE)))
i = 0
for (src, arm, seeds, att) in PLAN:
    if att == "drop":
        load_ds(src, "drop", keep_raw=False)
        for tg in TARGETS[src]:
            if tg != "cicdos":
                load_ds(tg, "drop", keep_raw=False)
        if not any(l["attempted"].eq("drop").any() and l["source"].eq(src).any() for l in ledgers):
            ledgers.append(exposure_ledger(src, "drop"))
    for sd in seeds:
        k = _key(src, arm, sd, att)
        if k in DONE:
            continue
        i += 1
        rec = run_one(src, arm, sd, att)
        DONE[k] = rec
        print("  [{:>3}/{}] {:<45} {:>6.0f}s".format(i, n_todo, k, rec["seconds"]))

LEDGER_DF = pd.concat(ledgers, ignore_index=True)
LEDGER_DF.to_csv(os.path.join(REV, "tables", "R2_exposure_ledger.csv"), index=False)
AUDIT_DF = pd.concat([d["audit"] for d in DS.values()], ignore_index=True)
AUDIT_DF.to_csv(os.path.join(REV, "tables", "R1_cleaning_audit.csv"), index=False)
with open(os.path.join(REV, "tables", "R1_label_conflicts.json"), "w") as f:
    json.dump({"{}|{}".format(*k): v["conflicts"] for k, v in DS.items()}, f, indent=2)

# ---------------------------------------------------------------------
# R5 — re-timing invariance of the scores (main arm vs no-augmentation)
# ---------------------------------------------------------------------
print("=" * 66)
print("R5 — re-timing invariance")
inv_rows = []
for arm in (MAIN, "fgsan_none_all"):
    seed = RCFG["seeds_abl"][0]
    ck = os.path.join(REV, "ckpt", _key("2017", arm, seed, "benign").replace("|", "__") + ".pt")
    if not os.path.exists(ck):
        print("  skip (no checkpoint):", ck)
        continue
    cfg = TrainConfig()
    m = make_model("fgsan", cfg, d_in=len(DIM_FEATURES)).to(DEVICE)
    m.load_state_dict(torch.load(ck, map_location=DEVICE))
    sc = scaler_for("2017", "benign")
    thr1 = DONE[_key("2017", arm, seed, "benign")]["thr_src"]
    thr1 = thr1.get("0.01", thr1.get(0.01))
    for nm, tools in (("2017", ("slowloris", "slowhttptest")), ("cicdos", CICDOS_SLOW)):
        d = DS[(nm, "benign")]
        role = d["role_src"] if nm == "2017" else d["role_tgt"]
        idx = np.flatnonzero(np.isin(d["tool"], tools) & (role == "test"))
        Xr = d["X"].iloc[idx]
        base = predict_probs(m, scaled(sc, build_dimensionless(Xr)[0], SUBSET_IDX["all"]))
        for k in RCFG["retime_k"]:
            sk = predict_probs(m, scaled(sc, build_dimensionless(retime(Xr, k))[0], SUBSET_IDX["all"]))
            inv_rows.append({"arm": arm, "data": nm, "k": k, "n": len(idx),
                             "median_abs_dscore": float(np.median(np.abs(sk - base))),
                             "p95_abs_dscore": float(np.quantile(np.abs(sk - base), 0.95)),
                             "detect_rate_at_src1pct": float((sk >= thr1).mean()),
                             "retention_vs_k1": float((sk >= thr1).mean() / max((base >= thr1).mean(), 1e-12))})
INV_DF = pd.DataFrame(inv_rows)
INV_DF.to_csv(os.path.join(REV, "tables", "R5_retiming_invariance.csv"), index=False)
if len(INV_DF):
    print(INV_DF.pivot_table(index=["arm", "data"], columns="k",
                             values="detect_rate_at_src1pct").round(3).to_string())

# ---------------------------------------------------------------------
# R6 — benign domain separability on the CORRECTED data (random samples)
# ---------------------------------------------------------------------
print("=" * 66)
print("R6 — domain AUC (corrected data, random benign samples)")
dom_rows, imp_rows = [], []
rng = np.random.default_rng(0)
DSUB = {"all19": SUBSET_IDX["all"],
        "minus_2_dimensional": [i for i, f in enumerate(DIM_FEATURES)
                                if f not in ("log_byts_per_s", "fwd_len_over_mtu")],
        "timing_only": SUBSET_IDX["timing"], "volume_only": SUBSET_IDX["volume"],
        "scale_only": SUBSET_IDX["scale"]}
for a_, b_ in (("2017", "2018"), ("2017", "cicdos"), ("2018", "cicdos")):
    A_ = DS[(a_, "benign")]
    B_ = DS[(b_, "benign")]
    ia = rng.choice(np.flatnonzero(A_["tool"] == "benign"),
                    min(RCFG["domain_n"], int((A_["tool"] == "benign").sum())), replace=False)
    ib = rng.choice(np.flatnonzero(B_["tool"] == "benign"),
                    min(RCFG["domain_n"], int((B_["tool"] == "benign").sum())), replace=False)
    Xd = np.vstack([A_["M"][ia], B_["M"][ib]])
    yd = np.r_[np.zeros(len(ia)), np.ones(len(ib))]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for nm, cols in DSUB.items():
        auc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0),
                              Xd[:, cols], yd, cv=cv, scoring="roc_auc")
        dom_rows.append({"pair": a_ + "_vs_" + b_, "features": nm,
                         "auc_mean": auc.mean(), "auc_sd": auc.std(), "n_each": len(ia)})
    Xa, Xb, ya, yb = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)
    rf = RandomForestClassifier(200, n_jobs=-1, random_state=0).fit(Xa, ya)
    pi = permutation_importance(rf, Xb, yb, scoring="roc_auc", n_repeats=5,
                                random_state=0, n_jobs=-1)
    for j, f in enumerate(DIM_FEATURES):
        imp_rows.append({"pair": a_ + "_vs_" + b_, "feature": f,
                         "group": next(g for g, v in DIM_GROUPS.items() if f in v),
                         "perm_auc_drop": pi.importances_mean[j],
                         "perm_sd": pi.importances_std[j], "impurity": rf.feature_importances_[j]})
DOM_DF = pd.DataFrame(dom_rows)
IMP_DF = pd.DataFrame(imp_rows)
DOM_DF.to_csv(os.path.join(REV, "tables", "R6_domain_auc.csv"), index=False)
IMP_DF.to_csv(os.path.join(REV, "tables", "R6_domain_importance.csv"), index=False)
print(DOM_DF.pivot_table(index="features", columns="pair", values="auc_mean").round(3).to_string())

# ---------------------------------------------------------------------
# R7 — summary tables: seed mean/sd + block-bootstrap CI of seed-averaged recall
# ---------------------------------------------------------------------
print("=" * 66)
print("R7 — summary")
long = []
for r in DONE.values():
    for row in r["rows"]:
        long.append({"source": r["source"], "arm": r["arm"], "seed": r["seed"],
                     "attempted": r["attempted"], **row})
LONG = pd.DataFrame(long)
LONG.to_csv(os.path.join(REV, "tables", "R7_all_runs_long.csv"), index=False)


def _boot_ci(hit_frac, tool, block, tools, B, rng, macro=False):
    """Stratified cluster bootstrap: resample blocks within each tool."""
    per = []
    for t in tools:
        m = tool == t
        ub, inv = np.unique(block[m], return_inverse=True)
        num = np.bincount(inv, weights=hit_frac[m])
        den = np.bincount(inv).astype(float)
        per.append((num, den))
    G = min(len(p[0]) for p in per)
    reps = np.empty(B)
    for b in range(B):
        nums, dens, rates = 0.0, 0.0, []
        for num, den in per:
            j = rng.integers(0, len(num), len(num))
            nums += num[j].sum()
            dens += den[j].sum()
            rates.append(num[j].sum() / den[j].sum())
        reps[b] = np.mean(rates) if macro else nums / dens
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), int(G)


def ci_table(src, att="benign", arm=MAIN):
    """Seed-averaged recall with block-bootstrap 95% CI, from saved per-flow scores."""
    out = []
    recs = [r for r in DONE.values() if r["source"] == src and r["arm"] == arm
            and r["attempted"] == att]
    if not recs:
        return pd.DataFrame()
    brng = np.random.default_rng(1)
    for tg in TARGETS[src] + ["selftest"]:
        hits = {}
        tool = block = None
        for r in recs:
            fn = os.path.join(REV, "scores", r["key"].replace("|", "__") + ".npz")
            if not os.path.exists(fn):
                continue
            z = np.load(fn, allow_pickle=True)
            if tg + "_idx" not in z:
                continue
            idx, s = z[tg + "_idx"], z[tg + "_score"]
            d = DS[(src if tg == "selftest" else tg,
                    att if tg not in ("cicdos",) else "benign")]
            tool, block = d["tool"][idx], d["block"][idx]
            rows = [x for x in r["rows"] if x["target"] == (src + "_selftest" if tg == "selftest" else tg)]
            for (tt, f) in {(x["thr_type"], x["fpr_budget"]) for x in rows}:
                thr = next(x["threshold"] for x in rows if x["thr_type"] == tt and x["fpr_budget"] == f)
                hits.setdefault((tt, f), []).append((s >= thr).astype(float))
        for (tt, f), hl in hits.items():
            hf = np.mean(hl, 0)
            ben = tool == "benign"
            lo_f, hi_f, gb = _boot_ci(hf[ben], tool[ben], block[ben], ["benign"], RCFG["boot"], brng)
            atk_tools = sorted(set(tool[~ben]))
            groups = {t: [t] for t in atk_tools}
            tr = [t for t in atk_tools if exposure(src, t)[0] == "trained_tool"]
            if tr:
                groups["AGG_trained_tool"] = tr
            sl = [t for t in atk_tools if t in SLOW_TOOLS]
            if sl:
                groups["AGG_slow"] = sl
            fl = [t for t in atk_tools if t in FLOOD_TOOLS]
            if fl:
                groups["AGG_flood"] = fl
            for g, ts in groups.items():
                m = np.isin(tool, ts)
                lo, hi, G = _boot_ci(hf[m], tool[m], block[m], ts, RCFG["boot"], brng)
                row = {"source": src, "target": tg, "thr_type": tt, "fpr_budget": f, "group": g,
                       "n_flows": int(m.sum()), "min_blocks_per_tool": G, "n_seeds": len(hl),
                       "recall_seedavg": float(hf[m].mean()), "ci_lo": lo, "ci_hi": hi,
                       "realized_fpr_seedavg": float(hf[ben].mean()),
                       "fpr_ci_lo": lo_f, "fpr_ci_hi": hi_f,
                       "few_groups_flag": G < 10}
                if len(ts) > 1:
                    row["recall_macro_seedavg"] = float(np.mean([hf[tool == t].mean() for t in ts]))
                    mlo, mhi, _ = _boot_ci(hf[m], tool[m], block[m], ts, RCFG["boot"], brng, macro=True)
                    row["macro_ci_lo"], row["macro_ci_hi"] = mlo, mhi
                out.append(row)
    return pd.DataFrame(out)


CI = pd.concat([ci_table("2017"), ci_table("2018"), ci_table("cicdos")], ignore_index=True)
CI.to_csv(os.path.join(REV, "tables", "R7_main_ci.csv"), index=False)

# seed-level main table (mean ± sd across seeds), plus alert burden
main = LONG[(LONG.arm == MAIN) & (LONG.attempted == "benign")]
SEEDTAB = (main.groupby(["source", "target", "thr_type", "fpr_budget", "tool", "exposure"])
           .agg(recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
                fpr_mean=("realized_fpr", "mean"), fpr_sd=("realized_fpr", "std"),
                n=("n", "first"), seeds=("seed", "nunique")).reset_index())
SEEDTAB.to_csv(os.path.join(REV, "tables", "R7_main_seed_table.csv"), index=False)

burden = []
for _, r in SEEDTAB[SEEDTAB.tool.isin(["AGG_trained_tool", "AGG_slow"])].iterrows():
    for p in RCFG["prevalences"]:
        tp, fp = r.recall_mean * p, r.fpr_mean * (1 - p)
        burden.append({**r[["source", "target", "thr_type", "fpr_budget", "tool"]].to_dict(),
                       "prevalence": p, "alerts_per_1M_flows": 1e6 * (tp + fp),
                       "true_alerts_per_1M": 1e6 * tp,
                       "precision": tp / (tp + fp) if tp + fp > 0 else np.nan})
BURDEN = pd.DataFrame(burden)
BURDEN.to_csv(os.path.join(REV, "tables", "R7_alert_burden.csv"), index=False)

# ablation table (seed means)
abl = LONG[(LONG.source == "2017") & (LONG.attempted == "benign")]
ABL = (abl[abl.tool.isin(["AGG_trained_tool", "AGG_slow", "AGG_flood"])]
       .groupby(["arm", "target", "thr_type", "fpr_budget", "tool"])
       .agg(recall=("recall", "mean"), sd=("recall", "std"), fpr=("realized_fpr", "mean"),
            seeds=("seed", "nunique")).reset_index())
ABL.to_csv(os.path.join(REV, "tables", "R7_ablation.csv"), index=False)
abl_tool = (abl[(abl.target == "cicdos") & (abl.thr_type == "target_native")
                & ~abl.tool.str.startswith("AGG")]
            .groupby(["arm", "fpr_budget", "tool"])["recall"].mean().unstack("tool"))
abl_tool.to_csv(os.path.join(REV, "tables", "R7_ablation_cicdos_per_tool.csv"))

# attempted-relabel sensitivity
att = LONG[(LONG.arm == MAIN) & LONG.source.isin(["2017", "2018"])
           & LONG.tool.isin(["AGG_trained_tool"]) & LONG.target.isin(["2017", "2018"])]
ATT = (att.groupby(["source", "target", "attempted", "thr_type", "fpr_budget"])
       .agg(recall=("recall", "mean"), fpr=("realized_fpr", "mean"), seeds=("seed", "nunique"))
       .reset_index())
ATT.to_csv(os.path.join(REV, "tables", "R7_attempted_sensitivity.csv"), index=False)

# ---------------------------------------------------------------------
# R8 — score distributions (model scores, not probabilities) + repeated misses
# ---------------------------------------------------------------------
print("=" * 66)
print("R8 — score distributions and repeated misses")
QS = [0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
dist_rows, per_flow_for_fig = [], {}
for src in ("2017", "2018"):
    for tg in TARGETS[src]:
        r1 = DONE.get(_key(src, MAIN, RCFG["seeds_main"][0], "benign"))
        if r1 is None:
            continue
        z = np.load(os.path.join(REV, "scores", r1["key"].replace("|", "__") + ".npz"))
        idx, s = z[tg + "_idx"], z[tg + "_score"]
        tool = DS[(tg, "benign")]["tool"][idx]
        per_flow_for_fig[(src, tg)] = (s, tool)
        thr_nat = {x["fpr_budget"]: x["threshold"] for x in r1["rows"]
                   if x["target"] == tg and x["thr_type"] == "target_native"}
        ben_s = s[tool == "benign"]
        for t in sorted(set(tool)):
            st = s[tool == t]
            row = {"source": src, "target": tg, "tool": t, "n": len(st),
                   **{"q{:02d}".format(int(q * 100)): float(np.quantile(st, q)) for q in QS},
                   "mean": float(st.mean())}
            for f, th in thr_nat.items():
                row["frac_ge_native_{:g}".format(f)] = float((st >= th).mean())
            if t != "benign":
                from scipy.stats import ks_2samp, mannwhitneyu
                row["ks_vs_benign"] = float(ks_2samp(st, ben_s).statistic)
                row["auc_vs_benign"] = float(mannwhitneyu(st, ben_s).statistic / (len(st) * len(ben_s)))
            dist_rows.append(row)
DIST = pd.DataFrame(dist_rows)
DIST.to_csv(os.path.join(REV, "tables", "R8_score_distributions.csv"), index=False)

# repeated misses, forward direction at the transferred 0.1% threshold
miss_sets, raw_cols = [], ["duration", "fwd_pkts", "bwd_pkts", "fwd_bytes", "flow_iat_mean",
                           "idle_mean", "active_mean"]
for sd in RCFG["seeds_main"]:
    r = DONE.get(_key("2017", MAIN, sd, "benign"))
    if r is None:
        continue
    fn = os.path.join(REV, "scores", r["key"].replace("|", "__") + ".npz")
    if not os.path.exists(fn):
        continue
    z = np.load(fn)
    idx, s = z["2018_idx"], z["2018_score"]
    tool = DS[("2018", "benign")]["tool"][idx]
    thr = r["thr_src"].get("0.001", r["thr_src"].get(0.001))
    miss_sets.append(set(idx[(tool != "benign") & (s < thr)].tolist()))
MISS = {}
if miss_sets:
    inter, union = set.intersection(*miss_sets), set.union(*miss_sets)
    d18 = DS[("2018", "benign")]
    atk_all = set(np.flatnonzero(d18["tool"] != "benign").tolist())
    caught = np.array(sorted(atk_all - union))
    always = np.array(sorted(inter))
    MISS = {"per_seed_missed": [len(m) for m in miss_sets], "always_missed": len(inter),
            "ever_missed": len(union), "n_attack": len(atk_all),
            "always_missed_blocks": int(len(set(d18["block"][always]))) if len(always) else 0}
    if len(always):
        X18 = d18["X"]
        MISS["raw_median_always_missed"] = X18.iloc[always][raw_cols].median().to_dict()
        MISS["raw_median_caught"] = X18.iloc[caught][raw_cols].median().to_dict()
        MISS["dimless_median_always_missed"] = dict(zip(DIM_FEATURES, np.median(d18["M"][always], 0).tolist()))
        MISS["dimless_median_caught"] = dict(zip(DIM_FEATURES, np.median(d18["M"][caught], 0).tolist()))
with open(os.path.join(REV, "tables", "R8_repeated_misses.json"), "w") as f:
    json.dump(MISS, f, indent=2, default=float)
print("  repeated misses:", {k: v for k, v in MISS.items() if not isinstance(v, dict)})

# ---------------------------------------------------------------------
# R9 — figures (each with its source CSV) + config manifest
# ---------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(REV, "figures")
C_NAT, C_SRC = "#1f4e79", "#c0504d"
EXP_COL = {"trained_tool": "#1f4e79", "family_mode_unverified": "#5a8fc7",
           "unseen_slow": "#9dc3e6", "unseen_flood": "#c0504d"}

# Fig 1 — matched-FPR comparison
f1 = CI[CI.group.isin(["AGG_trained_tool"]) & (CI.target != "selftest")].copy()
f1["direction"] = f1.source + "→" + f1.target
f1.to_csv(os.path.join(FIG, "fig1_matched_fpr_source.csv"), index=False)
if len(f1):
    dirs = list(dict.fromkeys(f1.direction))
    fig, axes = plt.subplots(1, len(dirs), figsize=(3.4 * len(dirs), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, dname in zip(axes, dirs):
        for tt, col, ls in (("target_native", C_NAT, "-"), ("source_cal", C_SRC, "--")):
            q = f1[(f1.direction == dname) & (f1.thr_type == tt)].sort_values("fpr_budget")
            if not len(q):
                continue
            x = q.fpr_budget * 100
            ax.errorbar(x, q.recall_seedavg, yerr=[q.recall_seedavg - q.ci_lo, q.ci_hi - q.recall_seedavg],
                        color=col, ls=ls, marker="o", capsize=3,
                        label="target-native" if tt == "target_native" else "transferred (source-cal)")
            if tt == "source_cal":
                for xi, yi, rf in zip(x, q.recall_seedavg, q.realized_fpr_seedavg):
                    ax.annotate("FPR {:.2%}".format(rf), (xi, yi), fontsize=7, color=col,
                                xytext=(3, -10), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 5])
        ax.set_xticklabels(["0.1", "1", "5"])
        ax.set_xlabel("FPR budget (%)")
        ax.set_title(dname, fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Recall, trained tool (seed-avg, 95% block CI)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_matched_fpr.png"), dpi=300)
    plt.close(fig)

# Fig 5 — per-tool CIC-DoS recall, target-native budgets, with CIs, coloured by exposure
f5 = CI[(CI.source == "2017") & (CI.target == "cicdos") & (CI.thr_type == "target_native")
        & ~CI.group.str.startswith("AGG")].copy()
f5["exposure"] = f5.group.map(lambda t: exposure("2017", t)[0])
f5.to_csv(os.path.join(FIG, "fig5_per_tool_source.csv"), index=False)
if len(f5):
    order = [t for t in CICDOS_SLOW + CICDOS_FLOOD if t in set(f5.group)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.26
    for i, fpr in enumerate(RCFG["fprs"]):
        q = f5[f5.fpr_budget == fpr].set_index("group").reindex(order)
        x = np.arange(len(order)) + (i - 1) * w
        ax.bar(x, q.recall_seedavg, w, color=[EXP_COL[e] for e in q.exposure],
               alpha=0.35 + 0.3 * i, edgecolor="k", lw=.4, label="FPR {:g}%".format(fpr * 100))
        ax.errorbar(x, q.recall_seedavg, yerr=[q.recall_seedavg - q.ci_lo, q.ci_hi - q.recall_seedavg],
                    fmt="none", ecolor="k", capsize=2, lw=.8)
    ax.set_xticks(np.arange(len(order)))
    _short = {"trained_tool": "trained tool", "family_mode_unverified": "family;\nmode unverified",
              "unseen_slow": "unseen slow", "unseen_flood": "unseen flood"}
    ax.set_xticklabels(["{}\n({})".format(t, _short[exposure("2017", t)[0]]) for t in order],
                       fontsize=7)
    ax.set_ylabel("Recall on CIC-DoS2017 test (seed-avg)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_per_tool_ci.png"), dpi=300)
    plt.close(fig)

# Fig 4 — full score distributions (box plots, log scale) on CIC-DoS
if ("2017", "cicdos") in per_flow_for_fig:
    s, tool = per_flow_for_fig[("2017", "cicdos")]
    order = ["benign"] + [t for t in CICDOS_SLOW + CICDOS_FLOOD if t in set(tool)]
    data = [np.clip(s[tool == t], 1e-5, 1) for t in order]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bp = ax.boxplot(data, whis=(1, 99), showfliers=False, patch_artist=True)
    for patch, t in zip(bp["boxes"], order):
        patch.set_facecolor("#dddddd" if t == "benign" else EXP_COL[exposure("2017", t)[0]])
        patch.set_alpha(.7)
    r1 = DONE[_key("2017", MAIN, RCFG["seeds_main"][0], "benign")]
    for x in r1["rows"]:
        if x["target"] == "cicdos" and x["thr_type"] == "target_native" and x["tool"] == "AGG_slow":
            ax.axhline(max(x["threshold"], 1e-5), ls=":", lw=.8, color="k")
            ax.text(len(order) + .45, max(x["threshold"], 1e-5),
                    "native {:g}%".format(x["fpr_budget"] * 100), fontsize=7, va="center")
    ax.set_yscale("log")
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, fontsize=8)
    ax.set_ylabel("Model score (whiskers 1st–99th pct)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_score_boxplots.png"), dpi=300)
    plt.close(fig)
    DIST[(DIST.source == "2017") & (DIST.target == "cicdos")].to_csv(
        os.path.join(FIG, "fig4_score_source.csv"), index=False)

# config manifest (review point 7)
cfg = TrainConfig()
manifest = {
    "revision_config": RCFG, "plan": [(a, b, list(c), d) for a, b, c, d in PLAN],
    "arms": ARMS, "feature_subsets": SUBSETS,
    "train_config": {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")},
    "retime_aug": {"sensitive_features": ["log_byts_per_s"], "log_uniform_k": [0.3, 3.0],
                   "applied_to_fraction_of_batch": cfg.aug_prob},
    "n_params": {k: int(n_params(make_model(k, cfg, d_in=len(DIM_FEATURES))))
                 for k in ("fgsan", "mlp")},
    "scaler": "z-score fitted on source TRAIN blocks only; clip ±20",
    "threshold_rule": "calibrate_threshold_at_fpr on benign scores only; source_cal from "
                      "source VAL benign; target_native from target CAL benign blocks "
                      "(disjoint from target TEST blocks)",
    "inputs": {k: {"path": v, "bytes": os.path.getsize(v), "sha256": _sha256(v)}
               for k, v in PATHS.items()},
    "row_order_for_blocks": {"{}|{}".format(*k): d["order_src"] for k, d in DS.items()},
    "versions": {"python": platform.python_version(), "torch": torch.__version__,
                 "numpy": np.__version__, "pandas": pd.__version__,
                 "sklearn": sklearn.__version__,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
}
with open(os.path.join(REV, "config_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2, default=str)

# ---------------------------------------------------------------------
# PRINTED SUMMARY
# ---------------------------------------------------------------------
pd.set_option("display.width", 200)
print("=" * 66)
print("EXPOSURE LEDGER (review #1)")
print(LEDGER_DF[LEDGER_DF.attempted == "benign"].to_string(index=False))
print("\nMAIN — trained-tool recall, seed-avg [95% block CI], realized FPR (review #2, #5)")
show = CI[CI.group.isin(["AGG_trained_tool", "AGG_slow"])][
    ["source", "target", "group", "thr_type", "fpr_budget", "recall_seedavg", "ci_lo", "ci_hi",
     "recall_macro_seedavg", "realized_fpr_seedavg", "min_blocks_per_tool", "n_seeds"]]
print(show.round(4).to_string(index=False))
print("\nABLATION — CIC-DoS slow-rate recall @ target-native, seed means (review #4)")
print(ABL[(ABL.target == "cicdos") & (ABL.thr_type == "target_native") & (ABL.tool == "AGG_slow")]
      .pivot_table(index="arm", columns="fpr_budget", values="recall").round(3).to_string())
print("\nATTEMPTED sensitivity (review #6)")
print(ATT.round(4).to_string(index=False))
print("\nAll outputs in", REV, "— zip and download:  !cd /kaggle/working && zip -qr revision.zip revision")
print(">>> Save Version -> Quick Save <<<")
