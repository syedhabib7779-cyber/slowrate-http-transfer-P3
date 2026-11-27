# =====================================================================
# PAPER 3 — REVISION CELL, ROUND 2  (responds to referee report, 24 Nov 2026)
# Run AFTER cell 0 (FGSAN-RI helpers).  GPU T4 on.  Resumable.
#
# Inputs (Add Input > Datasets):
#   dhoogla/distrinetcicids2017, dhoogla/distrinetcsecicids2018,
#   dhoogla/cicdos2017  (as before)
#   + ORIGINAL CICIDS2017 CSVs (any Kaggle copy that contains
#     "Wednesday-workingHours.pcap_ISCX.csv") — needed for the extractor
#     control (referee C1/A).  If missing, that experiment is skipped.
#
# Output: /kaggle/working/revision2/  (tables/, figures/, scores/, runs.jsonl)
# Expected time on one T4: ~5-6 h.  QUICK = True -> ~15 min dry run.
#
# Referee comment -> section
#   C1  extractor control ............ X1 (corrected<->original CICIDS2017)
#   C2  native ref matched / LOTO ..... X2
#   C3  seeds x blocks bootstrap ...... B1 (10 seeds, threshold refit inside)
#   C4  paired tests, size-matched null X3, T5
#   C5  matched source designs ........ X4
#   C6  re-timing ..................... (out of scope; text only)
#   C7  attack-side shift ............. G1
#   C8  target-benign baselines ....... X5 (re-standardisation, IF, AE)
#   C9  label sensitivity ............. X6 (attempted drop, low payload, conflicts)
#   C10 blocks / near duplicates ...... X7 (dedup-before-block, audit)
#   C11 controls ...................... X8 (5-fold block CV, flow-random split)
#   C12 threshold-free, prevalence .... every run + K1
# =====================================================================
import os, json, time, glob, math, hashlib, platform, copy
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import sklearn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import ks_2samp, wasserstein_distance

for _n in ("set_seed", "TrainConfig", "make_model", "train_model", "predict_probs",
           "calibrate_threshold_at_fpr", "make_retime_aug", "build_dimensionless",
           "resolve_columns", "_norm", "RAW_NAMES", "DIM_FEATURES", "DIM_GROUPS",
           "n_params", "DEVICE", "SPLIT_SEED"):
    if _n not in globals():
        raise RuntimeError("run cell 0 first — missing " + _n)

QUICK = False
_WORK = WORK if "WORK" in globals() else "/kaggle/working"
OUT = os.path.join(_WORK, "revision3")
for _s in ("", "scores", "tables", "figures", "manifests"):
    os.makedirs(os.path.join(OUT, _s), exist_ok=True)


def _first(patterns):
    for p in patterns:
        h = sorted(glob.glob(p, recursive=True))
        if h:
            return h[0]
    return None


PATHS = {
    "2017": _first(["/kaggle/input/**/distrinetcicids2017/**/DoS-Wednesday.parquet"]),
    "2018": _first(["/kaggle/input/**/distrinetcsecicids2018/**/Dos1-Thursday-15-02-2018.parquet"]),
    "cicdos": _first(["/kaggle/input/**/cicdos2017.parquet"]),
    "2017orig": _first(["/kaggle/input/**/Wednesday-workingHours.pcap_ISCX.csv",
                        "/kaggle/input/**/Wednesday-WorkingHours.pcap_ISCX.csv",
                        "/kaggle/input/**/*ednesday*orking*ours*.csv"]),
}
PATHS.update(globals().get("REV_PATH_OVERRIDE", {}))
HAS_ORIG = bool(PATHS["2017orig"])

C = {
    "seeds10": list(range(1, 11)), "seeds5": [1, 2, 3, 4, 5], "seeds3": [1, 2, 3],
    "fprs": [0.001, 0.01, 0.05], "n_blocks": 20, "split_seed": int(SPLIT_SEED),
    "epochs": 30, "boot": 1000, "n_subset_draws": 15, "subset_sizes": [3, 6, 10],
    "payload_min": 20, "prevalences": [0.001, 0.01, 0.05], "domain_n": 20000,
    "hist_bins": 4000,
}
if QUICK:
    C.update(seeds10=[1, 2], seeds5=[1, 2], seeds3=[1], epochs=2, boot=100,
             n_subset_draws=2, domain_n=3000, hist_bins=500)

CICDOS_SLOW = ("slowloris", "slowheaders", "slowbody2", "slowread", "rudy")
CICDOS_FLOOD = ("ddossim", "hulk", "goldeneye")
SLOW = set(CICDOS_SLOW) | {"slowhttptest"}
FLOOD = set(CICDOS_FLOOD)
G_T, G_V, G_S = (list(DIM_GROUPS[k]) for k in ("timing_shape", "volume_shape", "scale"))
SUBSETS = {"all": list(DIM_FEATURES), "timing": G_T, "volume": G_V, "scale": G_S,
           "no_timing": G_V + G_S, "no_volume": G_T + G_S, "no_scale": G_T + G_V}
SUBSET_IDX = {k: [DIM_FEATURES.index(f) for f in v] for k, v in SUBSETS.items()}
LOGBPS = DIM_FEATURES.index("log_byts_per_s")

print("=" * 66)
print("REVISION 2 — out:", OUT, "| QUICK =", QUICK)
for k, v in PATHS.items():
    print("  {:<9} {}".format(k, v))
assert PATHS["2017"] and PATHS["2018"] and PATHS["cicdos"], "base datasets missing"
if not HAS_ORIG:
    print("  !! original CICIDS2017 CSV not attached -> extractor control X1 skipped")

# ---------------------------------------------------------------------
# DATA — variants keyed by (name, attempted, conflict, order)
# ---------------------------------------------------------------------
BASE = ("benign", "keep_first", "block_then_dedup")


def _tool(rn, kind, attempted):
    if rn in ("benign", "normal"):
        return "benign"
    if "attempted" in rn:
        return "benign" if attempted == "benign" else "_attempted"
    if kind == "cicdos":
        return rn if rn in CICDOS_SLOW + CICDOS_FLOOD else "_other"
    if "slowloris" in rn:
        return "slowloris"
    if "slowhttptest" in rn:
        return "slowhttptest"
    return "_other"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


DS, RAWCACHE = {}, {}


def _read(name):
    if name not in RAWCACHE:
        p = PATHS[name]
        df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, low_memory=False, encoding="latin-1")
        mp, miss = resolve_columns(list(df.columns))
        if [m for m in miss if m != "label"] or "label" not in mp:
            raise RuntimeError("unresolved {}: {}".format(name, miss))
        df = df[df[mp["label"]].astype(str).map(_norm) != "label"].reset_index(drop=True)
        X = df[[mp[f] for f in RAW_NAMES]].apply(pd.to_numeric, errors="coerce")
        X.columns = RAW_NAMES
        RAWCACHE[name] = (X, df[mp["label"]].astype(str).reset_index(drop=True))
        del df
    return RAWCACHE[name]


def load(name, attempted="benign", conflict="keep_first", order="block_then_dedup"):
    key = (name, attempted, conflict, order)
    if key in DS:
        return DS[key]
    t0 = time.time()
    kind = "cicdos" if name == "cicdos" else "cic"
    X, raw = _read(name)
    rn = raw.map(_norm)
    tool = rn.map(lambda r: _tool(r, kind, attempted)).to_numpy()
    aud = pd.DataFrame({"raw_label": raw, "tool": tool}).groupby(["raw_label", "tool"]).size().rename("n_raw")
    keep = np.array([not t.startswith("_") for t in tool])
    A = X.to_numpy(dtype=np.float64)
    ok = keep & np.isfinite(A).all(1) & (A >= 0).all(1)
    Xk, tk, rk = X[ok].reset_index(drop=True), tool[ok], raw[ok].reset_index(drop=True)
    aud = aud.to_frame().join(pd.DataFrame({"raw_label": rk, "tool": tk})
                              .groupby(["raw_label", "tool"]).size().rename("n_after_filter"))
    hk = pd.util.hash_pandas_object(Xk, index=False).to_numpy()
    kd = pd.DataFrame({"h": hk, "t": tk})
    nun = kd.groupby("h")["t"].nunique()
    conf = kd["h"].isin(set(nun.index[nun > 1])).to_numpy()
    n_conf_rows = int(conf.sum())
    if conflict == "drop_all":
        Xk, tk, rk, hk = Xk[~conf].reset_index(drop=True), tk[~conf], rk[~conf].reset_index(drop=True), hk[~conf]
    nb = C["n_blocks"]

    def blocks(tv):
        b = np.empty(len(tv), dtype=object)
        for t in np.unique(tv):
            pos = np.flatnonzero(tv == t)
            bi = (np.arange(len(pos)) * nb) // max(len(pos), 1)
            b[pos] = np.array(["{}#{:02d}".format(t, int(i)) for i in bi], dtype=object)
        return b
    if order.startswith("block_then_dedup"):
        bl = blocks(tk)
        dup = pd.Series(hk).duplicated(keep="first").to_numpy()
        Xk, tk, rk, bl = Xk[~dup].reset_index(drop=True), tk[~dup], rk[~dup].reset_index(drop=True), bl[~dup]
    else:
        dup = pd.Series(hk).duplicated(keep="first").to_numpy()
        Xk, tk, rk = Xk[~dup].reset_index(drop=True), tk[~dup], rk[~dup].reset_index(drop=True)
        bl = blocks(tk)
    aud = aud.join(pd.DataFrame({"raw_label": rk, "tool": tk}).groupby(["raw_label", "tool"]).size()
                   .rename("n_final")).fillna(0).astype(int).reset_index()
    aud.insert(0, "variant", "|".join(key))
    M, _ = build_dimensionless(Xk)
    d = {"key": key, "name": name, "M": M, "tool": tk, "block": bl,
         "fwd_bytes": Xk["fwd_bytes"].to_numpy(), "audit": aud,
         "n_conflict_rows": n_conf_rows}
    _roles(d)
    if order.endswith("_ndgroup"):
        _ndgroup(d)
    d["X_rate"] = Xk["flow_byts_s"].to_numpy()
    DS[key] = d
    print("  [D] {:<40} n={:>9,}  ({:.0f}s)  {}".format("|".join(key), len(tk), time.time() - t0,
                                                     dict(pd.Series(tk).value_counts())))
    return d


def _roles(d):
    rng = np.random.default_rng(C["split_seed"])
    tv, bl = d["tool"], d["block"]
    n = len(tv)
    rs, rt, fold = (np.empty(n, dtype=object) for _ in range(3))
    for t in sorted(np.unique(tv)):
        m = tv == t
        ub = np.array(sorted(set(bl[m])))
        ub = ub[rng.permutation(len(ub))]          # random block order, seed = split_seed
        nt = len(ub)
        n_tr, n_va = int(round(.6 * nt)), int(round(.2 * nt))
        if nt >= 3:
            n_tr, n_va = max(n_tr, 1), max(n_va, 1)
        r = {b: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, b in enumerate(ub)}
        rs[m] = [r[b] for b in bl[m]]
        fmap = {b: i * 5 // nt for i, b in enumerate(ub)}
        fold[m] = [fmap[b] for b in bl[m]]
        if t == "benign":
            ub2 = ub[rng.permutation(nt)]
            r2 = {b: ("cal" if i < nt // 2 else "test") for i, b in enumerate(ub2)}
            rt[m] = [r2[b] for b in bl[m]]
        else:
            rt[m] = "test"
    fr = np.random.default_rng(C["split_seed"] + 7).random(n)
    d["role_src"], d["role_tgt"], d["fold"] = rs, rt, fold.astype(int)
    d["role_flow"] = np.where(fr < .6, "train", np.where(fr < .8, "val", "test")).astype(object)
    if True:
        pd.DataFrame({"row": np.arange(n), "tool": tv, "block": bl, "role_src": rs,
                      "role_tgt": rt, "fold": d["fold"], "role_flow": d["role_flow"]}) \
            .to_parquet(os.path.join(OUT, "manifests", "split_{}.parquet".format("_".join(d["key"]))))


# ---------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------
def split_idx(d, split):
    if split == "block":
        r = d["role_src"]
    elif split == "flow":
        r = d["role_flow"]
    elif split[0] == "cv":
        f = split[1]
        r = np.where(d["fold"] == f, "test", np.where(d["fold"] == (f + 1) % 5, "val", "train")).astype(object)
    else:
        raise ValueError(split)
    return r


def fit_scaler(M):
    M = M.astype(np.float64)
    sd = M.std(0)
    return {"mean": M.mean(0), "scale": np.where(sd < 1e-8, 1.0, sd)}


def zs(sc, M, cols):
    return np.clip((M.astype(np.float64) - sc["mean"]) / sc["scale"], -20, 20).astype(np.float32)[:, cols]


def train_design(ds, role, tools, cap, model, cols, aug, seed, payload_filter=False):
    use = np.isin(ds["tool"], ("benign",) + tuple(tools))
    if payload_filter:
        use &= ~((ds["tool"] != "benign") & (ds["fwd_bytes"] < C["payload_min"]))
    tr = np.flatnonzero(use & (role == "train"))
    va = np.flatnonzero(use & (role == "val"))
    y = (ds["tool"] != "benign").astype(np.int64)
    if cap:
        rng = np.random.default_rng(0)
        pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
        neg = rng.choice(neg, min(len(neg), cap * len(pos)), replace=False)
        tr = rng.permutation(np.concatenate([pos, neg]))
    sc = fit_scaler(ds["M"][tr])
    Xtr, ytr, Xva, yva = zs(sc, ds["M"][tr], cols), y[tr], zs(sc, ds["M"][va], cols), y[va]
    info = {"n_train": int(len(tr)), "n_train_attack": int(ytr.sum()),
            "benign_to_attack": round(float((ytr == 0).sum() / max(ytr.sum(), 1)), 2)}
    set_seed(seed)
    if model in ("fgsan", "mlp"):
        cfg = TrainConfig()
        cfg.epochs = C["epochs"]
        m = make_model(model, cfg, d_in=len(cols))
        a = None
        if aug == "exact" and LOGBPS in cols:
            a = make_exact_aug(cols.index(LOGBPS), float(sc["mean"][LOGBPS]), float(sc["scale"][LOGBPS]))
        elif aug and LOGBPS in cols:
            a = make_retime_aug(idx=[cols.index(LOGBPS)], scaler_scale=sc["scale"][cols])
        m, h = train_model(m, Xtr, ytr, Xva, yva, cfg, augment_fn=a, device=DEVICE, verbose=False)
        info.update(n_params=int(n_params(m)), best_epoch=int(h["best_epoch"]))
        f = lambda X: predict_probs(m, X)
    elif model == "rf":
        m = RandomForestClassifier(300, n_jobs=-1, random_state=seed, min_samples_leaf=2).fit(Xtr, ytr)
        f = lambda X: m.predict_proba(X)[:, 1].astype(np.float32)
    elif model == "logreg":
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        f = lambda X: m.decision_function(X).astype(np.float32)   # margin: no saturation ties
    else:
        raise ValueError(model)
    return f, m, sc, info


# ---------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------
def thr_at(benign_scores, fpr):
    return float(calibrate_threshold_at_fpr(np.zeros(len(benign_scores)), benign_scores,
                                            target_fpr=fpr, warn=False))


def exposure(train_tools, tool):
    if tool == "benign":
        return "benign"
    if tool in train_tools:
        return "trained_tool"
    if tool in FLOOD:
        return "unseen_flood"
    if "slowhttptest" in train_tools and tool in ("slowheaders", "slowbody2", "slowread"):
        return "family_mode_unverified"
    return "unseen_slow"


def groups_for(tools_present, train_tools):
    g = {t: [t] for t in tools_present if t != "benign"}
    tr = [t for t in tools_present if exposure(train_tools, t) == "trained_tool"]
    if tr:
        g["AGG_trained_tool"] = tr
    sl = [t for t in tools_present if t in SLOW]
    if sl:
        g["AGG_slow"] = sl
    fl = [t for t in tools_present if t in FLOOD]
    if fl:
        g["AGG_flood"] = fl
    return g


def eval_set(s, tool, fwd, thr_by, train_tools, label):
    """Rows: per (thr_type, fpr) x group recall/FPR/FP/FN; plus threshold-free per group."""
    rows = []
    ben = tool == "benign"
    nb = int(ben.sum())
    present = sorted(set(tool))
    G = groups_for(present, train_tools)
    for (tt, f), th in thr_by.items():
        fp = int((s[ben] >= th).sum()) if nb else 0
        base = {"eval": label, "thr_type": tt, "fpr_budget": f, "threshold": th,
                "realized_fpr": fp / nb if nb else np.nan, "n_benign": nb, "FP": fp}
        for g, ts in G.items():
            m = np.isin(tool, ts)
            hit = s[m] >= th
            r = {**base, "group": g, "n": int(m.sum()), "recall": float(hit.mean()), "FN": int((~hit).sum()),
                 "exposure": exposure(train_tools, g) if not g.startswith("AGG") else g}
            if len(ts) > 1:
                r["recall_macro"] = float(np.mean([(s[tool == t] >= th).mean() for t in ts]))
            rows.append(r)
            if g == "AGG_trained_tool" and fwd is not None:
                mp = m & (fwd >= C["payload_min"])
                if mp.sum():
                    rows.append({**base, "group": "AGG_trained_tool_payload20", "n": int(mp.sum()),
                                 "recall": float((s[mp] >= th).mean()), "exposure": "trained_tool"})
    if nb:
        for g in ("AGG_trained_tool", "AGG_slow", "AGG_flood"):
            if g not in G:
                continue
            m = np.isin(tool, G[g]) | ben
            yy = (~ben[m]).astype(int)
            if yy.sum() and (yy == 0).sum():
                rows.append({"eval": label, "thr_type": "threshold_free", "group": g, "n": int(yy.sum()),
                             "n_benign": nb, "roc_auc": float(roc_auc_score(yy, s[m])),
                             "pr_auc": float(average_precision_score(yy, s[m])),
                             "pauc_fpr01": float(roc_auc_score(yy, s[m], max_fpr=0.01))})
    return rows


def restd_map(src_ds, src_tr_idx, tgt_ds, tgt_cal_idx):
    """Map target features so target calibration-benign mean/sd match source training-benign."""
    sb = src_ds["M"][src_tr_idx][src_ds["tool"][src_tr_idx] == "benign"].astype(np.float64)
    tb = tgt_ds["M"][tgt_cal_idx].astype(np.float64)
    mu_s, sd_s = sb.mean(0), np.where(sb.std(0) < 1e-8, 1, sb.std(0))
    mu_t, sd_t = tb.mean(0), np.where(tb.std(0) < 1e-8, 1, tb.std(0))
    return lambda M: ((M.astype(np.float64) - mu_t) / sd_t * sd_s + mu_s)


RUNS = os.path.join(OUT, "runs.jsonl")
DONE = {}
if os.path.exists(RUNS):
    for ln in open(RUNS):
        r = json.loads(ln)
        DONE[r["key"]] = r
MODELS = {}


def run(design):
    """design: dict(id, src, split, tools, cap, model, feats, aug, seed, targets, extras, save)."""
    key = "{id}|s{seed}".format(**design)
    if key in DONE:
        return DONE[key]
    t0 = time.time()
    ds = load(*design["src"])
    role = split_idx(ds, design["split"])
    cols = design["feats"] if isinstance(design["feats"], list) else SUBSET_IDX[design["feats"]]
    f, m, sc, info = train_design(ds, role, design["tools"], design["cap"], design["model"], cols,
                                  design["aug"], design["seed"], design.get("payload_filter", False))
    score = lambda M: f(zs(sc, M, cols))
    fprs = C["fprs"]
    rows, save = [], {}
    tt_all = tuple(design["tools"])
    va = np.flatnonzero((role == "val") & (ds["tool"] == "benign"))
    sv = score(ds["M"][va])
    thr_src = {fp: thr_at(sv, fp) for fp in fprs}
    save["srcval_score"], save["srcval_block"] = sv, ds["block"][va]
    # self evaluation: test-role rows of trained tools + benign; all rows of untrained tools
    untrained = ~np.isin(ds["tool"], ("benign",) + tt_all)
    se = np.flatnonzero(((role == "test") & ~untrained) | untrained)
    ss = score(ds["M"][se])
    for r in eval_set(ss, ds["tool"][se], ds["fwd_bytes"][se],
                      {("source_cal", fp): thr_src[fp] for fp in fprs}, tt_all, "self"):
        rows.append({**r, "target": "self"})
    save["self_idx"], save["self_score"] = se, ss
    tr_idx = np.flatnonzero(role == "train")
    for tg in design.get("targets", []):
        dt = load(*tg)
        tname = "|".join(tg)
        cal = np.flatnonzero(dt["role_tgt"] == "cal")
        tst = np.flatnonzero(dt["role_tgt"] == "test")
        s_cal, s_tst = score(dt["M"][cal]), score(dt["M"][tst])
        thr = {("source_cal", fp): thr_src[fp] for fp in fprs}
        thr.update({("target_native", fp): thr_at(s_cal, fp) for fp in fprs})
        for r in eval_set(s_tst, dt["tool"][tst], dt["fwd_bytes"][tst], thr, tt_all, "transfer"):
            rows.append({**r, "target": tname})
        save[tname + "|cal_score"], save[tname + "|cal_block"] = s_cal, dt["block"][cal]
        save[tname + "|tst_idx"], save[tname + "|tst_score"] = tst, s_tst
        if "restd" in design.get("extras", ()):
            mp = restd_map(ds, tr_idx, dt, cal)
            rc, rt_ = score(mp(dt["M"][cal])), score(mp(dt["M"][tst]))
            th2 = {("restd_source_cal", fp): thr_src[fp] for fp in fprs}
            th2.update({("restd_native", fp): thr_at(rc, fp) for fp in fprs})
            for r in eval_set(rt_, dt["tool"][tst], None, th2, tt_all, "restd"):
                rows.append({**r, "target": tname})
        if "matched" in design.get("extras", ()) and tg[0] == "cicdos":
            # identical partition to the CIC-DoS native reference: cal = val-role benign,
            # test = test-role benign + slow tools, floods all rows
            rs_ = dt["role_src"]
            mcal = np.flatnonzero((rs_ == "val") & (dt["tool"] == "benign"))
            mt = np.flatnonzero(((rs_ == "test") & np.isin(dt["tool"], ("benign",) + CICDOS_SLOW))
                                | np.isin(dt["tool"], CICDOS_FLOOD))
            sm = score(dt["M"][mt])
            th3 = {("matched_native", fp): thr_at(score(dt["M"][mcal]), fp) for fp in fprs}
            for r in eval_set(sm, dt["tool"][mt], None, th3, tt_all, "matched"):
                rows.append({**r, "target": tname})
    if design.get("keep_model"):
        MODELS[key] = (f, m, sc, cols, design)
    if not design.get("save"):
        # light storage: attack rows only (enough for paired tests on identical flows)
        slim = {}
        for k, v in save.items():
            if k.endswith("tst_idx") or k == "self_idx":
                pre = k[:-3] if k.endswith("tst_idx") else "self_"
                sk = (k[:-3] + "score") if k.endswith("tst_idx") else "self_score"
                dsx = load(*k.split("|")[:4]) if k.endswith("tst_idx") else ds
                keep = dsx["tool"][v] != "benign"
                slim[k], slim[sk] = v[keep], save[sk][keep]
        save = slim
    np.savez_compressed(os.path.join(OUT, "scores", key.replace("|", "__") + ".npz"),
                        **{k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in save.items()})
    rec = {"key": key, "design": {k: (v if not isinstance(v, tuple) else list(v)) for k, v in design.items()},
           "info": info, "thr_src": thr_src, "sec": round(time.time() - t0, 1), "rows": rows}
    with open(RUNS, "a") as fh:
        fh.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    DONE[key] = rec
    return rec



# =====================================================================
# ROUND 3 — supervisor technical review (26 Nov 2026)
#  M1 matched realised FPR (descriptive ROC) + calibrated operating points,
#     shared block draws across seeds and paired models
#  M2 detection counts / denominators by seed
#  M3 overlap: target flows with / without a rounded match in source training
#  M4 near-duplicate-grouped partitions: per-tool block CV, transfer, native, LOTO
#  M5 LOTO vs native on identical partitions and seeds (paired)
#  M6 exact vs approximate re-timing augmentation
#  M7 quantile mapping at matched realised FPR
#  M8 grouping diagnostics; Flow Bytes/s units / zero-rate share
# Time on one T4: about 3 h.  QUICK = True for a dry run.
# =====================================================================


def sig3(a):
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.floor(np.log10(np.abs(a)))
    e = np.where(np.isfinite(e), e, 0)
    return np.round(a / 10 ** (e - 2)) * 10 ** (e - 2)


def rowhash(M):
    return pd.util.hash_pandas_object(pd.DataFrame(sig3(M)), index=False).to_numpy()


GROUP_LOG = []


def _ndgroup(d):
    """Keep every near-duplicate group (features rounded to 3 s.f.) inside one partition:
    all members take the roles of the group's first member (file order)."""
    h = rowhash(d["M"])
    df = pd.DataFrame({"h": h, "rs": d["role_src"], "rt": d["role_tgt"], "fo": d["fold"], "rf": d["role_flow"]})
    first = df.groupby("h").transform("first")
    for col, src in (("role_src", "rs"), ("role_tgt", "rt"), ("fold", "fo"), ("role_flow", "rf")):
        new = first[src].to_numpy()
        changed = int((new != df[src].to_numpy()).sum())
        GROUP_LOG.append({"variant": "|".join(d["key"]), "role": col, "rows_changed": changed, "n": len(df)})
        d[col] = new.astype(int) if col == "fold" else new.astype(object)
    d["ndhash"] = h


def make_exact_aug(j, mu, sd, log_k=(math.log(0.3), math.log(3.0))):
    """Exact arithmetic re-timing of log1p(Flow Bytes/s): R -> R/k (rate in bytes/s)."""
    lo, hi = log_k

    def aug(x, y, gen):
        u = torch.rand(x.shape[0], device=x.device, generator=gen)
        k = torch.exp(lo + (hi - lo) * u).double()
        out = x.clone()
        z = out[:, j].double() * sd + mu
        R = torch.expm1(z).clamp(min=0)
        out[:, j] = ((torch.log1p(R / k) - mu) / sd).float()
        return out
    return aug


G = "block_then_dedup_ndgroup"
D17, D18, DCD = ("2017",) + BASE, ("2018",) + BASE, ("cicdos",) + BASE
DG17, DG18, DGCD = ("2017", "benign", "keep_first", G), ("2018", "benign", "keep_first", G), ("cicdos", "benign", "keep_first", G)
S10, S5, S3 = C["seeds10"], C["seeds5"], C["seeds3"]
T2 = ("slowloris", "slowhttptest")


def D(id_, src, tools, cap, model, aug, seeds, targets, split="block", save=True, keep=False, feats="all"):
    return [dict(id=id_, src=src, split=split, tools=tuple(tools), cap=cap, model=model, feats=feats, aug=aug,
                 seed=s, targets=targets, extras=(), save=save, keep_model=(keep and s == seeds[0])) for s in seeds]


PLAN = []
PLAN += D("main17_fgsan", D17, T2, None, "fgsan", True, S10, [D18, DCD], keep=True)
PLAN += D("main17_mlp", D17, T2, None, "mlp", False, S10, [D18, DCD])
PLAN += D("main18_fgsan", D18, ("slowloris",), 20, "fgsan", True, S10, [D17, DCD])
PLAN += D("main18_mlp", D18, ("slowloris",), 20, "mlp", False, S10, [D17, DCD])
PLAN += D("fgsan_none17", D17, T2, None, "fgsan", False, S10, [D18, DCD])
PLAN += D("ret_exact17", D17, T2, None, "fgsan", "exact", S10, [D18, DCD])
PLAN += D("ret_exact18", D18, ("slowloris",), 20, "fgsan", "exact", S5, [D17, DCD])
PLAN += D("native_cd", DCD, CICDOS_SLOW, 20, "fgsan", True, S5, [])
for t in CICDOS_SLOW:
    PLAN += D("loto_" + t, DCD, tuple(x for x in CICDOS_SLOW if x != t), 20, "fgsan", True, S3, [])
# near-duplicate-grouped partitions
PLAN += D("gmain17_fgsan", DG17, T2, None, "fgsan", True, S5, [DG18, DGCD])
PLAN += D("gmain17_mlp", DG17, T2, None, "mlp", False, S5, [DG18, DGCD])
PLAN += D("gmain18_fgsan", DG18, ("slowloris",), 20, "fgsan", True, S5, [DG17, DGCD])
PLAN += D("gnative_cd", DGCD, CICDOS_SLOW, 20, "fgsan", True, S5, [])
for t in CICDOS_SLOW:
    PLAN += D("gloto_" + t, DGCD, tuple(x for x in CICDOS_SLOW if x != t), 20, "fgsan", True, S3, [])
for nm, src, tl, cap in (("17", DG17, T2, None), ("18", DG18, ("slowloris",), 20), ("cd", DGCD, CICDOS_SLOW, 20)):
    for fo in range(5 if not QUICK else 2):
        PLAN += D("gcv{}_f{}".format(nm, fo), src, tl, cap, "fgsan", True, S3[:1], [], split=("cv", fo), save=False)
    PLAN += D("gflow" + nm, src, tl, cap, "fgsan", True, S3[:1], [], split="flow", save=False)

todo = [d for d in PLAN if "{id}|s{seed}".format(**d) not in DONE]
print("=" * 66)
print("ROUND 3 PLAN: {} runs, {} to do".format(len(PLAN), len(todo)))
for i, d in enumerate(todo, 1):
    r = run(d)
    print("  [{:>3}/{}] {:<22} s{:<2} {:>6.0f}s".format(i, len(todo), d["id"], d["seed"], r["sec"]))
for d in PLAN:
    k = "{id}|s{seed}".format(**d)
    if d.get("keep_model") and k not in MODELS:
        DONE.pop(k, None)
        open(RUNS, "w").writelines([ln for ln in open(RUNS) if json.loads(ln)["key"] != k])
        run(d)

LONG = pd.DataFrame([{**{"id": r["design"]["id"], "seed": r["design"]["seed"]}, **x}
                     for r in DONE.values() for x in r["rows"]])
LONG.to_csv(os.path.join(OUT, "tables", "all_runs_long.csv"), index=False)
TBL = lambda n: os.path.join(OUT, "tables", n)
SEEDTAB = (LONG[LONG.thr_type != "threshold_free"]
           .groupby(["id", "eval", "target", "thr_type", "fpr_budget", "group"])
           .agg(recall=("recall", "mean"), recall_sd=("recall", "std"), fpr=("realized_fpr", "mean"),
                fpr_sd=("realized_fpr", "std"), FP=("FP", "mean"), FN=("FN", "mean"), n=("n", "first"),
                n_benign=("n_benign", "first"), seeds=("seed", "nunique")).reset_index())
SEEDTAB.to_csv(TBL("seed_table_all.csv"), index=False)
(LONG[LONG.thr_type == "threshold_free"].groupby(["id", "eval", "target", "group"])
 [["roc_auc", "pr_auc", "pauc_fpr01"]].agg(["mean", "std"]).to_csv(TBL("threshold_free_all.csv")))


def npz(design_id, seed):
    fn = os.path.join(OUT, "scores", "{}|s{}".format(design_id, seed).replace("|", "__") + ".npz")
    return np.load(fn, allow_pickle=True) if os.path.exists(fn) else None


# ---------------------------------------------------------------------
# M1 — matched realised FPR and calibrated operating points, shared draws
# Convention: alert if score >= t.  For a target FPR f, the matched threshold is the
# smallest score edge t such that the share of benign test scores >= t is <= f
# (ties are never split, so the achieved FPR can be below f; it is reported).
# ---------------------------------------------------------------------
print("=" * 66)
print("M1 — matched realised FPR (shared block draws)")


def hist_ge(sc, blk, edges, ub):
    pos = np.searchsorted(edges, sc, side="right") - 1
    bi = np.searchsorted(ub, blk)
    H = np.zeros((len(ub), len(edges)), dtype=np.int64)
    np.add.at(H, (bi, pos), 1)
    return np.cumsum(H[:, ::-1], axis=1)[:, ::-1]


def m1(design_ids, target, tools_groups, B):
    dt = load(*target.split("|"))
    tname = target
    seeds = sorted(set.intersection(*[set(r["design"]["seed"] for r in DONE.values() if r["design"]["id"] == i)
                                      for i in design_ids]))
    data = {}
    for i in design_ids:
        for sd in seeds:
            z = npz(i, sd)
            if z is None or tname + "|tst_score" not in z:
                return pd.DataFrame(), pd.DataFrame()
            idx = z[tname + "|tst_idx"]
            data[(i, sd)] = {"s": z[tname + "|tst_score"], "tool": dt["tool"][idx], "blk": dt["block"][idx],
                             "cal": z[tname + "|cal_score"], "calb": z[tname + "|cal_block"]}
    any_ = data[(design_ids[0], seeds[0])]
    ben = any_["tool"] == "benign"
    ub_bt = np.unique(any_["blk"][ben])
    ub_cal = np.unique(any_["calb"])
    tools = sorted(set(any_["tool"][~ben]))
    ub_t = {t: np.unique(any_["blk"][any_["tool"] == t]) for t in tools}
    P = {}
    for k, x in data.items():
        edges = np.r_[np.unique(np.quantile(np.r_[x["s"], x["cal"]], np.linspace(0, 1, C["hist_bins"]))), np.inf]
        b = x["tool"] == "benign"
        P[k] = {"bt": hist_ge(x["s"][b], x["blk"][b], edges, ub_bt),
                "cal": hist_ge(x["cal"], x["calb"], edges, ub_cal),
                "t": {t: hist_ge(x["s"][x["tool"] == t], x["blk"][x["tool"] == t], edges, ub_t[t]) for t in tools}}

    def stats(draw):
        si, bb, cb, tb = draw
        res = {}
        for i in design_ids:
            acc = {}
            for sd in si:
                p = P[(i, seeds[sd])]
                cbt = p["bt"][bb].sum(0)
                ccal = p["cal"][cb].sum(0)
                ct = {t: p["t"][t][tb[t]].sum(0) for t in tools}
                for f in C["fprs"]:
                    jm = int(np.argmax(cbt / cbt[0] <= f))
                    jn = int(np.argmax(ccal / ccal[0] <= f))
                    acc.setdefault(("matched", f, "FPR"), []).append(cbt[jm] / cbt[0])
                    acc.setdefault(("native", f, "FPR"), []).append(cbt[jn] / cbt[0])
                    for g, ts in tools_groups.items():
                        ts = [t for t in ts if t in tools]
                        if not ts:
                            continue
                        n = sum(ct[t][0] for t in ts)
                        acc.setdefault(("matched", f, g), []).append(sum(ct[t][jm] for t in ts) / n)
                        acc.setdefault(("native", f, g), []).append(sum(ct[t][jn] for t in ts) / n)
            for kk, v in acc.items():
                res[(i,) + kk] = float(np.mean(v))
        return res
    full = (np.arange(len(seeds)), np.arange(len(ub_bt)), np.arange(len(ub_cal)),
            {t: np.arange(len(ub_t[t])) for t in tools})
    point = stats(full)
    rng = np.random.default_rng(3)
    reps = []
    for _ in range(B):
        draw = (rng.integers(0, len(seeds), len(seeds)), rng.integers(0, len(ub_bt), len(ub_bt)),
                rng.integers(0, len(ub_cal), len(ub_cal)),
                {t: rng.integers(0, len(ub_t[t]), len(ub_t[t])) for t in tools})
        reps.append(stats(draw))
    rows = []
    for k, v in point.items():
        dist = [r[k] for r in reps if k in r]
        rows.append({"design": k[0], "target": tname, "operating_point": k[1], "fpr_budget": k[2], "group": k[3],
                     "value": v, "ci_lo": np.percentile(dist, 2.5), "ci_hi": np.percentile(dist, 97.5),
                     "seeds": len(seeds)})
    prs = []
    if len(design_ids) == 2:
        a, b = design_ids
        for k, v in point.items():
            if k[0] != a or (b,) + k[1:] not in point:
                continue
            kb = (b,) + k[1:]
            dd = [r[k] - r[kb] for r in reps if k in r and kb in r]
            prs.append({"A": a, "B": b, "target": tname, "operating_point": k[1], "fpr_budget": k[2], "metric": k[3],
                        "A_value": v, "B_value": point[kb], "diff": v - point[kb],
                        "ci_lo": np.percentile(dd, 2.5), "ci_hi": np.percentile(dd, 97.5),
                        "p_boot": float(min(1, 2 * min(np.mean(np.array(dd) <= 0), np.mean(np.array(dd) >= 0))))})
    return pd.DataFrame(rows), pd.DataFrame(prs)


M1, M1P = [], []
GR = {"slowloris": ["slowloris"], "all_slow": list(CICDOS_SLOW) + ["slowhttptest"], "slowhttptest": ["slowhttptest"]}
for pair, tg in ((("main17_fgsan", "main17_mlp"), D18), (("main17_fgsan", "main17_mlp"), DCD),
                 (("main18_fgsan", "main18_mlp"), D17), (("main18_fgsan", "main18_mlp"), DCD),
                 (("ret_exact17", "main17_fgsan"), DCD), (("main17_fgsan", "fgsan_none17"), DCD),
                 (("ret_exact17", "fgsan_none17"), DCD), (("gmain17_mlp", "gmain17_fgsan"), DGCD)):
    a_, b_ = m1(list(pair), "|".join(tg), GR, C["boot"])
    M1.append(a_)
    M1P.append(b_)
M1 = pd.concat(M1, ignore_index=True).drop_duplicates(["design", "target", "operating_point", "fpr_budget", "group"])
M1P = pd.concat(M1P, ignore_index=True)
M1.to_csv(TBL("M1_matched_and_native_shared_ci.csv"), index=False)
M1P.to_csv(TBL("M1_paired_differences.csv"), index=False)
pd.set_option("display.width", 220)
print(M1[(M1.group.isin(["slowloris", "FPR"])) & (M1.fpr_budget == 0.001)].round(4).to_string(index=False))
print(M1P[M1P.metric.isin(["slowloris", "FPR", "all_slow"]) & (M1P.fpr_budget.isin([0.001, 0.01]))].round(4).to_string(index=False))

# ---------------------------------------------------------------------
# M2 — counts and denominators by seed
# ---------------------------------------------------------------------
cnt = LONG[LONG.id.isin(["main17_fgsan", "main17_mlp", "main18_fgsan", "main18_mlp"]) & (LONG["eval"] == "transfer")
           & LONG.group.isin(["slowloris", "slowhttptest", "AGG_slow"]) & (LONG.thr_type != "threshold_free")]
cnt = cnt.assign(detected=(cnt.n - cnt.FN).round().astype("Int64"))
cnt[["id", "seed", "target", "thr_type", "fpr_budget", "group", "n", "detected", "FN", "FP", "n_benign", "threshold"]] \
    .to_csv(TBL("M2_counts_by_seed.csv"), index=False)

# ---------------------------------------------------------------------
# M3 — overlap: target flows with / without a rounded match in source training rows
# ---------------------------------------------------------------------
print("=" * 66)
print("M3 — overlap with source training")
ov = []
for did, src, tgs in (("main17_fgsan", D17, (D18, DCD)), ("main17_mlp", D17, (D18, DCD)),
                      ("main18_fgsan", D18, (D17, DCD))):
    ds = load(*src)
    tr = set(rowhash(ds["M"][ds["role_src"] == "train"]))
    for tg in tgs:
        dt = load(*tg)
        th = rowhash(dt["M"])
        for sd in S10:
            z = npz(did, sd)
            r = DONE.get("{}|s{}".format(did, sd))
            if z is None or r is None:
                continue
            tn = "|".join(tg)
            idx, s = z[tn + "|tst_idx"], z[tn + "|tst_score"]
            match = np.isin(th[idx], list(tr))
            tl = dt["tool"][idx]
            for f in C["fprs"]:
                thr = next(x["threshold"] for x in r["rows"] if x["target"] == tn and x["thr_type"] == "target_native"
                           and x["fpr_budget"] == f)
                for t in sorted(set(tl)):
                    for mname, mm in (("matched", match), ("unmatched", ~match)):
                        sel = (tl == t) & mm
                        ov.append({"design": did, "seed": sd, "target": tg[0], "fpr_budget": f, "tool": t,
                                   "subset": mname, "n": int(sel.sum()),
                                   "rate": float((s[sel] >= thr).mean()) if sel.sum() else np.nan})
OV = pd.DataFrame(ov)
OV.to_csv(TBL("M3_overlap_by_seed.csv"), index=False)
OVS = OV.groupby(["design", "target", "tool", "subset", "fpr_budget"]).agg(n=("n", "first"), rate=("rate", "mean")).reset_index()
OVS.to_csv(TBL("M3_overlap_summary.csv"), index=False)
print(OVS[(OVS.tool.isin(["slowloris", "benign"])) & (OVS.fpr_budget == 0.001)].round(4).to_string(index=False))
xo = []
h17, h18 = rowhash(load(*D17)["M"]), rowhash(load(*D18)["M"])
for nm, a, b, ta, tb in (("2017 in 2018", h17, h18, load(*D17)["tool"], load(*D18)["tool"]),):
    sb = set(b)
    for t in sorted(set(ta)):
        m = ta == t
        xo.append({"pair": nm, "tool": t, "n": int(m.sum()), "rows_with_rounded_match": int(np.isin(a[m], list(sb)).sum())})
pd.DataFrame(xo).to_csv(TBL("M3_cross_corrected_overlap.csv"), index=False)

# ---------------------------------------------------------------------
# M4 — grouped partitions: per-tool CV, flow split, transfer, native
# ---------------------------------------------------------------------
print("=" * 66)
print("M4 — near-duplicate-grouped partitions")
st = SEEDTAB
cvq = st[st.id.str.startswith("gcv") & (st["eval"] == "self") & (st.thr_type == "source_cal")].copy()
cvq["dataset"] = cvq.id.str.extract(r"gcv(\w+)_f")
CV = cvq.groupby(["dataset", "group", "fpr_budget"]).agg(recall=("recall", "mean"), fpr=("fpr", "mean")).reset_index()
CV.to_csv(TBL("M4_grouped_cv_per_tool.csv"), index=False)
print(CV[CV.fpr_budget == 0.001].round(4).to_string(index=False))
GT = st[st.id.isin(["gmain17_fgsan", "gmain17_mlp", "gmain18_fgsan", "gnative_cd", "gflow17", "gflow18", "gflowcd",
                    "main17_fgsan", "main17_mlp", "main18_fgsan", "native_cd"])
        & (st.thr_type.isin(["target_native", "source_cal"]))]
GT.to_csv(TBL("M4_grouped_vs_standard.csv"), index=False)
pd.DataFrame(GROUP_LOG).to_csv(TBL("M8_grouping_changes.csv"), index=False)

# ---------------------------------------------------------------------
# M5 — LOTO vs native on identical partitions and seeds (paired)
# ---------------------------------------------------------------------
print("=" * 66)
print("M5 — LOTO vs native, paired")
m5 = []
for pref, nat, dkey in (("loto_", "native_cd", DCD), ("gloto_", "gnative_cd", DGCD)):
    d = load(*dkey)
    for t in CICDOS_SLOW:
        for sd in S3:
            za, zb = npz(pref + t, sd), npz(nat, sd)
            ra, rb = DONE.get("{}{}|s{}".format(pref, t, sd)), DONE.get("{}|s{}".format(nat, sd))
            if za is None or zb is None:
                continue
            ia, sa = za["self_idx"], za["self_score"]
            ib, sb = zb["self_idx"], zb["self_score"]
            rows_t = np.flatnonzero((d["tool"] == t) & (d["role_src"] == "test"))
            rows_b = np.flatnonzero((d["tool"] == "benign") & (d["role_src"] == "test"))
            ma = pd.Series(sa, index=ia)
            mb = pd.Series(sb, index=ib)
            for f in C["fprs"]:
                tha, thb = ra["thr_src"].get(str(f), ra["thr_src"].get(f)), rb["thr_src"].get(str(f), rb["thr_src"].get(f))
                da, db = ma.loc[rows_t].to_numpy() >= tha, mb.loc[rows_t].to_numpy() >= thb
                fa, fb = (ma.loc[rows_b].to_numpy() >= tha).mean(), (mb.loc[rows_b].to_numpy() >= thb).mean()
                m5.append({"partition": "grouped" if pref.startswith("g") else "standard", "tool": t, "seed": sd,
                           "fpr_budget": f, "n_test": len(rows_t), "loto_recall": da.mean(), "native_recall": db.mean(),
                           "loto_fpr": fa, "native_fpr": fb, "loto_only": int((da & ~db).sum()),
                           "native_only": int((~da & db).sum())})
M5 = pd.DataFrame(m5)
M5.to_csv(TBL("M5_loto_vs_native_by_seed.csv"), index=False)
if len(M5):
    M5S = M5.groupby(["partition", "tool", "fpr_budget"]).agg(
        n_test=("n_test", "first"), loto=("loto_recall", "mean"), native=("native_recall", "mean"),
        loto_fpr=("loto_fpr", "mean"), native_fpr=("native_fpr", "mean"),
        loto_only=("loto_only", "sum"), native_only=("native_only", "sum")).reset_index()
    M5S["diff"] = M5S.loto - M5S.native
    M5S.to_csv(TBL("M5_loto_vs_native_summary.csv"), index=False)
    print(M5S[M5S.fpr_budget == 0.001].round(3).to_string(index=False))

# ---------------------------------------------------------------------
# M6 — exact vs approximate vs no re-timing augmentation
# ---------------------------------------------------------------------
m6 = st[st.id.isin(["main17_fgsan", "ret_exact17", "fgsan_none17", "main18_fgsan", "ret_exact18"])
        & (st["eval"] == "transfer") & (st.thr_type == "target_native")
        & st.group.isin(["slowloris", "AGG_slow", "AGG_trained_tool"])]
m6.to_csv(TBL("M6_retiming_aug.csv"), index=False)
print(m6[m6.group == "slowloris"].pivot_table(index=["id", "target"], columns="fpr_budget", values="recall").round(3).to_string())

# ---------------------------------------------------------------------
# M7 — quantile mapping evaluated at matched realised FPR
# ---------------------------------------------------------------------
m7 = []
for mk, (f, m, sc, cols, des) in MODELS.items():
    d17, dcd = load(*D17), load(*DCD)
    src_b = d17["M"][(d17["role_src"] == "train") & (d17["tool"] == "benign")]
    cal = np.flatnonzero(dcd["role_tgt"] == "cal")
    tst = np.flatnonzero(dcd["role_tgt"] == "test")
    qs = np.linspace(0, 1, 1001)

    def qmap(M):
        M = M.astype(np.float64).copy()
        for j in range(M.shape[1]):
            tq, sq = np.quantile(dcd["M"][cal][:, j], qs), np.quantile(src_b[:, j], qs)
            tq, ui = np.unique(tq, return_index=True)
            M[:, j] = np.interp(M[:, j], tq, sq[ui])
        return M
    tl = dcd["tool"][tst]
    for nm, MM in (("none", dcd["M"][tst]), ("all19_mapped", qmap(dcd["M"][tst]))):
        s_ = f(zs(sc, MM, cols))
        b = np.sort(s_[tl == "benign"])
        for fp in C["fprs"]:
            k = int(np.floor(len(b) * fp))
            th = b[len(b) - k] if k > 0 else np.nextafter(b[-1], np.inf)
            while (s_[tl == "benign"] >= th).mean() > fp:
                th = np.nextafter(th, np.inf)
            m7.append({"model": mk, "mapping": nm, "fpr_budget": fp,
                       "achieved_fpr": float((s_[tl == "benign"] >= th).mean()),
                       "slowloris_recall": float((s_[tl == "slowloris"] >= th).mean()),
                       "slow_recall": float((s_[np.isin(tl, CICDOS_SLOW)] >= th).mean()),
                       "roc_auc_slowloris": float(roc_auc_score(np.r_[np.zeros((tl == "benign").sum()), np.ones((tl == "slowloris").sum())],
                                                                np.r_[s_[tl == "benign"], s_[tl == "slowloris"]]))})
pd.DataFrame(m7).to_csv(TBL("M7_qmap_matched_fpr.csv"), index=False)
print(pd.DataFrame(m7).round(4).to_string(index=False))

# ---------------------------------------------------------------------
# M8 — units / zero-rate share
# ---------------------------------------------------------------------
u = []
for k in (D17, D18, DCD):
    d = load(*k)
    for t in sorted(set(d["tool"])):
        r_ = d["X_rate"][d["tool"] == t]
        u.append({"dataset": k[0], "tool": t, "n": len(r_), "share_zero_rate": float((r_ == 0).mean()),
                  "median_bytes_per_s": float(np.median(r_))})
pd.DataFrame(u).to_csv(TBL("M8_rate_units.csv"), index=False)
json.dump({"C": C, "paths": PATHS, "inputs_sha256": {k: _sha(v) for k, v in PATHS.items() if v},
           "threshold_rule": "alert if score >= t; t = smallest score edge with benign share >= t not above budget; "
                             "ties never split", "scaler": "z-score fitted on the (capped) training sample",
           "retime_exact": "log1p(R/k), R = Flow Bytes/s in bytes per second",
           "ndgroup": "features rounded to 3 significant figures; group takes the roles of its first member in file order",
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__}},
          open(os.path.join(OUT, "config_manifest.json"), "w"), indent=2, default=str)
print("DONE — upload revision3/tables, runs.jsonl and config_manifest.json")
