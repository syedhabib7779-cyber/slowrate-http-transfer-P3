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
# X1-only notebook: ~20 runs, about 25-30 min on one T4.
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
OUT = os.path.join(_WORK, "revision2_x1")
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
    if order == "block_then_dedup":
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
        if aug and LOGBPS in cols:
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
# X1 ONLY — extractor control (referee C1)
# Same packets, two extractors: corrected (modified CICFlowMeter) vs original
# CICIDS2017 Wednesday. Needs the original CSV attached.
# =====================================================================
assert HAS_ORIG, "attach a dataset containing Wednesday-workingHours.pcap_ISCX.csv"
D17, DCD, D18 = ("2017",) + BASE, ("cicdos",) + BASE, ("2018",) + BASE
D17O = ("2017orig",) + BASE
S5 = C["seeds5"]
TOOLS = ("slowloris", "slowhttptest")
PLAN = []
for mdl, aug in (("fgsan", True), ("mlp", False)):
    PLAN += [dict(id="x1_corr17_" + mdl, src=D17, split="block", tools=TOOLS, cap=None, model=mdl, feats="all",
                  aug=aug, seed=s, targets=[D17O, DCD, D18], extras=(), save=False, keep_model=False) for s in S5]
    PLAN += [dict(id="x1_orig17_" + mdl, src=D17O, split="block", tools=TOOLS, cap=None, model=mdl, feats="all",
                  aug=aug, seed=s, targets=[D17, DCD, D18], extras=(), save=False, keep_model=False) for s in S5]
todo = [d for d in PLAN if "{id}|s{seed}".format(**d) not in DONE]
print("X1 PLAN: {} runs, {} to do".format(len(PLAN), len(todo)))
for i, d in enumerate(todo, 1):
    r = run(d)
    print("  [{:>2}/{}] {:<20} s{:<2} {:>5.0f}s".format(i, len(todo), d["id"], d["seed"], r["sec"]))
LONG = pd.DataFrame([{**{"id": r["design"]["id"], "seed": r["design"]["seed"]}, **x}
                     for r in DONE.values() for x in r["rows"]])
LONG.to_csv(os.path.join(OUT, "x1_long.csv"), index=False)
q = LONG[(LONG.thr_type != "threshold_free") & LONG.group.isin(["AGG_trained_tool", "AGG_slow", "slowhttptest", "slowloris"])]
T = (q.groupby(["id", "target", "thr_type", "fpr_budget", "group"])
     .agg(recall=("recall", "mean"), sd=("recall", "std"), fpr=("realized_fpr", "mean"), seeds=("seed", "nunique"))
     .reset_index())
T.to_csv(os.path.join(OUT, "x1_summary.csv"), index=False)
tf = LONG[LONG.thr_type == "threshold_free"].groupby(["id", "target", "group"])[["roc_auc", "pauc_fpr01"]].mean().reset_index()
tf.to_csv(os.path.join(OUT, "x1_threshold_free.csv"), index=False)
pd.concat([d["audit"] for d in DS.values()]).to_csv(os.path.join(OUT, "x1_audit.csv"), index=False)
# benign + Slowloris domain AUC: corrected vs original 2017 (same packets)
dc, do = load(*D17), load(*D17O)
rng = np.random.default_rng(0)
dom = []
for pop in ("benign", "slowloris"):
    ia, ib = np.flatnonzero(dc["tool"] == pop), np.flatnonzero(do["tool"] == pop)
    n = min(len(ia), len(ib), C["domain_n"])
    Xd = np.vstack([dc["M"][rng.choice(ia, n, replace=False)], do["M"][rng.choice(ib, n, replace=False)]])
    yd = np.r_[np.zeros(n), np.ones(n)]
    for nm, cols in (("all19", SUBSET_IDX["all"]), ("timing", SUBSET_IDX["timing"]),
                     ("volume", SUBSET_IDX["volume"]), ("scale", SUBSET_IDX["scale"])):
        auc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), Xd[:, cols], yd,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean()
        dom.append({"population": pop, "features": nm, "n_each": n, "auc_corrected_vs_original": auc})
pd.DataFrame(dom).to_csv(os.path.join(OUT, "x1_domain_auc.csv"), index=False)
pd.set_option("display.width", 220)
print(T[(T.thr_type == "target_native") & T.group.isin(["AGG_trained_tool", "AGG_slow"])]
      .pivot_table(index=["id", "target", "group"], columns="fpr_budget", values="recall").round(3).to_string())
print(pd.DataFrame(dom).round(3).to_string(index=False))
print("DONE — download /kaggle/working/revision2_x1 (small).")
