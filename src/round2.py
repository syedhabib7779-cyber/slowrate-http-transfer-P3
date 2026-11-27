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
OUT = os.path.join(_WORK, "revision2")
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


# ---------------------------------------------------------------------
# PLAN
# ---------------------------------------------------------------------
D17, D18, DCD = ("2017",) + BASE, ("2018",) + BASE, ("cicdos",) + BASE
D17O = ("2017orig",) + BASE
T17 = [D18, DCD] + ([D17O] if HAS_ORIG else []) + [("cicdos", "benign", "drop_all", "block_then_dedup")]
T18 = [D17, DCD]
S10, S5, S3 = C["seeds10"], C["seeds5"], C["seeds3"]


def D(id_, src, tools, cap, model, feats, aug, seeds, targets, split="block", extras=(), save=False,
      keep=False, **kw):
    return [dict(id=id_, src=src, split=split, tools=tuple(tools), cap=cap, model=model, feats=feats,
                 aug=aug, seed=s, targets=targets, extras=extras, save=save,
                 keep_model=(keep and s == seeds[0]), **kw) for s in seeds]


PLAN = []
# main (C3: 10 seeds, both architectures; C8 re-standardisation; C2 matched partition)
PLAN += D("main17_fgsan", D17, ("slowloris", "slowhttptest"), None, "fgsan", "all", True, S10, T17,
          extras=("restd", "matched"), save=True, keep=True)
PLAN += D("main17_mlp", D17, ("slowloris", "slowhttptest"), None, "mlp", "all", False, S10, T17,
          extras=("restd", "matched"), save=True, keep=True)
PLAN += D("main18_fgsan", D18, ("slowloris",), 20, "fgsan", "all", True, S10, T18,
          extras=("restd", "matched"), save=True)
PLAN += D("main18_mlp", D18, ("slowloris",), 20, "mlp", "all", False, S10, T18,
          extras=("restd", "matched"), save=True)
# C5 matched source designs
PLAN += D("d17_slowloris_cap20", D17, ("slowloris",), 20, "fgsan", "all", True, S5, T17, extras=("matched",))
PLAN += D("d17_both_cap20", D17, ("slowloris", "slowhttptest"), 20, "fgsan", "all", True, S5, T17,
          extras=("matched",))
# C4 ablations (same seeds -> paired tests)
for a, (mdl, ft, ag) in {"abl_fgsan_none": ("fgsan", "all", False), "abl_mlp_retime": ("mlp", "all", True),
                         "abl_timing": ("mlp", "timing", False), "abl_volume": ("mlp", "volume", False),
                         "abl_scale": ("mlp", "scale", False), "abl_no_timing": ("mlp", "no_timing", False),
                         "abl_no_volume": ("mlp", "no_volume", False), "abl_no_scale": ("mlp", "no_scale", False),
                         "abl_rf": ("rf", "all", False)}.items():
    PLAN += D(a, D17, ("slowloris", "slowhttptest"), None, mdl, ft, ag, S3, [D18, DCD], extras=("matched",))
PLAN += D("abl_logreg", D17, ("slowloris", "slowhttptest"), None, "logreg", "all", False, S3[:1], [D18, DCD],
          extras=("matched",))
# C4 size-matched random-subset null
_rs = np.random.default_rng(123)
for k in C["subset_sizes"]:
    for j in range(C["n_subset_draws"]):
        cols = sorted(_rs.choice(len(DIM_FEATURES), k, replace=False).tolist())
        PLAN += D("null_k{}_d{:02d}".format(k, j), D17, ("slowloris", "slowhttptest"), None, "mlp", cols, False,
                  [1], [D18, DCD])
# C1 extractor control
if HAS_ORIG:
    PLAN += D("orig17_fgsan", D17O, ("slowloris", "slowhttptest"), None, "fgsan", "all", True, S5,
              [DCD, D17, D18], extras=("matched",))
# C2 native reference + leave-one-tool-out
PLAN += D("native_cd_fgsan", DCD, CICDOS_SLOW, 20, "fgsan", "all", True, S5, [])
PLAN += D("native_cd_mlp", DCD, CICDOS_SLOW, 20, "mlp", "all", False, S5, [])
for t in CICDOS_SLOW:
    PLAN += D("loto_" + t, DCD, tuple(x for x in CICDOS_SLOW if x != t), 20, "fgsan", "all", True, S3, [])
# C9 label sensitivity
PLAN += D("att_drop17", ("2017", "drop", "keep_first", "block_then_dedup"), ("slowloris", "slowhttptest"), None,
          "fgsan", "all", True, S5, [("2018", "drop", "keep_first", "block_then_dedup"), DCD])
PLAN += D("att_drop18", ("2018", "drop", "keep_first", "block_then_dedup"), ("slowloris",), 20, "fgsan", "all",
          True, S5, [("2017", "drop", "keep_first", "block_then_dedup"), DCD])
PLAN += D("pay20_17", D17, ("slowloris", "slowhttptest"), None, "fgsan", "all", True, S3, [D18, DCD],
          payload_filter=True)
PLAN += D("pay20_18", D18, ("slowloris",), 20, "fgsan", "all", True, S3, [D17, DCD], payload_filter=True)
PLAN += D("cdconf_native", ("cicdos", "benign", "drop_all", "block_then_dedup"), CICDOS_SLOW, 20, "fgsan",
          "all", True, S3, [])
# C10 dedup before blocking
PLAN += D("d2b_17", ("2017", "benign", "keep_first", "dedup_then_block"), ("slowloris", "slowhttptest"), None,
          "fgsan", "all", True, S3, [("2018", "benign", "keep_first", "dedup_then_block"), DCD])
PLAN += D("d2b_18", ("2018", "benign", "keep_first", "dedup_then_block"), ("slowloris",), 20, "fgsan", "all",
          True, S3, [("2017", "benign", "keep_first", "dedup_then_block"), DCD])
# C11 controls: 5-fold block CV and flow-random split
for nm, src, tl, cap in (("17", D17, ("slowloris", "slowhttptest"), None), ("18", D18, ("slowloris",), 20),
                         ("cd", DCD, CICDOS_SLOW, 20)):
    for fo in range(5 if not QUICK else 2):
        PLAN += D("cv{}_f{}".format(nm, fo), src, tl, cap, "fgsan", "all", True, S3[:2] if not QUICK else [1],
                  [], split=("cv", fo))
    PLAN += D("flow{}".format(nm), src, tl, cap, "fgsan", "all", True, S3, [], split="flow")

todo = [d for d in PLAN if "{id}|s{seed}".format(**d) not in DONE]
print("=" * 66)
print("PLAN: {} runs, {} to do".format(len(PLAN), len(todo)))
for i, d in enumerate(todo, 1):
    r = run(d)
    print("  [{:>3}/{}] {:<28} s{:<2} {:>6.0f}s".format(i, len(todo), d["id"], d["seed"], r["sec"]))

# keep models for G1 even when resuming
for d in PLAN:
    if d.get("keep_model") and "{id}|s{seed}".format(**d) not in MODELS:
        DONE.pop("{id}|s{seed}".format(**d), None)
        _k = "{id}|s{seed}".format(**d)
        lines = [ln for ln in open(RUNS) if json.loads(ln)["key"] != _k]
        open(RUNS, "w").writelines(lines)
        run(d)

# ---------------------------------------------------------------------
# LONG TABLE
# ---------------------------------------------------------------------
LONG = pd.DataFrame([{**{"id": r["design"]["id"], "seed": r["design"]["seed"]}, **x}
                     for r in DONE.values() for x in r["rows"]])
LONG.to_csv(os.path.join(OUT, "tables", "all_runs_long.csv"), index=False)
TBL = lambda n: os.path.join(OUT, "tables", n)


def seedtab(ids, evals=("transfer", "self", "matched", "restd")):
    q = LONG[LONG.id.isin(ids) & LONG["eval"].isin(evals) & (LONG.thr_type != "threshold_free")]
    return (q.groupby(["id", "eval", "target", "thr_type", "fpr_budget", "group"])
            .agg(recall=("recall", "mean"), recall_sd=("recall", "std"), fpr=("realized_fpr", "mean"),
                 fpr_sd=("realized_fpr", "std"), FP=("FP", "mean"), FN=("FN", "mean"), n=("n", "first"),
                 n_benign=("n_benign", "first"), seeds=("seed", "nunique")).reset_index())


def tftab(ids):
    q = LONG[LONG.id.isin(ids) & (LONG.thr_type == "threshold_free")]
    return (q.groupby(["id", "eval", "target", "group"])
            .agg(roc_auc=("roc_auc", "mean"), roc_sd=("roc_auc", "std"), pr_auc=("pr_auc", "mean"),
                 pauc01=("pauc_fpr01", "mean"), pauc_sd=("pauc_fpr01", "std"), seeds=("seed", "nunique"))
            .reset_index())


ALL_IDS = sorted(LONG.id.unique())
seedtab(ALL_IDS).to_csv(TBL("seed_table_all.csv"), index=False)
tftab(ALL_IDS).to_csv(TBL("threshold_free_all.csv"), index=False)

# ---------------------------------------------------------------------
# B1 — two-level bootstrap (seeds x blocks) with threshold refit inside
# ---------------------------------------------------------------------
print("=" * 66)
print("B1 — seeds x blocks bootstrap with threshold refit")


def _cp_upper(k, n, a=0.05):
    from scipy.stats import beta
    return float(beta.ppf(1 - a, k + 1, n - k)) if n > 0 else np.nan


def two_level(design_id, target, train_tools, B):
    recs = [r for r in DONE.values() if r["design"]["id"] == design_id]
    seeds = []
    for r in recs:
        fn = os.path.join(OUT, "scores", r["key"].replace("|", "__") + ".npz")
        if not os.path.exists(fn):
            continue
        z = np.load(fn, allow_pickle=True)
        if target + "|tst_score" not in z:
            continue
        dt = load(*target.split("|"))
        idx = z[target + "|tst_idx"]
        seeds.append({"cal": z[target + "|cal_score"], "calb": z[target + "|cal_block"],
                      "sv": z["srcval_score"], "svb": z["srcval_block"],
                      "s": z[target + "|tst_score"], "tool": dt["tool"][idx], "blk": dt["block"][idx]})
    if not seeds:
        return []
    allsc = np.concatenate([np.r_[x["cal"], x["s"], x["sv"]] for x in seeds])
    edges = np.unique(np.quantile(allsc, np.linspace(0, 1, C["hist_bins"])))
    edges = np.r_[edges, np.inf]

    def blockhist(sc, blk):
        ub, inv = np.unique(blk, return_inverse=True)
        H = np.zeros((len(ub), len(edges)), dtype=np.int64)
        pos = np.searchsorted(edges, sc, side="right") - 1        # bin index
        np.add.at(H, (inv, pos), 1)
        # ge[b, j] = number of scores >= edges[j]
        return np.cumsum(H[:, ::-1], axis=1)[:, ::-1], ub
    P = []
    for x in seeds:
        ge_cal, _ = blockhist(x["cal"], x["calb"])
        ge_sv, _ = blockhist(x["sv"], x["svb"])
        ben = x["tool"] == "benign"
        ge_bt, _ = blockhist(x["s"][ben], x["blk"][ben])
        tools = sorted(set(x["tool"][~ben]))
        ge_t = {t: blockhist(x["s"][x["tool"] == t], x["blk"][x["tool"] == t])[0] for t in tools}
        P.append((ge_cal, ge_sv, ge_bt, ge_t))
    tools = sorted(P[0][3].keys())
    G = groups_for(tools, train_tools)
    rng = np.random.default_rng(11)
    out = {}
    for b in range(B):
        si = rng.integers(0, len(P), len(P))
        acc = {}
        for i in si:
            ge_cal, ge_sv, ge_bt, ge_t = P[i]
            ccal = ge_cal[rng.integers(0, len(ge_cal), len(ge_cal))].sum(0)
            csv_ = ge_sv[rng.integers(0, len(ge_sv), len(ge_sv))].sum(0)
            cbt = ge_bt[rng.integers(0, len(ge_bt), len(ge_bt))].sum(0)
            ct = {t: v[rng.integers(0, len(v), len(v))].sum(0) for t, v in ge_t.items()}
            for f in C["fprs"]:
                for tt, cc in (("target_native", ccal), ("source_cal", csv_)):
                    j = int(np.argmax(cc / cc[0] <= f))            # first edge with tail <= budget
                    acc.setdefault((tt, f, "FPR"), []).append(cbt[j] / cbt[0])
                    for g, ts in G.items():
                        h = sum(ct[t][j] for t in ts)
                        n = sum(ct[t][0] for t in ts)
                        acc.setdefault((tt, f, g), []).append(h / n)
        for k, v in acc.items():
            out.setdefault(k, []).append(np.mean(v))
    rows = []
    for (tt, f, g), v in out.items():
        rows.append({"id": design_id, "target": target, "thr_type": tt, "fpr_budget": f, "group": g,
                     "boot_mean": float(np.mean(v)), "ci_lo": float(np.percentile(v, 2.5)),
                     "ci_hi": float(np.percentile(v, 97.5)), "upper95_one_sided": float(np.percentile(v, 95)),
                     "n_seeds": len(P)})
    return rows


B1 = []
for did, tr_tools, tgts in (("main17_fgsan", ("slowloris", "slowhttptest"), T17),
                            ("main17_mlp", ("slowloris", "slowhttptest"), T17),
                            ("main18_fgsan", ("slowloris",), T18), ("main18_mlp", ("slowloris",), T18)):
    for tg in tgts:
        B1 += two_level(did, "|".join(tg), tr_tools, C["boot"])
B1 = pd.DataFrame(B1)
# flow-level Clopper-Pearson upper bound for zero-recall cells
st = seedtab(["main17_fgsan", "main17_mlp", "main18_fgsan", "main18_mlp"], evals=("transfer",))
B1 = B1.merge(st[["id", "target", "thr_type", "fpr_budget", "group", "recall", "recall_sd", "fpr", "fpr_sd",
                  "FP", "FN", "n", "n_benign", "seeds"]],
              on=["id", "target", "thr_type", "fpr_budget", "group"], how="left")
B1["cp_upper_flow"] = [(_cp_upper(int(round(r * n)), int(n)) if r is not None and n == n else np.nan)
                       for r, n in zip(B1.recall, B1.n)]
B1.to_csv(TBL("B1_main_two_level_ci.csv"), index=False)
print(B1[B1.group.isin(["AGG_trained_tool", "AGG_slow"]) & (B1.thr_type == "target_native")]
      [["id", "target", "fpr_budget", "group", "recall", "recall_sd", "ci_lo", "ci_hi", "fpr", "n_seeds"]]
      .round(4).to_string(index=False))

# ---------------------------------------------------------------------
# T5 — ablation with paired tests (C4)
# ---------------------------------------------------------------------
print("=" * 66)
print("T5 — paired contrasts")


def detections(design_id, seed, target, thr_type, fpr):
    r = DONE.get("{}|s{}".format(design_id, seed))
    if r is None:
        return None
    z = np.load(os.path.join(OUT, "scores", r["key"].replace("|", "__") + ".npz"), allow_pickle=True)
    idx, s = z[target + "|tst_idx"], z[target + "|tst_score"]
    th = next(x["threshold"] for x in r["rows"] if x["target"] == target and x["thr_type"] == thr_type
              and x["fpr_budget"] == fpr)
    return idx, s >= th


def paired(a, b, target, tools, fpr, seeds, B=2000):
    dt = load(*target.split("|"))
    da, db, n10, n01 = [], [], 0, 0
    for sd in seeds:
        A_, B_ = detections(a, sd, target, "target_native", fpr), detections(b, sd, target, "target_native", fpr)
        if A_ is None or B_ is None:
            continue
        ma, mb = np.isin(dt["tool"][A_[0]], tools), np.isin(dt["tool"][B_[0]], tools)
        assert np.array_equal(A_[0][ma], B_[0][mb]), "flows not aligned"
        xa, xb = A_[1][ma], B_[1][mb]
        da.append(xa)
        db.append(xb)
        n10 += int((xa & ~xb).sum())
        n01 += int((~xa & xb).sum())
        blk = dt["block"][A_[0][ma]]
        tl = dt["tool"][A_[0][ma]]
    if not da:
        return None
    da, db = np.mean(da, 0), np.mean(db, 0)
    d = da - db
    rng = np.random.default_rng(5)
    reps = []
    per = []
    for t in sorted(set(tl)):
        mt = tl == t
        ub, inv = np.unique(blk[mt], return_inverse=True)
        per.append((np.bincount(inv, weights=d[mt]), np.bincount(inv).astype(float)))
    for _ in range(B):
        num = den = 0.0
        for nu, de in per:
            j = rng.integers(0, len(nu), len(nu))
            num += nu[j].sum()
            den += de[j].sum()
        reps.append(num / den)
    reps = np.array(reps)
    p = float(min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean())))
    return {"A": a, "B": b, "target": target, "tools": "+".join(tools), "fpr_budget": fpr,
            "recall_A": float(da.mean()), "recall_B": float(db.mean()), "diff": float(d.mean()),
            "ci_lo": float(np.percentile(reps, 2.5)), "ci_hi": float(np.percentile(reps, 97.5)),
            "p_boot": p, "discordant_A_only": n10, "discordant_B_only": n01, "seeds": len(seeds)}


CD = "|".join(DCD)
CON = [("abl_timing", "abl_volume", ("slowloris",), 0.01),
       ("abl_timing", "abl_volume", CICDOS_SLOW, 0.01),
       ("abl_no_volume", "abl_no_timing", CICDOS_SLOW, 0.01),
       ("main17_mlp", "abl_no_timing", CICDOS_SLOW, 0.01),
       ("main17_mlp", "abl_no_volume", CICDOS_SLOW, 0.01),
       ("main17_mlp", "abl_no_scale", CICDOS_SLOW, 0.01),
       ("main17_mlp", "main17_fgsan", ("slowloris",), 0.01),
       ("main17_mlp", "main17_fgsan", CICDOS_SLOW, 0.01),
       ("main17_fgsan", "abl_fgsan_none", CICDOS_SLOW, 0.05),
       ("abl_mlp_retime", "main17_mlp", CICDOS_SLOW, 0.05),
       ("main17_mlp", "abl_rf", CICDOS_SLOW, 0.01)]
PT = [x for x in (paired(a, b, CD, list(t), f, S3) for a, b, t, f in CON) if x]
PT = pd.DataFrame(PT)
if len(PT):
    o = np.argsort(PT.p_boot.values)
    m_ = len(PT)
    adj = np.empty(m_)
    run_max = 0
    for rank, i in enumerate(o):
        run_max = max(run_max, min(1, (m_ - rank) * PT.p_boot.values[i]))
        adj[i] = run_max
    PT["p_holm"] = adj
PT.to_csv(TBL("T5_paired_contrasts.csv"), index=False)
if len(PT):
    print(PT.round(4).to_string(index=False))

# ablation table with seed SD and realised FPR (fixes the hidden-ties problem)
abl_ids = ["main17_fgsan", "main17_mlp"] + [i for i in ALL_IDS if i.startswith("abl_")]
ABL = seedtab(abl_ids, evals=("transfer",))
ABL = ABL[ABL.group.isin(["AGG_trained_tool", "AGG_slow", "AGG_flood"]) & (ABL.thr_type == "target_native")]
ABL.to_csv(TBL("T5_ablation_seedsd_fpr.csv"), index=False)
tftab(abl_ids).to_csv(TBL("T5_ablation_threshold_free.csv"), index=False)

# size-matched null
null = LONG[LONG.id.str.startswith("null_") & (LONG.thr_type.isin(["target_native", "threshold_free"]))].copy()
null["k"] = null.id.str.extract(r"null_k(\d+)_").astype(int)
null.to_csv(TBL("T5_random_subset_runs.csv"), index=False)
NQ = []
for k in C["subset_sizes"]:
    for tg, g, f in ((CD, "AGG_trained_tool", 0.01), (CD, "AGG_slow", 0.01), ("|".join(D18), "AGG_trained_tool", 0.001)):
        v = null[(null.k == k) & (null.target == tg) & (null.group == g) & (null.fpr_budget == f)].recall
        pa = null[(null.k == k) & (null.target == tg) & (null.group == g) & (null.thr_type == "threshold_free")].pauc_fpr01
        NQ.append({"k": k, "target": tg, "group": g, "fpr_budget": f, "draws": len(v),
                   "recall_p05": v.quantile(.05) if len(v) else np.nan, "recall_median": v.median() if len(v) else np.nan,
                   "recall_p95": v.quantile(.95) if len(v) else np.nan,
                   "pauc_median": pa.median() if len(pa) else np.nan})
pd.DataFrame(NQ).to_csv(TBL("T5_random_subset_null.csv"), index=False)

# ---------------------------------------------------------------------
# G1 — attack-side shift, per-feature distances, target permutation + quantile mapping (C7)
# ---------------------------------------------------------------------
print("=" * 66)
print("G1 — attack-side shift")
d17, d18, dcd = load(*D17), load(*D18), load(*DCD)


def own_z(d, mask):
    b = d["M"][d["tool"] == "benign"].astype(np.float64)
    mu, sd = b.mean(0), np.where(b.std(0) < 1e-8, 1, b.std(0))
    return (d["M"][mask].astype(np.float64) - mu) / sd


rng = np.random.default_rng(0)
dom, dist = [], []
pairs = [("2017", d17, "2018", d18), ("2017", d17, "cicdos", dcd), ("2018", d18, "cicdos", dcd)]
for na, A_, nb_, B_ in pairs:
    for pop in ("slowloris", "benign"):
        ia = np.flatnonzero(A_["tool"] == pop)
        ib = np.flatnonzero(B_["tool"] == pop)
        n = min(len(ia), len(ib), C["domain_n"])
        ia, ib = rng.choice(ia, n, replace=False), rng.choice(ib, n, replace=False)
        Xd = np.vstack([A_["M"][ia], B_["M"][ib]])
        yd = np.r_[np.zeros(n), np.ones(n)]
        for nm, cols in (("all19", SUBSET_IDX["all"]), ("timing", SUBSET_IDX["timing"]),
                         ("volume", SUBSET_IDX["volume"]), ("scale", SUBSET_IDX["scale"])):
            auc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), Xd[:, cols], yd,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc")
            dom.append({"pair": na + "_vs_" + nb_, "population": pop, "features": nm, "n_each": n,
                        "auc": auc.mean(), "auc_sd": auc.std()})
        za = own_z(A_, np.isin(np.arange(len(A_["tool"])), ia))
        zb = own_z(B_, np.isin(np.arange(len(B_["tool"])), ib))
        for j, f in enumerate(DIM_FEATURES):
            dist.append({"pair": na + "_vs_" + nb_, "population": pop, "feature": f,
                         "ks": ks_2samp(za[:, j], zb[:, j]).statistic,
                         "wasserstein": wasserstein_distance(za[:, j], zb[:, j])})
pd.DataFrame(dom).to_csv(TBL("G1_domain_auc_attack_and_benign.csv"), index=False)
DIST = pd.DataFrame(dist)
DIST.to_csv(TBL("G1_feature_distances.csv"), index=False)
print(pd.DataFrame(dom).pivot_table(index=["pair", "features"], columns="population", values="auc").round(3).to_string())

# permutation importance on the CIC-DoS target + cumulative benign quantile mapping
gm = []
for mk in [k for k in MODELS]:
    f, m, sc, cols, des = MODELS[mk]
    tst = np.flatnonzero(dcd["role_tgt"] == "test")
    cal = np.flatnonzero(dcd["role_tgt"] == "cal")
    sel = tst[np.isin(dcd["tool"][tst], ("benign", "slowloris"))]
    y = (dcd["tool"][sel] != "benign").astype(int)
    Mt = dcd["M"][sel].copy()
    base = roc_auc_score(y, f(zs(sc, Mt, cols)))
    imp = []
    for j in range(len(DIM_FEATURES)):
        drops = []
        for rep in range(3):
            Mp = Mt.copy()
            Mp[:, j] = Mp[rng.permutation(len(Mp)), j]
            drops.append(base - roc_auc_score(y, f(zs(sc, Mp, cols))))
        imp.append((DIM_FEATURES[j], float(np.mean(drops))))
    for fname, v in imp:
        gm.append({"model": mk, "analysis": "perm_importance_auc_drop", "feature": fname, "value": v})
    # benign quantile mapping onto source (2017) training benign, cumulative over most-shifted features
    shift = (DIST[(DIST.pair == "2017_vs_cicdos") & (DIST.population == "benign")]
             .sort_values("ks", ascending=False).feature.tolist())
    src_b = d17["M"][(d17["role_src"] == "train") & (d17["tool"] == "benign")]
    tgt_b = dcd["M"][cal]
    qs = np.linspace(0, 1, 1001)

    def qmap(M, feats):
        M = M.copy().astype(np.float64)
        for fn in feats:
            j = DIM_FEATURES.index(fn)
            tq, sq = np.quantile(tgt_b[:, j], qs), np.quantile(src_b[:, j], qs)
            tq, ui = np.unique(tq, return_index=True)
            M[:, j] = np.interp(M[:, j], tq, sq[ui])
        return M
    for kk in (0, 1, 2, 3, 19):
        feats = shift[:kk]
        sc_cal = f(zs(sc, qmap(dcd["M"][cal], feats), cols))
        sc_t = f(zs(sc, qmap(dcd["M"][tst], feats), cols))
        tl = dcd["tool"][tst]
        for fp in (0.001, 0.01):
            th = thr_at(sc_cal, fp)
            gm.append({"model": mk, "analysis": "benign_quantile_map", "feature": "+".join(feats) or "none",
                       "k": kk, "fpr_budget": fp, "slowloris_recall": float((sc_t[tl == "slowloris"] >= th).mean()),
                       "slow_recall": float((sc_t[np.isin(tl, CICDOS_SLOW)] >= th).mean()),
                       "realized_fpr": float((sc_t[tl == "benign"] >= th).mean())})
pd.DataFrame(gm).to_csv(TBL("G1_target_importance_and_qmap.csv"), index=False)

# ---------------------------------------------------------------------
# X5 — one-class baselines fit on target benign (C8)
# ---------------------------------------------------------------------
print("=" * 66)
print("X5 — one-class baselines on target benign")


class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.e = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 8))
        self.d = nn.Sequential(nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, x):
        return self.d(self.e(x))


oc = []
for tg in (D18, D17, DCD):
    dt = load(*tg)
    calb = np.flatnonzero(dt["role_tgt"] == "cal")
    ub = sorted(set(dt["block"][calb]))
    fit_b, thr_b = set(ub[: len(ub) // 2]), set(ub[len(ub) // 2:])
    fi = calb[np.isin(dt["block"][calb], list(fit_b))]
    ti = calb[np.isin(dt["block"][calb], list(thr_b))]
    tst = np.flatnonzero(dt["role_tgt"] == "test")
    scl = fit_scaler(dt["M"][fi])
    Xf = zs(scl, dt["M"][fi], SUBSET_IDX["all"])
    for sd in S3:
        rng2 = np.random.default_rng(sd)
        sub = Xf[rng2.choice(len(Xf), min(len(Xf), 200000), replace=False)]
        iso = IsolationForest(n_estimators=200, random_state=sd, n_jobs=-1).fit(sub)
        set_seed(sd)
        ae = AE(len(DIM_FEATURES)).to(DEVICE)
        opt = torch.optim.Adam(ae.parameters(), 1e-3)
        Xt_ = torch.as_tensor(Xf[rng2.choice(len(Xf), min(len(Xf), 500000), replace=False)], device=DEVICE)
        for ep in range(15 if not QUICK else 2):
            perm = torch.randperm(len(Xt_), device=DEVICE)
            for b in range(0, len(Xt_), 1024):
                xb = Xt_[perm[b:b + 1024]]
                loss = ((ae(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        ae.eval()

        def ae_score(X):
            out = []
            with torch.no_grad():
                for b in range(0, len(X), 65536):
                    xb = torch.as_tensor(X[b:b + 65536], device=DEVICE)
                    out.append(((ae(xb) - xb) ** 2).mean(1).cpu().numpy())
            return np.concatenate(out)
        for nm, fn in (("isolation_forest", lambda X: -iso.score_samples(X)), ("autoencoder", ae_score)):
            sthr = fn(zs(scl, dt["M"][ti], SUBSET_IDX["all"]))
            stst = fn(zs(scl, dt["M"][tst], SUBSET_IDX["all"]))
            th = {("oneclass_native", fp): thr_at(sthr, fp) for fp in C["fprs"]}
            for r in eval_set(stst, dt["tool"][tst], None, th, (), "oneclass"):
                oc.append({**r, "model": nm, "seed": sd, "target": "|".join(tg)})
OC = pd.DataFrame(oc)
OC.to_csv(TBL("X5_oneclass_runs.csv"), index=False)
q = OC[OC.thr_type != "threshold_free"]
(q.groupby(["model", "target", "fpr_budget", "group"]).agg(recall=("recall", "mean"), sd=("recall", "std"),
                                                           fpr=("realized_fpr", "mean")).reset_index()
 .to_csv(TBL("X5_oneclass_summary.csv"), index=False))

# ---------------------------------------------------------------------
# X7 — near-duplicate audit (C10)
# ---------------------------------------------------------------------
print("=" * 66)
print("X7 — near-duplicate audit (3 significant figures)")


def sig3(a):
    a = a.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.floor(np.log10(np.abs(a)))
    e = np.where(np.isfinite(e), e, 0)
    return np.round(a / 10 ** (e - 2)) * 10 ** (e - 2)


def rowhash(M):
    return pd.util.hash_pandas_object(pd.DataFrame(sig3(M)), index=False).to_numpy()


nd = []
H = {k: rowhash(load(*k)["M"]) for k in (D17, D18, DCD)}
for k in (D17, D18, DCD):
    d = load(*k)
    h = H[k]
    for t in sorted(set(d["tool"])):
        m = d["tool"] == t
        tr = set(h[m & (d["role_src"] == "train")])
        te = h[m & (d["role_src"] == "test")]
        nd.append({"dataset": k[0], "tool": t, "n": int(m.sum()), "unique_rounded": int(len(set(h[m]))),
                   "test_rows": int(len(te)), "test_rows_with_rounded_match_in_train": int(np.isin(te, list(tr)).sum())})
for (sa, ta) in ((D17, D18), (D17, DCD), (D18, D17), (D18, DCD)):
    ds_, dt = load(*sa), load(*ta)
    tr = set(H[sa][ds_["role_src"] == "train"])
    for t in sorted(set(dt["tool"])):
        m = dt["tool"] == t
        nd.append({"dataset": "{}->{}".format(sa[0], ta[0]), "tool": t, "n": int(m.sum()),
                   "test_rows": int(m.sum()),
                   "test_rows_with_rounded_match_in_train": int(np.isin(H[ta][m], list(tr)).sum())})
pd.DataFrame(nd).to_csv(TBL("X7_near_duplicate_audit.csv"), index=False)
# block sizes per role after dedup (both orders)
bs = []
for k, d in DS.items():
    for t in sorted(set(d["tool"])):
        m = d["tool"] == t
        for rl in ("train", "val", "test"):
            bs.append({"variant": "|".join(k), "tool": t, "role": rl, "n": int((m & (d["role_src"] == rl)).sum()),
                       "share": float((m & (d["role_src"] == rl)).sum() / m.sum())})
pd.DataFrame(bs).to_csv(TBL("X7_role_shares_by_variant.csv"), index=False)

# ---------------------------------------------------------------------
# K1 — prevalence / alert-burden table (C12)
# ---------------------------------------------------------------------
kk = []
mt = seedtab(["main17_fgsan", "main17_mlp", "main18_fgsan", "main18_mlp"], evals=("transfer",))
mt = mt[mt.group == "AGG_trained_tool"]
for _, r in mt.iterrows():
    for p in C["prevalences"]:
        tp, fp = r.recall * p, r.fpr * (1 - p)
        kk.append({**r[["id", "target", "thr_type", "fpr_budget"]].to_dict(), "prevalence": p,
                   "precision": tp / (tp + fp) if tp + fp else np.nan, "alerts_per_1M": 1e6 * (tp + fp),
                   "false_alerts_per_1M_benign": 1e6 * r.fpr, "FP_on_test": r.FP, "FN_on_test": r.FN,
                   "n_benign_test": r.n_benign, "n_attack_test": r.n})
pd.DataFrame(kk).to_csv(TBL("K1_prevalence_alerts.csv"), index=False)

# audit + config
pd.concat([d["audit"] for d in DS.values()]).to_csv(TBL("audit_all_variants.csv"), index=False)
cfg = TrainConfig()
json.dump({"C": C, "paths": PATHS, "inputs_sha256": {k: _sha(v) for k, v in PATHS.items() if v},
           "train_config": {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")},
           "block_assignment": "per tool label: 20 contiguous file-order blocks; block order randomly permuted "
                               "with numpy default_rng(split_seed); first 60% train, next 20% val, rest test; "
                               "target benign: blocks re-permuted, first half calibration, rest test; "
                               "CV fold = position in permuted order // 4",
           "versions": {"python": platform.python_version(), "torch": torch.__version__,
                        "sklearn": sklearn.__version__, "pandas": pd.__version__}},
          open(os.path.join(OUT, "config_manifest.json"), "w"), indent=2, default=str)

# ---------------------------------------------------------------------
# FIGURES (PDF + PNG)
# ---------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
NAME = {"2017": "CICIDS2017", "2018": "CSE-CIC-IDS2018", "cicdos": "CIC-DoS2017", "2017orig": "CICIDS2017 (orig.)"}
FIG = os.path.join(OUT, "figures")
f1 = B1[(B1.group == "AGG_trained_tool") & B1.id.isin(["main17_fgsan", "main18_fgsan"])
        & B1.target.isin(["|".join(D18), "|".join(DCD), "|".join(D17)])].copy()
f1["direction"] = ["{} → {}".format(NAME["2017" if i.startswith("main17") else "2018"], NAME[t.split("|")[0]])
                   for i, t in zip(f1.id, f1.target)]
order = ["CICIDS2017 → CSE-CIC-IDS2018", "CSE-CIC-IDS2018 → CICIDS2017",
         "CICIDS2017 → CIC-DoS2017", "CSE-CIC-IDS2018 → CIC-DoS2017"]
f1.to_csv(os.path.join(FIG, "fig1_source.csv"), index=False)
if len(f1):
    fig, ax = plt.subplots(1, 4, figsize=(13.6, 3.4), sharey=True)
    for a_, dn in zip(ax, order):
        for tt, col, ls, lab in (("target_native", "#1f4e79", "-", "target-native"),
                                 ("source_cal", "#c0504d", "--", "transferred")):
            q = f1[(f1.direction == dn) & (f1.thr_type == tt)].sort_values("fpr_budget")
            if not len(q):
                continue
            x = q.fpr_budget * 100
            a_.errorbar(x, q.recall, yerr=[np.clip(q.recall - q.ci_lo, 0, None), np.clip(q.ci_hi - q.recall, 0, None)],
                        color=col, ls=ls, marker="o", capsize=3, label=lab)
            if tt == "source_cal":
                for xi, yi, rf in zip(x, q.recall, q.fpr):
                    a_.annotate("{:.2f}%".format(rf * 100), (xi, yi), fontsize=7, color=col,
                                xytext=(6, 6), textcoords="offset points")
        a_.set_xscale("log")
        a_.set_xticks([0.1, 1, 5])
        a_.set_xticklabels(["0.1", "1", "5"])
        a_.set_title(dn, fontsize=9)
        a_.set_xlabel("FPR budget (%)")
        a_.set_ylim(-0.02, 1.05)
        a_.grid(alpha=.3)
    ax[0].set_ylabel("Slowloris recall")
    ax[0].legend(fontsize=7, loc="center right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig1_matched_fpr." + ext), dpi=300)
    plt.close(fig)

print("=" * 66)
print("DONE. Download /kaggle/working/revision2 (Output tab).")
