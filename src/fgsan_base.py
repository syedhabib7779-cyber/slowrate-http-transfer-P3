"""
FGSAN-RI : re-timing-invariant slow-HTTP detection
COMPLETE notebook. Paste all of it into ONE Kaggle cell.

 1 setup + device          10 degeneracy audit
 2 metrics/thresholds      11 model
 3 training loop           12 augmentation
 4 results ledger          13 feature sets + splits
 5 data download           14 train + evaluate
 6 data load               15 results tables
 7 cache                   16 displacement tolerance
 8 invariant transform     17 save + summary
 9 invariance proof

Sections 13-16 skip cleanly if CICIDS2017 is absent.
"""

import os
import sys
import math
import random
import copy
import json
import time
import gc
import glob
import shutil
import subprocess
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import f1_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_curve
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


# ===================================================
# SECTION 1 : setup and device
# ===================================================

NB_VERSION = "fgsan-ri-2.0"
SPLIT_SEED = 42
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
RUN_SEEDS = SEEDS[:5]

N_GPU = torch.cuda.device_count()
DEVICES = ["cuda:{}".format(i) for i in range(N_GPU)] or ["cpu"]
DEVICE = DEVICES[0]

ON_KAGGLE = os.path.exists("/kaggle/working")
WORK = "/kaggle/working" if ON_KAGGLE else "/content"
PROJ = os.path.join(WORK, "fgsan_ri")
INPUT_DIR = "/kaggle/input" if ON_KAGGLE else "/content/input"
RAW2018 = os.path.join(WORK, "raw2018")
for s in ("", "checkpoints", "logs", "figures", "tables"):
    os.makedirs(os.path.join(PROJ, s), exist_ok=True)
os.makedirs(RAW2018, exist_ok=True)
RESULTS_CSV = os.path.join(PROJ, "results.csv")
LEDGER = os.path.join(PROJ, "Ledger.md")
CKPT = os.path.join(PROJ, "checkpoints")


def require(*names):
    miss = [n for n in names if n not in globals()]
    if miss:
        raise RuntimeError("missing: {}".format(miss))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_ledger(tag, lines):
    txt = ""
    if os.path.exists(LEDGER):
        txt = open(LEDGER, encoding="utf-8").read()
    if tag in txt:
        return False
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write("\n## {} ({})\n".format(
            tag, datetime.now(timezone.utc).isoformat()))
        for ln in lines:
            f.write("- {}\n".format(ln))
    return True


print("=" * 62)
print("SECTION 1 : setup", NB_VERSION)
print("=" * 62)
print("  torch      :", torch.__version__)
print("  gpu count  :", N_GPU)
for _i in range(N_GPU):
    _p = torch.cuda.get_device_properties(_i)
    print("    cuda:{}  {}  {:.0f} GB".format(
        _i, _p.name, _p.total_memory / 1e9))
print("  train dev  :", DEVICE)
if N_GPU > 1:
    print("  NOTE: FGSAN is ~11k params. DataParallel would")
    print("  be SLOWER than one GPU. Pinned to cuda:0.")
    print("  Trees use all CPU cores (n_jobs=-1).")
if N_GPU == 0:
    print("  NO GPU - enable the accelerator in the sidebar.")
print("  proj       :", PROJ)

set_seed(7)
_a = nn.Linear(4, 4).weight.clone()
set_seed(7)
_b = nn.Linear(4, 4).weight.clone()
set_seed(8)
_c = nn.Linear(4, 4).weight.clone()
assert torch.equal(_a, _b) and not torch.equal(_a, _c)
print("  seeding    : deterministic OK")


# ===================================================
# SECTION 2 : metrics and thresholds
# ===================================================

NAN = float("nan")
_WARNED = set()


def compute_metrics(y_true, y_score, threshold=0.5,
                    eval_type="full"):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(y_true) != len(y_score):
        raise ValueError("length mismatch")
    if len(y_true) == 0:
        raise ValueError("empty eval set")
    y_pred = (y_score >= threshold).astype(int)
    if eval_type == "benign_only":
        if (y_true == 1).any():
            raise ValueError("positives in benign_only")
        return {"eval_type": "benign_only",
                "threshold": float(threshold),
                "f1": NAN, "auc_pr": NAN, "auc_roc": NAN,
                "fnr": NAN,
                "benign_fpr": float((y_pred == 1).mean()),
                "n_benign": len(y_true), "n_attack": 0,
                "tp": 0, "tn": int((y_pred == 0).sum()),
                "fp": int((y_pred == 1).sum()), "fn": 0}
    if eval_type != "full":
        raise ValueError("bad eval_type")
    if not (y_true == 1).any():
        raise ValueError("'full' needs attacks")
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]).ravel()
    hb = bool((y_true == 0).any())
    return {"eval_type": "full",
            "threshold": float(threshold),
            "f1": float(f1_score(y_true, y_pred,
                                 zero_division=0)),
            "auc_pr": float(average_precision_score(
                y_true, y_score)),
            "auc_roc": float(roc_auc_score(y_true, y_score))
            if hb else NAN,
            "fnr": float(fn / (fn + tp)) if (fn + tp) else NAN,
            "benign_fpr": float(fp / (fp + tn))
            if (fp + tn) else NAN,
            "n_benign": int((y_true == 0).sum()),
            "n_attack": int((y_true == 1).sum()),
            "tp": int(tp), "tn": int(tn),
            "fp": int(fp), "fn": int(fn)}


def calibrate_threshold_at_fpr(y_true, y_score,
                               target_fpr=0.001, warn=True):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    benign = np.sort(y_score[y_true == 0])
    n = len(benign)
    if n == 0:
        raise ValueError("no benign samples")
    k = int(np.floor(n * target_fpr))
    if k < 10 and warn and (target_fpr, n) not in _WARNED:
        _WARNED.add((target_fpr, n))
        print("    WARN fpr={:g} on {} benign allows {} FP"
              .format(target_fpr, n, k))
    if k == 0:
        return float(np.nextafter(benign[-1], np.inf))
    t = float(benign[n - k])
    above = n - np.searchsorted(benign, t, side="left")
    if above > k:
        gt = benign[benign > t]
        t = float(gt[0]) if len(gt) else float(
            np.nextafter(benign[-1], np.inf))
    return t


def oracle_threshold(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if not (y_true == 1).any():
        raise ValueError("oracle needs attacks")
    p, r, thr = precision_recall_curve(y_true, y_score)
    if len(thr) == 0:
        return 0.5
    d = p + r
    f1 = np.divide(2 * p * r, d, out=np.zeros_like(p),
                   where=d > 0)
    return float(thr[min(int(np.argmax(f1)), len(thr) - 1)])


def resolve_threshold(mode, src_val_y=None, src_val_score=None,
                      tgt_y=None, tgt_score=None,
                      target_fpr=0.001):
    if mode == "fixed":
        return 0.5
    if mode == "src_cal":
        return calibrate_threshold_at_fpr(
            src_val_y, src_val_score, target_fpr)
    if mode == "matched_fpr":
        return calibrate_threshold_at_fpr(
            tgt_y, tgt_score, target_fpr, warn=False)
    if mode == "oracle":
        return oracle_threshold(tgt_y, tgt_score)
    raise ValueError("bad mode " + str(mode))


THRESHOLD_MODES = ("fixed", "src_cal", "matched_fpr", "oracle")


def bootstrap_ci(y_true, y_score, threshold, stat="fnr",
                 n_boot=2000, seed=SPLIT_SEED):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    rng = np.random.default_rng(seed)
    atk = np.flatnonzero(y_true == 1)
    ben = np.flatnonzero(y_true == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(atk, len(atk), replace=True),
            rng.choice(ben, len(ben), replace=True)])
        try:
            v = compute_metrics(y_true[idx], y_score[idx],
                                threshold, "full")[stat]
        except ValueError:
            continue
        if not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return NAN, NAN, NAN
    v = np.asarray(vals)
    return (float(v.mean()),
            float(np.percentile(v, 2.5)),
            float(np.percentile(v, 97.5)))


print("")
print("=" * 62)
print("SECTION 2 : metrics")
print("=" * 62)
_r = np.random.default_rng(SPLIT_SEED)
_y = (_r.random(4000) < 0.2).astype(int)
_s = np.clip(_r.normal(np.where(_y == 1, .75, .25), .15,
                       4000), 0, 1)
for _m in THRESHOLD_MODES:
    _t = resolve_threshold(_m, src_val_y=_y, src_val_score=_s,
                           tgt_y=_y, tgt_score=_s,
                           target_fpr=0.01)
    _mm = compute_metrics(_y, _s, _t, "full")
    print("  {:<12} thr={:.4f} fnr={:.4f} fpr={:.5f}".format(
        _m, _t, _mm["fnr"], _mm["benign_fpr"]))
_bm, _lo, _hi = bootstrap_ci(_y, _s, 0.5, "fnr", 400)
print("  bootstrap fnr {:.4f} CI [{:.4f}, {:.4f}]".format(
    _bm, _lo, _hi))
assert _lo < _bm < _hi


# ===================================================
# SECTION 3 : training loop
# ===================================================

class TrainConfig:
    batch_size = 256
    epochs = 30
    lr = 1e-3
    weight_decay = 1e-5
    emb_dim = 32
    n_heads = 4
    dropout = 0.3
    focal_gamma = 2.0
    focal_alpha = 0.25
    select_metric = "auc_pr"
    patience = None
    min_epochs = 5
    aug_prob = 0.5


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


@torch.no_grad()
def predict_probs(model, X, batch_size=8192):
    model.eval()
    dev = next(model.parameters()).device
    out = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), batch_size):
        e = min(s + batch_size, len(X))
        xb = torch.as_tensor(np.asarray(X[s:e]),
                             dtype=torch.float32, device=dev)
        out[s:e] = torch.softmax(
            model(xb), -1)[:, 1].cpu().numpy()
    return out


def train_model(model, X_tr, y_tr, X_val, y_val, cfg,
                augment_fn=None, use_focal=True,
                device=None, verbose=True):
    dev = device or DEVICE
    if not (np.asarray(y_val) == 1).any():
        raise ValueError("val has no attacks")
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    crit = (FocalLoss(cfg.focal_gamma, cfg.focal_alpha)
            if use_focal else nn.CrossEntropyLoss())
    Xt = torch.as_tensor(X_tr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
    n = len(y_tr)
    nb = math.ceil(n / cfg.batch_size)
    gen = torch.Generator(device=dev).manual_seed(
        int(torch.randint(0, 2 ** 31, (1,)).item()))
    best = -np.inf
    best_ep = -1
    stale = 0
    best_state = copy.deepcopy(model.state_dict())
    hist = []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for b in range(nb):
            bi = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            xb = Xt[bi]
            yb = yt[bi]
            if augment_fn is not None and cfg.aug_prob > 0:
                k = int(len(bi) * cfg.aug_prob)
                if k > 0:
                    xb = torch.cat(
                        [augment_fn(xb[:k], yb[:k], gen),
                         xb[k:]], 0)
                    model.train()
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item()
        vm = compute_metrics(
            y_val, predict_probs(model, X_val), 0.5, "full")
        sc = vm[cfg.select_metric]
        hist.append({"epoch": ep, "loss": tot / nb,
                     "val_auc_pr": vm["auc_pr"],
                     "select_score": sc})
        if sc > best:
            best = sc
            best_ep = ep
            stale = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if verbose and (ep % 10 == 0 or ep == 1):
            print("    ep {:3d}/{} loss={:.4f} "
                  "auc_pr={:.4f} best={:.4f}@{}".format(
                      ep, cfg.epochs, tot / nb,
                      vm["auc_pr"], best, best_ep))
        if cfg.patience and ep >= cfg.min_epochs:
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, {"history": hist, "best_epoch": best_ep,
                   "best_score": float(best),
                   "epochs_run": len(hist),
                   "augmented": augment_fn is not None}


print("")
print("=" * 62)
print("SECTION 3 : training loop")
print("=" * 62)


class _Tiny(nn.Module):
    def __init__(self, d=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


_rg = np.random.default_rng(SPLIT_SEED)
_Xs = _rg.normal(size=(3000, 10)).astype(np.float32)
_ys = ((_Xs[:, 0] + .8 * _Xs[:, 1]) > .7).astype(np.int64)
_cfg = TrainConfig()
_cfg.epochs = 10
set_seed(1)
_m1, _i1 = train_model(_Tiny(), _Xs[:2000], _ys[:2000],
                       _Xs[2000:2500], _ys[2000:2500],
                       _cfg, verbose=False)
_v = compute_metrics(_ys[2000:2500],
                     predict_probs(_m1, _Xs[2000:2500]),
                     0.5, "full")[_cfg.select_metric]
assert abs(_i1["best_score"] - _v) < 1e-5
set_seed(1)
_m2, _i2 = train_model(_Tiny(), _Xs[:2000], _ys[:2000],
                       _Xs[2000:2500], _ys[2000:2500],
                       _cfg, verbose=False)
assert abs(_i1["best_score"] - _i2["best_score"]) < 1e-6
print("  checkpoint restore + reproducibility: OK")
del _m1, _m2
gc.collect()


# ===================================================
# SECTION 4 : results ledger
# ===================================================

RESULTS_COLUMNS = [
    "run_id", "timestamp", "nb_version",
    "model", "feature_set", "augmentation", "seed",
    "train_dataset", "eval_dataset", "attack_family",
    "stratum", "threshold_mode", "threshold_value",
    "eval_type", "eval_prevalence", "target_fpr",
    "f1", "auc_pr", "auc_roc", "fnr", "benign_fpr",
    "precision", "recall", "mcc",
    "n_benign", "n_attack", "tp", "tn", "fp", "fn",
    "fnr_boot_mean", "fnr_boot_lo", "fnr_boot_hi",
    "aucpr_boot_mean", "aucpr_boot_lo", "aucpr_boot_hi",
    "displacement_factor", "retiming_factor",
    "detection_rate", "best_epoch", "epochs_run", "notes",
]
RUN_KEY = ["model", "feature_set", "augmentation", "seed",
           "train_dataset", "eval_dataset", "attack_family",
           "stratum", "threshold_mode", "eval_type",
           "displacement_factor", "retiming_factor"]


def init_results(path=RESULTS_CSV):
    if not os.path.exists(path):
        pd.DataFrame(columns=RESULTS_COLUMNS).to_csv(
            path, index=False)
    return path


def load_results(path=RESULTS_CSV):
    init_results(path)
    df = pd.read_csv(path)
    for c in RESULTS_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[RESULTS_COLUMNS]


def _key(d):
    return tuple(str(d.get(k, "")) for k in RUN_KEY)


_RESULT_KEYS = None


def _refresh_keys():
    global _RESULT_KEYS
    df = load_results()
    if len(df) == 0:
        _RESULT_KEYS = set()
    else:
        _RESULT_KEYS = set(
            df[RUN_KEY].astype(str).apply(tuple, axis=1))
    return _RESULT_KEYS


def result_exists(row):
    if _RESULT_KEYS is None:
        _refresh_keys()
    return _key(row) in _RESULT_KEYS


def append_result_once(row, path=RESULTS_CSV):
    miss = [k for k in RUN_KEY if k not in row]
    if miss:
        raise ValueError("row missing RUN_KEY " + str(miss))
    if _RESULT_KEYS is None:
        _refresh_keys()
    k = _key(row)
    if k in _RESULT_KEYS:
        return False
    full = {c: row.get(c, np.nan) for c in RESULTS_COLUMNS}
    full["timestamp"] = datetime.now(timezone.utc).isoformat()
    full["nb_version"] = NB_VERSION
    full["run_id"] = "|".join(k)
    pd.DataFrame([full])[RESULTS_COLUMNS].to_csv(
        path, mode="a", header=False, index=False)
    _RESULT_KEYS.add(k)
    return True


def metrics_to_row(m, base, boot=None):
    r = dict(base)
    for k in ("f1", "auc_pr", "auc_roc", "fnr", "benign_fpr",
              "n_benign", "n_attack", "tp", "tn", "fp", "fn"):
        r[k] = m[k]
    r["threshold_value"] = m["threshold"]
    r["eval_type"] = m["eval_type"]
    tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
    r["precision"] = tp / (tp + fp) if (tp + fp) else NAN
    r["recall"] = tp / (tp + fn) if (tp + fn) else NAN
    den = math.sqrt((tp + fp) * (tp + fn) *
                    (tn + fp) * (tn + fn))
    r["mcc"] = ((tp * tn - fp * fn) / den) if den > 0 else NAN
    if boot:
        r.update(boot)
    return r


def snapshot_results(tag="ckpt"):
    if not os.path.exists(RESULTS_CSV):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = os.path.join(PROJ, "logs",
                       "results_{}_{}.csv".format(tag, stamp))
    shutil.copy(RESULTS_CSV, dst)
    return dst


print("")
print("=" * 62)
print("SECTION 4 : results ledger")
print("=" * 62)
init_results()
_refresh_keys()
print("  {} cols, {} existing rows".format(
    len(RESULTS_COLUMNS), len(_RESULT_KEYS)))


# ===================================================
# SECTION 5 : download CSE-CIC-IDS2018 if absent
# ===================================================

S3 = ("s3://cse-cic-ids2018/Processed Traffic Data "
      "for ML Algorithms")
WANT18 = ["Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
          "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv"]

print("")
print("=" * 62)
print("SECTION 5 : 2018 data")
print("=" * 62)
_have = [f for f in WANT18
         if os.path.exists(os.path.join(RAW2018, f))]
_in_input = glob.glob(
    os.path.join(INPUT_DIR, "**", "*2018*.csv"), recursive=True)
print("  in raw2018: {}   in /kaggle/input: {}".format(
    len(_have), len(_in_input)))
if len(_have) < 2 and len(_in_input) < 2:
    print("  downloading from AWS (needs Internet ON)...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install",
                        "-q", "awscli"], check=False)
        for f in WANT18:
            if os.path.exists(os.path.join(RAW2018, f)):
                continue
            print("   ", f)
            subprocess.run(
                ["aws", "s3", "cp", "--no-sign-request",
                 "{}/{}".format(S3, f), RAW2018 + "/"],
                check=False)
    except Exception as _e:
        print("  download failed:", _e)
    print("  now present:", os.listdir(RAW2018))
else:
    print("  already available, skipping download")


# ===================================================
# SECTION 6 : discover, resolve, load
# ===================================================

SEARCH_ROOTS = [INPUT_DIR, RAW2018]
PATH_OVERRIDE = {}

RAW_FIELDS = {
    "duration": ["Flow Duration"],
    "fwd_pkts": ["Total Fwd Packets", "Tot Fwd Pkts",
                 "Total Fwd Packet"],
    "bwd_pkts": ["Total Backward Packets", "Tot Bwd Pkts",
                 "Total Bwd packets"],
    "fwd_bytes": ["Total Length of Fwd Packets",
                  "TotLen Fwd Pkts",
                  "Fwd Packets Length Total",
                  "Total Length of Fwd Packet"],
    "bwd_bytes": ["Total Length of Bwd Packets",
                  "TotLen Bwd Pkts",
                  "Bwd Packets Length Total"],
    "fwd_len_mean": ["Fwd Packet Length Mean",
                     "Fwd Pkt Len Mean"],
    "fwd_len_max": ["Fwd Packet Length Max",
                    "Fwd Pkt Len Max"],
    "fwd_len_min": ["Fwd Packet Length Min",
                    "Fwd Pkt Len Min"],
    "fwd_len_std": ["Fwd Packet Length Std",
                    "Fwd Pkt Len Std"],
    "bwd_len_mean": ["Bwd Packet Length Mean",
                     "Bwd Pkt Len Mean"],
    "flow_byts_s": ["Flow Bytes/s", "Flow Byts/s"],
    "flow_pkts_s": ["Flow Packets/s", "Flow Pkts/s"],
    "flow_iat_mean": ["Flow IAT Mean"],
    "flow_iat_std": ["Flow IAT Std"],
    "flow_iat_max": ["Flow IAT Max"],
    "flow_iat_min": ["Flow IAT Min"],
    "fwd_iat_tot": ["Fwd IAT Total", "Fwd IAT Tot"],
    "fwd_iat_mean": ["Fwd IAT Mean"],
    "fwd_iat_std": ["Fwd IAT Std"],
    "fwd_iat_max": ["Fwd IAT Max"],
    "fwd_iat_min": ["Fwd IAT Min"],
    "bwd_iat_tot": ["Bwd IAT Total", "Bwd IAT Tot"],
    "bwd_iat_mean": ["Bwd IAT Mean"],
    "bwd_iat_std": ["Bwd IAT Std"],
    "bwd_iat_max": ["Bwd IAT Max"],
    "bwd_iat_min": ["Bwd IAT Min"],
    "active_mean": ["Active Mean"],
    "active_std": ["Active Std"],
    "idle_mean": ["Idle Mean"],
    "idle_std": ["Idle Std"],
}
OPTIONAL_FIELDS = {
    "dst_port": ["Destination Port", "Dst Port"],
    "protocol": ["Protocol"],
    "timestamp": ["Timestamp"],
}
RAW_NAMES = list(RAW_FIELDS.keys())


def _norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def resolve_columns(columns):
    lut = {}
    for c in columns:
        lut.setdefault(_norm(c), c)
    mp = {}
    miss = []
    for canon, cands in RAW_FIELDS.items():
        hit = None
        for c in cands:
            if _norm(c) in lut:
                hit = lut[_norm(c)]
                break
        if hit is None:
            miss.append(canon)
        else:
            mp[canon] = hit
    for canon, cands in OPTIONAL_FIELDS.items():
        for c in cands:
            if _norm(c) in lut:
                mp[canon] = lut[_norm(c)]
                break
    lab = None
    for c in columns:
        if _norm(c) == "label":
            lab = c
            break
    if lab is None:
        miss.append("label")
    else:
        mp["label"] = lab
    return mp, miss


def classify_label(raw):
    n = _norm(raw)
    if n in ("benign", "normal"):
        return "benign"
    if "slowloris" in n:
        return "slowloris"
    if "slowhttptest" in n:
        return "slowhttptest"
    return "other_attack"


print("")
print("=" * 62)
print("SECTION 6 : load")
print("=" * 62)

ALL = []
for _root in SEARCH_ROOTS:
    if os.path.isdir(_root):
        ALL += glob.glob(os.path.join(_root, "**", "*.csv"),
                         recursive=True)
ALL = sorted(set(ALL))
print("  csv files found:", len(ALL))
for _p in ALL[:40]:
    print("    {:>7.0f}M  {}".format(
        os.path.getsize(_p) / 1e6, _p))


def _find(*needles):
    return [p for p in ALL
            if all(n in p.lower() for n in needles)]


CAND = {
    "2017_wednesday": _find("wednesday"),
    "2017_monday": _find("monday"),
    "2018_thursday_15": (_find("15-02-2018") +
                         _find("02-15-2018")),
    "2018_friday_16": (_find("16-02-2018") +
                       _find("02-16-2018")),
}
for _r, _p in PATH_OVERRIDE.items():
    CAND[_r] = [_p]
print("")
print("  role assignment")
for _r, _ps in CAND.items():
    print("    {:<18} {}".format(
        _r, os.path.basename(_ps[0]) if _ps else "not found"))


def load_role(role, path):
    print("")
    print("  === {} : {} ===".format(
        role, os.path.basename(path)))
    cols = list(pd.read_csv(path, nrows=1).columns)
    mp, miss = resolve_columns(cols)
    print("    {} columns, unresolved: {}".format(
        len(cols), miss or "none"))
    if miss:
        print("    columns:", [repr(c) for c in cols])
        return None
    for k in ("dst_port", "timestamp", "protocol"):
        print("    {:<10}: {}".format(
            k, "present" if k in mp else "absent"))
    use = [mp[f] for f in RAW_NAMES] + [mp["label"]]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    n0 = len(df)
    df = df[df[mp["label"]].astype(str).map(_norm) != "label"]
    fam = df[mp["label"]].map(classify_label)
    print("    labels:", dict(fam.value_counts()))
    keep = fam.isin(("benign", "slowloris", "slowhttptest"))
    df = df[keep]
    fam = fam[keep]
    X = df[[mp[f] for f in RAW_NAMES]].apply(
        pd.to_numeric, errors="coerce")
    X.columns = RAW_NAMES
    A = X.to_numpy(dtype=np.float64)
    ok = np.isfinite(A).all(1) & (A >= 0).all(1)
    X = X[ok].reset_index(drop=True)
    fam = fam[ok].reset_index(drop=True)
    dup = X.duplicated(keep="first")
    X = X[~dup].reset_index(drop=True)
    fam = fam[~dup].reset_index(drop=True)
    print("    {:,} -> clean {:,} (bad {:,}, dup {:,})".format(
        n0, len(X), int((~ok).sum()), int(dup.sum())))
    print("    final:", dict(fam.value_counts()))
    return {"X": X, "family": fam, "path": path, "mapping": mp}


DATA = {}
for _r, _ps in CAND.items():
    if not _ps:
        continue
    try:
        _d = load_role(_r, _ps[0])
        if _d is not None:
            DATA[_r] = _d
    except Exception as _e:
        print("    FAILED {}: {}: {}".format(
            _r, type(_e).__name__, str(_e)[:200]))

print("")
print("  loaded roles:", list(DATA.keys()) or "none")
HAS_2018 = "2018_thursday_15" in DATA
HAS_2017 = "2017_wednesday" in DATA
if not HAS_2017:
    print("  CICIDS2017 NOT ATTACHED -> sections 13-16 skip.")
    print("  Add Input > Datasets > search cicids2017")


# ===================================================
# SECTION 7 : cache
# ===================================================

print("")
print("=" * 62)
print("SECTION 7 : cache")
print("=" * 62)
for _r, _d in DATA.items():
    _p = os.path.join(PROJ, "cache_{}.parquet".format(_r))
    _o = _d["X"].copy()
    _o["_family"] = _d["family"].values
    _o.to_parquet(_p, index=False)
    print("  wrote {}  {}".format(os.path.basename(_p),
                                  _o.shape))


# ===================================================
# SECTION 8 : invariant transform
# ===================================================

MTU = 1500.0
EPS = 1e-9


def _safe(num, den, lo=-1e6, hi=1e6):
    a = np.asarray(num, float)
    b = np.asarray(den, float) + EPS
    out = np.divide(a, b)
    out = np.nan_to_num(out, nan=0.0, posinf=hi, neginf=lo)
    return np.clip(out, lo, hi)


G_TIME = ["flow_iat_cv", "fwd_iat_cv", "bwd_iat_cv",
          "iat_min_over_mean", "iat_max_over_mean",
          "fwd_iat_share", "bwd_iat_share",
          "idle_share", "active_share", "idle_over_iat"]
G_VOL = ["fwd_len_over_mtu", "bwd_over_fwd_bytes",
         "bwd_over_fwd_pkts", "fwd_len_cv",
         "fwd_len_range_over_mean", "payload_fill"]
G_SCALE = ["log_fwd_pkts", "log_bwd_pkts", "log_byts_per_s"]

DIM_GROUPS = {"timing_shape": G_TIME,
              "volume_shape": G_VOL,
              "scale": G_SCALE}
DIM_FEATURES = G_TIME + G_VOL + G_SCALE
RETIMING_SENSITIVE = {"log_byts_per_s"}


def build_dimensionless(X):
    d = {c: X[c].to_numpy(dtype=np.float64) for c in RAW_NAMES}
    npk = d["fwd_pkts"] + d["bwd_pkts"]
    f = {}
    f["flow_iat_cv"] = _safe(d["flow_iat_std"],
                             d["flow_iat_mean"])
    f["fwd_iat_cv"] = _safe(d["fwd_iat_std"], d["fwd_iat_mean"])
    f["bwd_iat_cv"] = _safe(d["bwd_iat_std"], d["bwd_iat_mean"])
    f["iat_min_over_mean"] = _safe(d["flow_iat_min"],
                                   d["flow_iat_mean"])
    f["iat_max_over_mean"] = _safe(d["flow_iat_max"],
                                   d["flow_iat_mean"])
    f["fwd_iat_share"] = _safe(d["fwd_iat_tot"], d["duration"])
    f["bwd_iat_share"] = _safe(d["bwd_iat_tot"], d["duration"])
    f["idle_share"] = _safe(d["idle_mean"], d["duration"])
    f["active_share"] = _safe(d["active_mean"], d["duration"])
    f["idle_over_iat"] = _safe(d["idle_mean"],
                               d["flow_iat_mean"])
    f["fwd_len_over_mtu"] = np.clip(
        d["fwd_len_mean"] / MTU, 0, 10)
    f["bwd_over_fwd_bytes"] = _safe(d["bwd_bytes"],
                                    d["fwd_bytes"])
    f["bwd_over_fwd_pkts"] = _safe(d["bwd_pkts"],
                                   d["fwd_pkts"])
    f["fwd_len_cv"] = _safe(d["fwd_len_std"],
                            d["fwd_len_mean"])
    f["fwd_len_range_over_mean"] = _safe(
        d["fwd_len_max"] - d["fwd_len_min"], d["fwd_len_mean"])
    f["payload_fill"] = _safe(d["fwd_bytes"] + d["bwd_bytes"],
                              np.maximum(npk, 1) * MTU)
    f["log_fwd_pkts"] = np.log1p(np.clip(d["fwd_pkts"], 0, None))
    f["log_bwd_pkts"] = np.log1p(np.clip(d["bwd_pkts"], 0, None))
    f["log_byts_per_s"] = np.log1p(
        np.clip(d["flow_byts_s"], 0, None))
    M = np.column_stack([f[c] for c in DIM_FEATURES])
    M = M.astype(np.float32)
    assert np.isfinite(M).all(), "non-finite in transform"
    return M, list(DIM_FEATURES)


def build_raw(X):
    """Paper 1/2 baseline: log1p of the raw magnitudes.
    Retains the memorisable timing constants on purpose."""
    A = X[RAW_NAMES].to_numpy(dtype=np.float64)
    M = np.log1p(np.clip(A, 0, None)).astype(np.float32)
    return M, list(RAW_NAMES)


FEATURE_SETS = {
    "invariant19": (build_dimensionless, DIM_FEATURES),
    "raw30": (build_raw, RAW_NAMES),
}

TIME_COLS = ["duration", "flow_iat_mean", "flow_iat_std",
             "flow_iat_max", "flow_iat_min", "fwd_iat_tot",
             "fwd_iat_mean", "fwd_iat_std", "fwd_iat_max",
             "fwd_iat_min", "bwd_iat_tot", "bwd_iat_mean",
             "bwd_iat_std", "bwd_iat_max", "bwd_iat_min",
             "active_mean", "active_std", "idle_mean",
             "idle_std"]


def retime(X, k):
    Y = X.copy()
    for c in TIME_COLS:
        Y[c] = Y[c] * k
    Y["flow_byts_s"] = Y["flow_byts_s"] / k
    Y["flow_pkts_s"] = Y["flow_pkts_s"] / k
    return Y


def cluster_width(v):
    v = np.asarray(v, float)
    med = np.median(v)
    if abs(med) < EPS:
        return NAN
    return float((np.percentile(v, 90) -
                  np.percentile(v, 10)) / abs(med))


print("")
print("=" * 62)
print("SECTION 8 : feature sets")
print("=" * 62)
print("  invariant19:", len(DIM_FEATURES), "features")
print("  raw30      :", len(RAW_NAMES), "features (baseline)")
print("  groups:", {g: len(v) for g, v in DIM_GROUPS.items()})
assert len(DIM_FEATURES) == 19
_rg = np.random.default_rng(0)
_syn = pd.DataFrame({c: _rg.uniform(1, 1e7, 500)
                     for c in RAW_NAMES})
_m0, _ = build_dimensionless(_syn)
_m2, _ = build_dimensionless(retime(_syn, 3.7))
_bad = [f for i, f in enumerate(DIM_FEATURES)
        if f not in RETIMING_SENSITIVE
        and np.abs(_m2[:, i] - _m0[:, i]).max() >= 1e-3]
print("  synthetic invariance:", "OK" if not _bad else _bad)
assert not _bad


# ===================================================
# SECTION 9 : invariance proof on real data
# ===================================================

print("")
print("=" * 62)
print("SECTION 9 : invariance on real data")
print("=" * 62)
if DATA:
    _role = ("2018_thursday_15" if HAS_2018
             else list(DATA.keys())[0])
    _S = DATA[_role]["X"].sample(
        min(3000, len(DATA[_role]["X"])),
        random_state=SPLIT_SEED)
    _M0, _ = build_dimensionless(_S)
    _R0, _ = build_raw(_S)
    _wi = {}
    _wr = {}
    for _k in (0.25, 0.5, 2.0, 4.0):
        _Sr = retime(_S, _k)
        _Mk, _ = build_dimensionless(_Sr)
        _Rk, _ = build_raw(_Sr)
        for _i, _f in enumerate(DIM_FEATURES):
            _wi[_f] = max(_wi.get(_f, 0.0), float(
                np.abs(_Mk[:, _i] - _M0[:, _i]).max()))
        for _i, _f in enumerate(RAW_NAMES):
            _wr[_f] = max(_wr.get(_f, 0.0), float(
                np.abs(_Rk[:, _i] - _R0[:, _i]).max()))
    print("  invariant19, max|delta| over k in 0.25..4")
    for _f in DIM_FEATURES:
        _tag = ("sensitive (by design)"
                if _f in RETIMING_SENSITIVE
                else ("OK" if _wi[_f] < 1e-3
                      else "NOT INVARIANT <-- BUG"))
        print("    {:<26} {:.3e}  {}".format(_f, _wi[_f], _tag))
    assert not [f for f in DIM_FEATURES
                if f not in RETIMING_SENSITIVE
                and _wi[f] >= 1e-3]
    _nmoved = sum(1 for f in RAW_NAMES if _wr[f] >= 1e-3)
    print("  raw30 baseline: {}/{} features move".format(
        _nmoved, len(RAW_NAMES)))
    print("  invariant19   : {}/{} features move".format(
        len(RETIMING_SENSITIVE), len(DIM_FEATURES)))
else:
    print("  no data, skipped")


# ===================================================
# SECTION 10 : degeneracy audit
# ===================================================

def degeneracy_audit(path, mp):
    use = [mp[f] for f in RAW_NAMES] + [mp["label"]]
    d = pd.read_csv(path, usecols=use, low_memory=False)
    d = d[d[mp["label"]].astype(str).map(_norm) != "label"]
    lab = d[mp["label"]].astype(str)
    X = d[[mp[c] for c in RAW_NAMES]].apply(
        pd.to_numeric, errors="coerce")
    X.columns = RAW_NAMES
    ok = np.isfinite(X.to_numpy(np.float64)).all(1)
    X = X[ok].reset_index(drop=True)
    lab = lab[ok].reset_index(drop=True)
    print("  {:<32} {:>9} {:>9} {:>8}".format(
        "label", "rows", "distinct", "copies"))
    for L in lab.unique():
        s = X[lab == L]
        keys = pd.Series([tuple(r) for r in
                          s.to_numpy(np.float64)])
        nd = keys.nunique()
        print("  {:<32} {:>9,} {:>9,} {:>8.1f}".format(
            str(L)[:32], len(s), nd, len(s) / max(nd, 1)))


print("")
print("=" * 62)
print("SECTION 10 : degeneracy audit")
print("=" * 62)
for _r in ("2017_wednesday", "2018_thursday_15",
           "2018_friday_16"):
    if _r in DATA:
        print("")
        print("  ===", _r, "===")
        try:
            degeneracy_audit(DATA[_r]["path"],
                             DATA[_r]["mapping"])
        except Exception as _e:
            print("   failed:", _e)


# ===================================================
# SECTION 11 : model
# ===================================================

def build_group_indices(features, groups):
    idx = {g: [features.index(f) for f in gf]
           for g, gf in groups.items()}
    flat = sorted(i for v in idx.values() for i in v)
    assert flat == list(range(len(features)))
    return idx


GROUP_IDX = build_group_indices(DIM_FEATURES, DIM_GROUPS)
GROUP_NAMES = list(DIM_GROUPS.keys())


class FGSAN(nn.Module):
    def __init__(self, group_idx, emb_dim=32, n_heads=4,
                 dropout=0.3, n_classes=2):
        super().__init__()
        self.group_names = list(group_idx.keys())
        self.group_idx = group_idx
        self.proj = nn.ModuleList([
            nn.Linear(len(group_idx[g]), emb_dim)
            for g in self.group_names])
        self.attn = nn.MultiheadAttention(
            emb_dim, n_heads, dropout=dropout,
            batch_first=True)
        self.norm = nn.LayerNorm(emb_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(emb_dim * len(self.group_names), 64),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_classes))
        self.last_attn = None

    def _tokens(self, x):
        toks = []
        for k, g in enumerate(self.group_names):
            cols = torch.as_tensor(self.group_idx[g],
                                   device=x.device,
                                   dtype=torch.long)
            toks.append(self.proj[k](x.index_select(1, cols)))
        return torch.stack(toks, dim=1)

    def forward(self, x):
        h = self._tokens(x)
        a, w = self.attn(h, h, h, need_weights=True)
        self.last_attn = w.detach()
        h = self.norm(h + self.drop(a))
        return self.head(h.flatten(1))


class NoAttnFGSAN(FGSAN):
    def forward(self, x):
        return self.head(self.norm(self._tokens(x)).flatten(1))


class PlainMLP(nn.Module):
    def __init__(self, d_in, hidden=48, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def make_model(kind, cfg, d_in=None):
    if kind == "fgsan":
        return FGSAN(GROUP_IDX, cfg.emb_dim, cfg.n_heads,
                     cfg.dropout)
    if kind == "fgsan_noattn":
        return NoAttnFGSAN(GROUP_IDX, cfg.emb_dim,
                           cfg.n_heads, cfg.dropout)
    if kind == "mlp":
        return PlainMLP(d_in or len(DIM_FEATURES), 48,
                        cfg.dropout)
    raise ValueError("unknown model " + str(kind))


def n_params(m):
    return sum(p.numel() for p in m.parameters()
               if p.requires_grad)


print("")
print("=" * 62)
print("SECTION 11 : model")
print("=" * 62)
_cfg = TrainConfig()
set_seed(1)
for _k in ("fgsan", "fgsan_noattn", "mlp"):
    _m = make_model(_k, _cfg)
    _o = _m(torch.randn(8, len(DIM_FEATURES)))
    print("  {:<14} params={:6d} out={}".format(
        _k, n_params(_m), tuple(_o.shape)))
    assert _o.shape == (8, 2)


# ===================================================
# SECTION 12 : re-timing augmentation
# ===================================================

RETIME_IDX = [i for i, f in enumerate(DIM_FEATURES)
              if f in RETIMING_SENSITIVE]
RETIME_LOG_K = (math.log(0.3), math.log(3.0))


def make_retime_aug(idx=None, log_k=RETIME_LOG_K,
                    scaler_scale=None):
    idx = RETIME_IDX if idx is None else idx
    lo, hi = log_k

    def aug(x, y, gen):
        if not idx:
            return x
        u = torch.rand(x.shape[0], 1, device=x.device,
                       generator=gen)
        logk = lo + (hi - lo) * u
        out = x.clone()
        for j in idx:
            s = (1.0 if scaler_scale is None
                 else float(scaler_scale[j]))
            out[:, j] = out[:, j] - (logk[:, 0] / s)
        return out
    return aug


print("")
print("=" * 62)
print("SECTION 12 : augmentation")
print("=" * 62)
print("  sensitive idx:", RETIME_IDX)
print("  k range: {:.2f} to {:.2f}".format(
    math.exp(RETIME_LOG_K[0]), math.exp(RETIME_LOG_K[1])))
_aug = make_retime_aug()
_g = torch.Generator().manual_seed(0)
_o = _aug(torch.zeros(6, len(DIM_FEATURES)),
          torch.zeros(6, dtype=torch.long), _g)
_moved = [DIM_FEATURES[j] for j in range(len(DIM_FEATURES))
          if float(_o[:, j].abs().max()) > 1e-9]
print("  moved:", _moved)
assert set(_moved) == RETIMING_SENSITIVE


# ===================================================
# SECTION 13 : splits
# ===================================================

EVAL_PREVALENCE = 0.05
TARGET_FPR = 0.001
SRC_ROLE = "2017_wednesday"
TGT_ROLE = "2018_thursday_15"
SRC_FAMS = ("slowloris", "slowhttptest")
TGT_FAMS = ("slowloris",)


def fit_scaler(M):
    mu = M.mean(axis=0)
    sd = M.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return {"mean": mu.astype(np.float64),
            "scale": sd.astype(np.float64)}


def apply_scaler(sc, M):
    out = (np.asarray(M, np.float64) - sc["mean"]) / sc["scale"]
    return np.clip(out, -20, 20).astype(np.float32)


print("")
print("=" * 62)
print("SECTION 13 : splits")
print("=" * 62)
READY = HAS_2017 and HAS_2018
SPLIT = {}
if not READY:
    print("  SKIPPED. have:", list(DATA.keys()))
else:
    _ds = DATA[SRC_ROLE]
    _fs = _ds["family"].to_numpy()
    _ks = np.isin(_fs, ("benign",) + SRC_FAMS)
    Xr_src_all = _ds["X"][_ks].reset_index(drop=True)
    y_src_all = (_fs[_ks] != "benign").astype(np.int64)
    fam_src_all = _fs[_ks]

    _dt = DATA[TGT_ROLE]
    _ft = _dt["family"].to_numpy()
    _kt = np.isin(_ft, ("benign",) + TGT_FAMS)
    Xr_tgt_all = _dt["X"][_kt].reset_index(drop=True)
    y_tgt_all = (_ft[_kt] != "benign").astype(np.int64)

    print("  source {:,} rows {:,} attack".format(
        len(y_src_all), int(y_src_all.sum())))
    print("  target {:,} rows {:,} attack".format(
        len(y_tgt_all), int(y_tgt_all.sum())))

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(y_src_all))
    n_tr = int(0.60 * len(perm))
    n_va = int(0.20 * len(perm))
    idx_tr = perm[:n_tr]
    idx_va = perm[n_tr:n_tr + n_va]
    idx_te = perm[n_tr + n_va:]

    sl = fam_src_all[idx_te] == "slowloris"
    src_te_atk = idx_te[(y_src_all[idx_te] == 1) & sl]
    src_te_ben = idx_te[y_src_all[idx_te] == 0]
    n_cap = min(len(src_te_atk), int(y_tgt_all.sum()))
    n_ben = int(round(n_cap * (1 - EVAL_PREVALENCE) /
                      EVAL_PREVALENCE))
    print("  matched eval: {:,} atk + {:,} ben".format(
        n_cap, n_ben))
    assert len(src_te_ben) >= n_ben, "not enough src benign"
    assert int((y_tgt_all == 0).sum()) >= n_ben

    r2 = np.random.default_rng(SPLIT_SEED + 1)
    sel_s = np.concatenate([
        r2.choice(src_te_atk, n_cap, False),
        r2.choice(src_te_ben, n_ben, False)])
    r2.shuffle(sel_s)
    t_atk = np.flatnonzero(y_tgt_all == 1)
    t_ben = np.flatnonzero(y_tgt_all == 0)
    sel_t = np.concatenate([
        r2.choice(t_atk, n_cap, False),
        r2.choice(t_ben, n_ben, False)])
    r2.shuffle(sel_t)

    y_train = y_src_all[idx_tr]
    y_val = y_src_all[idx_va]
    y_eval_src = y_src_all[sel_s]
    y_eval_tgt = y_tgt_all[sel_t]
    Xr_eval_src = Xr_src_all.iloc[sel_s].reset_index(drop=True)
    Xr_eval_tgt = Xr_tgt_all.iloc[sel_t].reset_index(drop=True)

    for fs_name, (fn, feats) in FEATURE_SETS.items():
        M_src, _ = fn(Xr_src_all)
        M_tgt, _ = fn(Xr_tgt_all)
        sc = fit_scaler(M_src[idx_tr])
        SPLIT[fs_name] = {
            "scaler": sc, "features": feats,
            "X_train": apply_scaler(sc, M_src[idx_tr]),
            "X_val": apply_scaler(sc, M_src[idx_va]),
            "X_eval_src": apply_scaler(sc, M_src[sel_s]),
            "X_eval_tgt": apply_scaler(sc, M_tgt[sel_t]),
        }
        print("  {:<12} train {} val {} eval {}".format(
            fs_name, SPLIT[fs_name]["X_train"].shape,
            SPLIT[fs_name]["X_val"].shape,
            SPLIT[fs_name]["X_eval_tgt"].shape))
    assert y_val.sum() > 0
    assert y_eval_src.sum() == y_eval_tgt.sum()
    print("  train {:.2%} atk, eval prev {:.3%}".format(
        float(y_train.mean()), float(y_eval_tgt.mean())))


# ===================================================
# SECTION 14 : train and evaluate
# ===================================================

ARMS = [
    ("fgsan", "invariant19", "retime"),
    ("fgsan", "invariant19", "none"),
    ("fgsan_noattn", "invariant19", "none"),
    ("mlp", "invariant19", "none"),
    ("mlp", "raw30", "none"),
]
TREE_ARMS = [("random_forest", "invariant19"),
             ("random_forest", "raw30")]
if HAS_XGB:
    TREE_ARMS += [("xgboost", "invariant19"),
                  ("xgboost", "raw30")]


def eval_and_store(scorer, base, Xe, ye, val_scores,
                   do_boot=True):
    sc = scorer(Xe)
    for mode in THRESHOLD_MODES:
        thr = resolve_threshold(
            mode, src_val_y=y_val, src_val_score=val_scores,
            tgt_y=ye, tgt_score=sc, target_fpr=TARGET_FPR)
        m = compute_metrics(ye, sc, thr, "full")
        row = dict(base)
        row["threshold_mode"] = mode
        row["eval_prevalence"] = EVAL_PREVALENCE
        row["target_fpr"] = TARGET_FPR
        boot = None
        if do_boot and mode == "matched_fpr":
            fm, flo, fhi = bootstrap_ci(ye, sc, thr, "fnr", 1000)
            am, alo, ahi = bootstrap_ci(ye, sc, thr,
                                        "auc_pr", 1000)
            boot = {"fnr_boot_mean": fm, "fnr_boot_lo": flo,
                    "fnr_boot_hi": fhi, "aucpr_boot_mean": am,
                    "aucpr_boot_lo": alo, "aucpr_boot_hi": ahi}
        append_result_once(metrics_to_row(m, row, boot))


print("")
print("=" * 62)
print("SECTION 14 : train and evaluate")
print("=" * 62)
if not READY:
    print("  SKIPPED (no CICIDS2017)")
else:
    snapshot_results("pre_train")
    cfg = TrainConfig()
    cfg.epochs = 30
    t0 = time.time()

    for kind, fset, augname in ARMS:
        S = SPLIT[fset]
        aug = (make_retime_aug(
            scaler_scale=S["scaler"]["scale"])
            if augname == "retime" else None)
        for seed in RUN_SEEDS:
            probe = {"model": kind, "feature_set": fset,
                     "augmentation": augname, "seed": seed,
                     "train_dataset": "cicids2017",
                     "eval_dataset": "cse_cic_ids2018",
                     "attack_family": "slowloris",
                     "stratum": "all",
                     "threshold_mode": "matched_fpr",
                     "eval_type": "full",
                     "displacement_factor": 1.0,
                     "retiming_factor": 1.0}
            if result_exists(probe):
                continue
            print("  train {}/{}/{}/s{}".format(
                kind, fset, augname, seed))
            set_seed(seed)
            model = make_model(kind, cfg,
                               d_in=S["X_train"].shape[1])
            model, info = train_model(
                model, S["X_train"], y_train,
                S["X_val"], y_val, cfg,
                augment_fn=aug, verbose=False)
            vsc = predict_probs(model, S["X_val"])
            torch.save(model.state_dict(), os.path.join(
                CKPT, "{}_{}_{}_s{}.pt".format(
                    kind, fset, augname, seed)))

            def scorer(Z, _m=model):
                return predict_probs(_m, Z)

            for ds, Xe, ye in (
                    ("cicids2017", S["X_eval_src"], y_eval_src),
                    ("cse_cic_ids2018", S["X_eval_tgt"],
                     y_eval_tgt)):
                base = {"model": kind, "feature_set": fset,
                        "augmentation": augname, "seed": seed,
                        "train_dataset": "cicids2017",
                        "eval_dataset": ds,
                        "attack_family": "slowloris",
                        "stratum": "all",
                        "displacement_factor": 1.0,
                        "retiming_factor": 1.0,
                        "best_epoch": info["best_epoch"],
                        "epochs_run": info["epochs_run"]}
                eval_and_store(scorer, base, Xe, ye, vsc)
            del model
            gc.collect()

    for kind, fset in TREE_ARMS:
        S = SPLIT[fset]
        for seed in RUN_SEEDS:
            probe = {"model": kind, "feature_set": fset,
                     "augmentation": "none", "seed": seed,
                     "train_dataset": "cicids2017",
                     "eval_dataset": "cse_cic_ids2018",
                     "attack_family": "slowloris",
                     "stratum": "all",
                     "threshold_mode": "matched_fpr",
                     "eval_type": "full",
                     "displacement_factor": 1.0,
                     "retiming_factor": 1.0}
            if result_exists(probe):
                continue
            print("  train {}/{}/s{}".format(kind, fset, seed))
            set_seed(seed)
            if kind == "random_forest":
                clf = RandomForestClassifier(
                    n_estimators=300, random_state=seed,
                    n_jobs=-1)
            else:
                clf = XGBClassifier(
                    n_estimators=300, max_depth=6,
                    learning_rate=0.1, subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=seed, n_jobs=-1)
            clf.fit(S["X_train"], y_train)
            vsc = clf.predict_proba(S["X_val"])[:, 1]
            with open(os.path.join(CKPT, "{}_{}_s{}.pkl".format(
                    kind, fset, seed)), "wb") as fh:
                pickle.dump(clf, fh)

            def scorer(Z, _c=clf):
                return _c.predict_proba(Z)[:, 1]

            for ds, Xe, ye in (
                    ("cicids2017", S["X_eval_src"], y_eval_src),
                    ("cse_cic_ids2018", S["X_eval_tgt"],
                     y_eval_tgt)):
                base = {"model": kind, "feature_set": fset,
                        "augmentation": "none", "seed": seed,
                        "train_dataset": "cicids2017",
                        "eval_dataset": ds,
                        "attack_family": "slowloris",
                        "stratum": "all",
                        "displacement_factor": 1.0,
                        "retiming_factor": 1.0}
                eval_and_store(scorer, base, Xe, ye, vsc)
            del clf
            gc.collect()

    print("  done in {:.1f} min, rows={}".format(
        (time.time() - t0) / 60, len(load_results())))
    snapshot_results("post_train")


# ===================================================
# SECTION 15 : results tables
# ===================================================

print("")
print("=" * 62)
print("SECTION 15 : results")
print("=" * 62)
_df = load_results()
if len(_df) == 0:
    print("  no results yet")
else:
    for _mode in ("matched_fpr", "src_cal"):
        _d = _df[_df["threshold_mode"] == _mode]
        if len(_d) == 0:
            continue
        print("")
        print("  === threshold mode:", _mode, "===")
        print("  {:<14} {:<12} {:<8} {:<9} {:>7} {:>7} "
              "{:>7} {:>7}".format(
                  "model", "features", "aug", "eval",
                  "auc_pr", "fnr", "fpr", "f1"))
        for kk, sub in _d.groupby(
                ["model", "feature_set", "augmentation",
                 "eval_dataset"]):
            m, fs, a, e = kk
            print("  {:<14} {:<12} {:<8} {:<9} {:7.4f} "
                  "{:7.4f} {:7.4f} {:7.4f}".format(
                      m[:14], fs[:12], a[:8], e[:9],
                      sub["auc_pr"].mean(), sub["fnr"].mean(),
                      sub["benign_fpr"].mean(),
                      sub["f1"].mean()))

    _d = _df[(_df["threshold_mode"] == "matched_fpr") &
             (_df["eval_dataset"] == "cse_cic_ids2018")]
    if len(_d):
        print("")
        print("  TARGET FNR, bootstrap CI over eval flows")
        for kk, sub in _d.groupby(
                ["model", "feature_set", "augmentation"]):
            print("    {:<14} {:<12} {:<8} {:.4f} "
                  "[{:.4f}, {:.4f}]".format(
                      kk[0][:14], kk[1][:12], kk[2][:8],
                      sub["fnr_boot_mean"].mean(),
                      sub["fnr_boot_lo"].mean(),
                      sub["fnr_boot_hi"].mean()))


# ===================================================
# SECTION 16 : displacement tolerance curve
# ===================================================

DISP_GRID = [0.5, 0.75, 0.9, 0.95, 0.99, 1.0,
             1.01, 1.05, 1.1, 1.25, 1.5, 2.0]

print("")
print("=" * 62)
print("SECTION 16 : displacement tolerance")
print("=" * 62)
if not READY:
    print("  SKIPPED (no CICIDS2017)")
else:
    atk_mask = y_eval_tgt == 1
    Xr_atk = Xr_eval_tgt[atk_mask].reset_index(drop=True)
    print("  displacing {:,} target attack flows".format(
        len(Xr_atk)))
    print("  detection rate at the src_cal threshold")
    print("  {:<28}".format("model/features/aug") +
          "".join("{:>7.2f}".format(k) for k in DISP_GRID))

    _seed = RUN_SEEDS[0]
    _cfgd = TrainConfig()
    curves = {}
    for kind, fset, augname in ARMS:
        p = os.path.join(CKPT, "{}_{}_{}_s{}.pt".format(
            kind, fset, augname, _seed))
        if not os.path.exists(p):
            continue
        S = SPLIT[fset]
        fn = FEATURE_SETS[fset][0]
        set_seed(_seed)
        mdl = make_model(kind, _cfgd,
                         d_in=S["X_train"].shape[1])
        mdl.load_state_dict(torch.load(p, map_location=DEVICE))
        mdl = mdl.to(DEVICE)
        vsc = predict_probs(mdl, S["X_val"])
        thr = calibrate_threshold_at_fpr(
            y_val, vsc, TARGET_FPR, warn=False)
        row = []
        for k in DISP_GRID:
            M, _ = fn(retime(Xr_atk, k))
            Z = apply_scaler(S["scaler"], M)
            row.append(float(
                (predict_probs(mdl, Z) >= thr).mean()))
        tag = "{}/{}/{}".format(kind, fset, augname)
        curves[tag] = row
        print("  {:<28}".format(tag[:28]) +
              "".join("{:>7.3f}".format(v) for v in row))
        del mdl
        gc.collect()

    for kind, fset in TREE_ARMS:
        p = os.path.join(CKPT, "{}_{}_s{}.pkl".format(
            kind, fset, _seed))
        if not os.path.exists(p):
            continue
        S = SPLIT[fset]
        fn = FEATURE_SETS[fset][0]
        with open(p, "rb") as fh:
            clf = pickle.load(fh)
        vsc = clf.predict_proba(S["X_val"])[:, 1]
        thr = calibrate_threshold_at_fpr(
            y_val, vsc, TARGET_FPR, warn=False)
        row = []
        for k in DISP_GRID:
            M, _ = fn(retime(Xr_atk, k))
            Z = apply_scaler(S["scaler"], M)
            row.append(float(
                (clf.predict_proba(Z)[:, 1] >= thr).mean()))
        tag = "{}/{}/none".format(kind, fset)
        curves[tag] = row
        print("  {:<28}".format(tag[:28]) +
              "".join("{:>7.3f}".format(v) for v in row))
        del clf
        gc.collect()

    with open(os.path.join(PROJ, "tables",
                           "displacement.json"), "w") as fh:
        json.dump({"grid": DISP_GRID, "curves": curves}, fh,
                  indent=2)
    print("")
    print("  tolerance width = span of k where detection")
    print("  stays above 0.9. Wider is better. This is the")
    print("  headline figure.")
    for tag, row in curves.items():
        ok = [DISP_GRID[i] for i, v in enumerate(row)
              if v >= 0.9]
        if ok:
            print("    {:<28} k in [{:.2f}, {:.2f}]".format(
                tag[:28], min(ok), max(ok)))
        else:
            print("    {:<28} never above 0.9".format(tag[:28]))


# ===================================================
# SECTION 17 : summary
# ===================================================

print("")
print("=" * 62)
print("SECTION 17 : summary")
print("=" * 62)
print("  data roles     :", list(DATA.keys()))
print("  ready to train :", READY)
print("  results rows   :", len(load_results()))
print("  project dir    :", PROJ)
if READY:
    log_ledger("P3-010 RUN", [
        "arms: {}".format(len(ARMS) + len(TREE_ARMS)),
        "seeds: {}".format(RUN_SEEDS),
        "rows: {}".format(len(load_results())),
    ])
    print("  SAVE VERSION now to keep results.csv.")
else:
    print("  attach CICIDS2017 and re-run.")
print("=" * 62)