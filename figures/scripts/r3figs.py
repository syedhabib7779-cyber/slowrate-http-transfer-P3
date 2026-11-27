import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

T, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
NAVY, BLUE, LB, RED, ORANGE, GREY, GREEN = "#1f4e79", "#5a8fc7", "#9dc3e6", "#c0504d", "#e39b3b", "#6b6b6b", "#3d7a4f"
NAME = {"2017": "CICIDS2017", "2018": "CSE-CIC-IDS2018", "cicdos": "CIC-DoS2017"}


def save(fig, name):
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


M1 = pd.read_csv(T + "/M1_matched_and_native_shared_ci.csv")
M1["tg"] = M1.target.str.split("|").str[0]
M1["grp"] = M1.target.str.contains("ndgroup")
S = pd.read_csv(T + "/seed_table_all.csv", low_memory=False)

# ---------------- Fig 3: matched vs native, FGSAN and MLP ----------------
pan = [("main17", "2018", "2017"), ("main18", "2017", "2018"), ("main17", "cicdos", "2017"), ("main18", "cicdos", "2018")]
fig, ax = plt.subplots(1, 4, figsize=(13.6, 3.7), sharey=True)
src = []
for a, (pre, tg, s) in zip(ax, pan):
    for mdl, col, off in (("fgsan", NAVY, -0.04), ("mlp", RED, 0.04)):
        for op, ls, mk in (("matched", "-", "o"), ("native", "--", "s")):
            q = M1[(M1.design == f"{pre}_{mdl}") & (M1.tg == tg) & (~M1.grp) & (M1.group == "slowloris")
                   & (M1.operating_point == op)].sort_values("fpr_budget")
            fq = M1[(M1.design == f"{pre}_{mdl}") & (M1.tg == tg) & (~M1.grp) & (M1.group == "FPR")
                    & (M1.operating_point == op)].sort_values("fpr_budget")
            x = np.array([0.1, 1, 5]) * (1 + off * (1 if op == "native" else -1))
            a.errorbar(x, q.value, yerr=[np.clip(q.value - q.ci_lo, 0, None), np.clip(q.ci_hi - q.value, 0, None)],
                       color=col, ls=ls, marker=mk, ms=4, capsize=2.5, lw=1.2,
                       label=f"{mdl.upper()}, {'matched FPR' if op == 'matched' else 'target-native threshold'}")
            if op == "native" and tg == "cicdos":
                for xi, yi, rf in zip(x, q.value, fq.value):
                    a.annotate("{:.2f}%".format(rf * 100), (xi, yi), fontsize=6.5, color=col,
                               xytext=(4, -10 if mdl == "fgsan" else 6), textcoords="offset points")
            for (_, r), (_, rf) in zip(q.iterrows(), fq.iterrows()):
                src.append({"source": NAME[s], "target": NAME[tg], "model": mdl, "operating_point": op,
                            "fpr_budget": r.fpr_budget, "recall": r.value, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi,
                            "realised_fpr": rf.value})
    a.set_xscale("log"); a.set_xticks([0.1, 1, 5]); a.set_xticklabels(["0.1", "1", "5"])
    a.set_xlim(0.07, 7.5); a.set_ylim(-0.03, 1.05); a.grid(alpha=.3)
    a.set_title("{} → {}".format(NAME[s], NAME[tg]), fontsize=9); a.set_xlabel("False-positive rate / budget (%)")
ax[0].set_ylabel("Slowloris recall (10 seeds, 95% CI)")
ax[2].legend(fontsize=6.8, loc="upper left")
pd.DataFrame(src).to_csv(f"{OUT}/fig03_source.csv", index=False)
save(fig, "fig03_matched_fpr")

# ---------------- Fig 5: transfer vs LOTO vs native, paired ----------------
M5 = pd.read_csv(T + "/M5_loto_vs_native_summary.csv")
slow = ["slowloris", "slowheaders", "slowbody2", "slowread", "rudy"]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9), sharey=True)
src = []
keys = [("transfer from CICIDS2017", ORANGE, ""), ("LOTO, standard", LB, ""), ("native, standard", NAVY, ""),
        ("LOTO, grouped", LB, "///"), ("native, grouped", NAVY, "///")]
for a, f in zip(axs, (0.001, 0.01)):
    w = 0.16
    for i, t in enumerate(slow):
        tr = S[(S.id == "main17_fgsan") & (S["eval"] == "transfer") & (S.target == "cicdos|benign|keep_first|block_then_dedup")
               & (S.thr_type == "target_native") & (S.group == t) & (S.fpr_budget == f)].recall.iloc[0]
        st = M5[(M5.partition == "standard") & (M5.tool == t) & (M5.fpr_budget == f)].iloc[0]
        gr = M5[(M5.partition == "grouped") & (M5.tool == t) & (M5.fpr_budget == f)].iloc[0]
        vals = [tr, st.loto, st.native, gr.loto, gr.native]
        src.append(dict(zip(["tool", "fpr_budget"] + [k[0] for k in keys], [t, f] + vals)))
        for k, ((lab, c, h), v) in enumerate(zip(keys, vals)):
            a.bar(i + (k - 2) * w, v, w, color=c, hatch=h, edgecolor="k", lw=.4, label=lab if i == 0 else None)
    a.set_xticks(range(len(slow))); a.set_xticklabels(slow, fontsize=8); a.set_ylim(0, 1.05); a.grid(axis="y", alpha=.3)
    a.set_title("budget {:g}%".format(f * 100), fontsize=9)
axs[0].set_ylabel("Recall on CIC-DoS2017 (FGSAN)")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=7.5, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), frameon=False)
pd.DataFrame(src).to_csv(f"{OUT}/fig05_source.csv", index=False)
save(fig, "fig05_transfer_loto_native")

# ---------------- Fig 6: same-tool controls, grouped partitions ----------------
CV = pd.read_csv(T + "/M4_grouped_cv_per_tool.csv")


def sv(i, ev, tgt, thr, g, f=0.001, col="recall"):
    q = S[(S.id == i) & (S["eval"] == ev) & (S.target == tgt) & (S.thr_type == thr) & (S.group == g) & (S.fpr_budget == f)]
    return q[col].mean() if len(q) else np.nan


G = "|benign|keep_first|block_then_dedup_ndgroup"
rows = []
for nm, ds, fl in (("CICIDS2017", "17", "gflow17"), ("CSE-CIC-IDS2018", "18", "gflow18"), ("CIC-DoS2017", "cd", "gflowcd")):
    r = {"target": nm,
         "flow-level random split": (sv(fl, "self", "self", "source_cal", "slowloris"), sv(fl, "self", "self", "source_cal", "slowloris", col="fpr")),
         "5-fold block CV": tuple(CV[(CV.dataset == ds) & (CV.group == "slowloris") & (CV.fpr_budget == 0.001)][["recall", "fpr"]].iloc[0])}
    if nm != "CICIDS2017":
        r["transfer from CICIDS2017"] = (sv("gmain17_fgsan", "transfer", {"CSE-CIC-IDS2018": "2018", "CIC-DoS2017": "cicdos"}[nm] + G, "target_native", "slowloris"),
                                         sv("gmain17_fgsan", "transfer", {"CSE-CIC-IDS2018": "2018", "CIC-DoS2017": "cicdos"}[nm] + G, "target_native", "slowloris", col="fpr"))
    if nm != "CSE-CIC-IDS2018":
        r["transfer from CSE-CIC-IDS2018"] = (sv("gmain18_fgsan", "transfer", {"CICIDS2017": "2017", "CIC-DoS2017": "cicdos"}[nm] + G, "target_native", "slowloris"),
                                              sv("gmain18_fgsan", "transfer", {"CICIDS2017": "2017", "CIC-DoS2017": "cicdos"}[nm] + G, "target_native", "slowloris", col="fpr"))
    rows.append(r)
keys = [("flow-level random split", LB), ("5-fold block CV", NAVY), ("transfer from CICIDS2017", RED), ("transfer from CSE-CIC-IDS2018", ORANGE)]
fig, ax = plt.subplots(figsize=(9.5, 3.9))
w = 0.2
out = []
for k, (key, c) in enumerate(keys):
    x = np.arange(3) + (k - 1.5) * w
    for xi, r in zip(x, rows):
        if key not in r:
            continue
        v, fp = r[key]
        out.append({"target": r["target"], "protocol": key, "slowloris_recall": v, "realised_fpr": fp})
        ax.bar(xi, v, w, color=c, edgecolor="k", lw=.4, label=key if r is rows[2] or (key == "transfer from CSE-CIC-IDS2018" and r is rows[0]) else None)
        ax.text(xi, max(v, 0) + 0.015, "{:.1f}\n({:.2f})".format(v * 100, fp * 100), ha="center", fontsize=6.3)
h = [Patch(facecolor=c, edgecolor="k", label=k) for k, c in keys]
ax.legend(handles=h, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False)
ax.set_xticks(range(3)); ax.set_xticklabels([r["target"] for r in rows])
ax.set_ylabel("Slowloris recall, FGSAN\n(0.1% budget; realised FPR % in brackets)"); ax.set_ylim(0, 1.15); ax.grid(axis="y", alpha=.3)
pd.DataFrame(out).to_csv(f"{OUT}/fig06_source.csv", index=False)
save(fig, "fig06_controls")

# ---------------- Fig 11: re-timing variants and grouped partitions ----------------
fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
src = []
a = axs[0]
for d, lab, c, mk in (("main17_fgsan", "approximate −ln k/σ (original)", NAVY, "o"), ("ret_exact17", "exact ln(1+R/k) − ln(1+R)", RED, "s"),
                      ("fgsan_none17", "no augmentation", GREY, "^")):
    for g, ls in (("slowloris", "-"), ("all_slow", ":")):
        q = M1[(M1.design == d) & (M1.tg == "cicdos") & (~M1.grp) & (M1.group == g) & (M1.operating_point == "matched")].sort_values("fpr_budget")
        a.errorbar([0.1, 1, 5], q.value, yerr=[np.clip(q.value - q.ci_lo, 0, None), np.clip(q.ci_hi - q.value, 0, None)],
                   color=c, ls=ls, marker=mk, ms=4, capsize=2, lw=1.1, label=f"{lab}" if g == "slowloris" else None)
        for _, r in q.iterrows():
            src.append({"panel": "a", "design": d, "group": g, "fpr": r.fpr_budget, "recall": r.value, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi})
a.set_xscale("log"); a.set_xticks([0.1, 1, 5]); a.set_xticklabels(["0.1", "1", "5"]); a.set_ylim(0, 1); a.grid(alpha=.3)
a.set_xlabel("Matched false-positive rate (%)"); a.set_ylabel("Recall on CIC-DoS2017 (10 seeds)")
a.set_title("(a) FGSAN re-timing variants, CICIDS2017 source\nsolid: Slowloris; dotted: all slow-rate tools", fontsize=8.5)
a.legend(fontsize=7, loc="upper left")
a = axs[1]
w = 0.2
for k, (d, lab, c, h) in enumerate((("main17_fgsan", "FGSAN, standard", NAVY, ""), ("gmain17_fgsan", "FGSAN, grouped", NAVY, "///"),
                                    ("main17_mlp", "MLP, standard", RED, ""), ("gmain17_mlp", "MLP, grouped", RED, "///"))):
    q = M1[(M1.design == d) & (M1.tg == "cicdos") & (M1.group == "slowloris") & (M1.operating_point == "matched")].sort_values("fpr_budget")
    x = np.arange(3) + (k - 1.5) * w
    a.bar(x, q.value, w, color=c, hatch=h, edgecolor="k", lw=.4, label=lab, alpha=.9)
    a.errorbar(x, q.value, yerr=[np.clip(q.value - q.ci_lo, 0, None), np.clip(q.ci_hi - q.value, 0, None)], fmt="none", ecolor="k", capsize=2, lw=.7)
    for _, r in q.iterrows():
        src.append({"panel": "b", "design": d, "group": "slowloris", "fpr": r.fpr_budget, "recall": r.value, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi})
a.set_xticks(range(3)); a.set_xticklabels(["0.1%", "1%", "5%"]); a.set_ylim(0, 1); a.grid(axis="y", alpha=.3)
a.set_xlabel("Matched false-positive rate"); a.set_ylabel("Slowloris recall on CIC-DoS2017")
a.set_title("(b) Standard vs near-duplicate-grouped partitions\n(CICIDS2017 source; 10 / 5 seeds)", fontsize=8.5)
a.legend(fontsize=7, loc="upper left")
pd.DataFrame(src).to_csv(f"{OUT}/fig11_source.csv", index=False)
save(fig, "fig11_retiming_grouping")
print("ok")
