import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
T, X1, R1, OUT = sys.argv[1:5]   # revision2 tables, x1 dir, round-1 revision dir, out
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
NAVY, BLUE, LB, RED, ORANGE, GREEN, GREY = "#1f4e79", "#5a8fc7", "#9dc3e6", "#c0504d", "#f0a24a", "#3d7a4f", "#7f7f7f"
S = pd.read_csv(T + "/seed_table_all.csv", low_memory=False)
BASE = "|benign|keep_first|block_then_dedup"


def g(id_, ev, tgt, tt, grp, f, col="recall"):
    q = S[(S.id == id_) & (S["eval"] == ev) & (S.target == tgt) & (S.thr_type == tt) & (S.group == grp) & (S.fpr_budget == f)]
    return float(q[col].iloc[0])


def save(fig, name):
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---- Fig 6: controls vs transfer (all slow-rate tools, 0.1%) ----
rows = []
for nm, tg, cv, fl, trs in (("CICIDS2017", "2017", "cv17", "flow17", [("from CSE-CIC-IDS2018", "main18_fgsan")]),
                            ("CSE-CIC-IDS2018", "2018", "cv18", "flow18", [("from CICIDS2017", "main17_fgsan")]),
                            ("CIC-DoS2017", "cicdos", "cvcd", "flowcd", [("from CICIDS2017", "main17_fgsan"), ("from CSE-CIC-IDS2018", "main18_fgsan")])):
    cvv = S[S.id.str.startswith(cv + "_f") & (S["eval"] == "self") & (S.group == "AGG_slow") & (S.fpr_budget == 0.001)].recall.mean()
    flv = g(fl, "self", "self", "source_cal", "AGG_slow", 0.001)
    r = {"target": nm, "flow-level random split": flv, "5-fold block CV": cvv}
    for lab, i in trs:
        r["transfer " + lab] = g(i, "transfer", tg + BASE, "target_native", "AGG_slow", 0.001)
    rows.append(r)
C = pd.DataFrame(rows)
C.to_csv(f"{OUT}/fig6_source.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 3.8))
keys = [("flow-level random split", LB), ("5-fold block CV", NAVY), ("transfer from CICIDS2017", RED),
        ("transfer from CSE-CIC-IDS2018", ORANGE)]
w = 0.2
for k, (key, c) in enumerate(keys):
    vals = [r.get(key, np.nan) for r in rows]
    x = np.arange(3) + (k - 1.5) * w
    ax.bar(x, vals, w, color=c, edgecolor="k", lw=.4, label=key)
    for xi, v in zip(x, vals):
        if v == v:
            ax.text(xi, v + 0.015, "{:.1f}".format(v * 100), ha="center", fontsize=7)
ax.set_xticks(range(3)); ax.set_xticklabels([r["target"] for r in rows])
ax.set_ylabel("Recall, all slow-rate tools\n(0.1% false-positive budget)"); ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=.3)
ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False)
save(fig, "fig6_controls")

# ---- Fig 7: extractor control ----
X = pd.read_csv(X1 + "/x1_summary.csv")
X["tg"] = X.target.str.split("|").str[0]
items = [("corrected 2017 →\noriginal 2017\n(same packets)", "x1_corr17_fgsan", "2017orig", "AGG_trained_tool"),
         ("original 2017 →\ncorrected 2017", "x1_orig17_fgsan", "2017", "AGG_trained_tool"),
         ("original 2017 →\nCSE-CIC-IDS2018", "x1_orig17_fgsan", "2018", "AGG_trained_tool"),
         ("corrected 2017 →\nCIC-DoS2017", "x1_corr17_fgsan", "cicdos", "AGG_trained_tool"),
         ("original 2017 →\nCIC-DoS2017", "x1_orig17_fgsan", "cicdos", "AGG_trained_tool")]
L = pd.read_csv(X1 + "/x1_long.csv", low_memory=False); L["tg"] = L.target.str.split("|").str[0]
recs = []
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, f in zip(axs, (0.001, 0.05)):
    for k, (sub, c, lab) in enumerate((("AGG_trained_tool", NAVY, "all trained-tool flows"),
                                       ("AGG_trained_tool_payload20", LB, "forward payload ≥ 20 B"))):
        vals, sds = [], []
        for name, i, tg, _ in items:
            q = L[(L.id == i) & (L.tg == tg) & (L.thr_type == "target_native") & (L.group == sub) & (L.fpr_budget == f)].recall
            vals.append(q.mean()); sds.append(q.std())
            recs.append({"comparison": name.replace("\n", " "), "fpr_budget": f, "subset": lab, "recall": q.mean(), "sd": q.std()})
        x = np.arange(len(items)) + (k - 0.5) * 0.36
        a.bar(x, vals, 0.36, yerr=sds, capsize=2, color=c, edgecolor="k", lw=.4, label=lab, error_kw={"lw": .7})
        for xi, v in zip(x, vals):
            if v < 0.02:
                a.text(xi, 0.015, "{:.1f}".format(v * 100), ha="center", fontsize=6.5)
    a.set_xticks(range(len(items))); a.set_xticklabels([it[0] for it in items], fontsize=7)
    a.set_title("budget {:g}%".format(f * 100)); a.grid(axis="y", alpha=.3); a.set_ylim(0, 1.05)
axs[0].set_ylabel("Recall (FGSAN, 5 seeds, ± SD)"); axs[0].legend(fontsize=7.5, loc="upper right")
pd.DataFrame(recs).to_csv(f"{OUT}/fig7_source.csv", index=False)
save(fig, "fig7_extractor")

# ---- Fig 8: ablations vs size-matched random-subset null ----
N = pd.read_csv(T + "/T5_random_subset_runs.csv", low_memory=False)
cd = "cicdos" + BASE
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
groups = {3: [("scale only", "abl_scale")], 6: [("volume only", "abl_volume")],
          10: [("timing only", "abl_timing")]}
rem = {9: [("without timing", "abl_no_timing")], 13: [("without volume", "abl_no_volume")],
       16: [("without scale", "abl_no_scale")]}
src = []
for a, (grp, lab) in zip(axs, (("AGG_trained_tool", "CIC-DoS2017 Slowloris recall at 1%"),
                               ("AGG_slow", "CIC-DoS2017 all slow-rate recall at 1%"))):
    for k in (3, 6, 10):
        v = N[(N.k == k) & (N.target == cd) & (N.group == grp) & (N.thr_type == "target_native") & (N.fpr_budget == 0.01)].recall.values
        a.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-.25, .25, len(v)), v, s=14, color=GREY, alpha=.6,
                  label="random subsets (15 per size)" if k == 3 else None)
        a.plot([k - .4, k + .4], [np.median(v)] * 2, color="k", lw=1.2)
        src += [{"panel": lab, "kind": "random", "size": k, "recall": x} for x in v]
    for dct, mk, c in ((groups, "D", NAVY), (rem, "s", RED)):
        for k, lst in dct.items():
            for name, i in lst:
                q = S[(S.id == i) & (S["eval"] == "transfer") & (S.target == cd) & (S.thr_type == "target_native") & (S.group == grp) & (S.fpr_budget == 0.01)]
                y = float(q.recall.iloc[0])
                a.scatter([k], [y], marker=mk, s=55, color=c, edgecolor="k", zorder=5)
                a.annotate(name, (k, y), xytext=(6, 4), textcoords="offset points", fontsize=7, color=c)
                src.append({"panel": lab, "kind": name, "size": k, "recall": y})
    full = float(S[(S.id == "main17_mlp") & (S["eval"] == "transfer") & (S.target == cd) & (S.thr_type == "target_native") & (S.group == grp) & (S.fpr_budget == 0.01)].recall.iloc[0])
    a.scatter([19], [full], marker="*", s=120, color=GREEN, edgecolor="k", zorder=5)
    a.annotate("all 19 (MLP)", (19, full), xytext=(-40, 8), textcoords="offset points", fontsize=7, color=GREEN)
    a.set_xticks([3, 6, 9, 10, 13, 16, 19]); a.set_xlabel("Number of features"); a.set_title(lab, fontsize=9)
    a.grid(alpha=.3); a.set_ylim(-0.03, 0.75)
axs[0].set_ylabel("Recall (MLP)"); axs[0].legend(fontsize=7, loc="upper left")
pd.DataFrame(src).to_csv(f"{OUT}/fig8_source.csv", index=False)
save(fig, "fig8_ablation_null")

# ---- Fig 9: score distributions (first revision run, FGSAN seed 1, CICIDS2017 source) ----
z = np.load(R1 + "/scores/2017__fgsan_retime_all__s1__att=benign.npz", allow_pickle=True)
man = pd.read_parquet(R1 + "/manifests/split_cicdos_benign.parquet")
idx, sc = z["cicdos_idx"], z["cicdos_score"]
tool = man.set_index("row").loc[idx, "tool"].to_numpy()
order = ["benign", "slowloris", "slowheaders", "slowbody2", "slowread", "rudy", "ddossim", "hulk", "goldeneye"]
colr = {"benign": "#dddddd", "slowloris": NAVY, "slowheaders": BLUE, "slowbody2": BLUE, "slowread": BLUE, "rudy": LB,
        "ddossim": RED, "hulk": RED, "goldeneye": RED}
fig, a = plt.subplots(figsize=(10, 3.9))
data = [np.clip(sc[tool == t], 1e-5, 1) for t in order]
bp = a.boxplot(data, whis=(1, 99), showfliers=False, patch_artist=True, widths=.6)
for p_, t in zip(bp["boxes"], order):
    p_.set_facecolor(colr[t]); p_.set_alpha(.8)
for m in bp["medians"]:
    m.set_color("k")
ben = sc[tool == "benign"]
src = []
for j, t in enumerate(order):
    s_ = sc[tool == t]
    auc = np.nan if t == "benign" else float((s_[:, None] > ben[None, ::20]).mean() + 0.5 * (s_[:, None] == ben[None, ::20]).mean())
    src.append({"tool": t, "n": len(s_), "q01": np.quantile(s_, .01), "q25": np.quantile(s_, .25), "median": np.median(s_),
                "q75": np.quantile(s_, .75), "q99": np.quantile(s_, .99), "P(attack>benign)": auc})
    if t != "benign":
        a.text(j + 1, 1.6, "{:.2f}".format(auc), ha="center", fontsize=7, color="k")
a.text(1, 1.6, "P(score > benign):", ha="center", fontsize=6.5)
a.set_yscale("log"); a.set_ylim(1e-5, 3); a.set_xticks(range(1, len(order) + 1)); a.set_xticklabels(order, fontsize=8)
a.set_ylabel("Model score (log scale)\nwhiskers: 1st–99th percentile"); a.grid(axis="y", alpha=.3)
pd.DataFrame(src).to_csv(f"{OUT}/fig9_source.csv", index=False)
save(fig, "fig9_scores")

# ---- Fig 10: per-feature shift heatmap ----
D = pd.read_csv(T + "/G1_feature_distances.csv")
feats = list(dict.fromkeys(D.feature))
cols = [(p, pop) for pop in ("benign", "slowloris") for p in ("2017_vs_2018", "2017_vs_cicdos", "2018_vs_cicdos")]
M = np.array([[float(D[(D.feature == f) & (D.pair == p) & (D.population == pop)].ks.iloc[0]) for (p, pop) in cols] for f in feats])
fig, a = plt.subplots(figsize=(7.2, 6.6))
im = a.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, "{:.2f}".format(M[i, j]), ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > .6 else "k")
lab = {"2017_vs_2018": "2017–2018", "2017_vs_cicdos": "2017–DoS", "2018_vs_cicdos": "2018–DoS"}
a.set_xticks(range(len(cols))); a.set_xticklabels(["{}\n{}".format(lab[p], pop) for p, pop in cols], fontsize=7)
a.set_yticks(range(len(feats))); a.set_yticklabels(feats, fontsize=7.5)
a.axvline(2.5, color="k", lw=1)
for y in (9.5, 15.5):
    a.axhline(y, color="k", lw=.6, ls=":")
plt.colorbar(im, ax=a, fraction=.04, label="Kolmogorov–Smirnov statistic")
pd.DataFrame(M, index=feats, columns=["{}|{}".format(p, pop) for p, pop in cols]).to_csv(f"{OUT}/fig10_source.csv")
save(fig, "fig10_feature_shift")
print(C.round(3).to_string(index=False))
print(pd.read_csv(f"{OUT}/fig9_source.csv").round(3).to_string(index=False))
