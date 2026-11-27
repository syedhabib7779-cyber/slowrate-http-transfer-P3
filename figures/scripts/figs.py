import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = sys.argv[1]; OUT = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
B = pd.read_csv(T + "/B1_main_two_level_ci.csv")
B["tg"] = B.target.str.split("|").str[0]; B = B[~B.target.str.contains("drop_all")]
NAME = {"2017": "CICIDS2017", "2018": "CSE-CIC-IDS2018", "cicdos": "CIC-DoS2017"}
# ---- Fig 1
pan = [("main17_fgsan", "2018"), ("main18_fgsan", "2017"), ("main17_fgsan", "cicdos"), ("main18_fgsan", "cicdos")]
fig, ax = plt.subplots(1, 4, figsize=(13.6, 3.5), sharey=True)
for a, (i, tg) in zip(ax, pan):
    src = "2017" if i.startswith("main17") else "2018"
    for tt, col, ls, lab, dy in (("target_native", "#1f4e79", "-", "target-native threshold", -14),
                                 ("source_cal", "#c0504d", "--", "transferred threshold", 7)):
        q = B[(B.id == i) & (B.tg == tg) & (B.group == "AGG_trained_tool") & (B.thr_type == tt)].sort_values("fpr_budget")
        x = q.fpr_budget * 100
        a.errorbar(x, q.recall, yerr=[np.clip(q.recall - q.ci_lo, 0, None), np.clip(q.ci_hi - q.recall, 0, None)],
                   color=col, ls=ls, marker="o", ms=4, capsize=3, label=lab)
        if tt == "source_cal":
            for xi, yi, rf in zip(x, q.recall, q.fpr):
                a.annotate("{:.2f}%".format(rf * 100), (xi, yi), fontsize=7, color=col, xytext=(-14, dy),
                           textcoords="offset points")
    a.set_xscale("log"); a.set_xticks([0.1, 1, 5]); a.set_xticklabels(["0.1", "1", "5"])
    a.set_xlim(0.07, 7.5); a.set_ylim(-0.03, 1.08); a.grid(alpha=.3)
    a.set_title("{} → {}".format(NAME[src], NAME[tg]), fontsize=9); a.set_xlabel("False-positive budget (%)")
ax[0].set_ylabel("Slowloris recall (10 seeds, 95% CI)"); ax[0].legend(fontsize=7, loc="lower right")
fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(f"{OUT}/fig1_matched_fpr.{e}", dpi=300)
# ---- Fig 2 per tool (CICIDS2017 FGSAN -> CIC-DoS2017)
tools = ["slowloris", "slowheaders", "slowbody2", "slowread", "rudy", "ddossim", "hulk", "goldeneye"]
expo = {"slowloris": "trained tool", "slowheaders": "slowhttptest family,\nmode unverified", "slowbody2": "slowhttptest family,\nmode unverified",
        "slowread": "slowhttptest family,\nmode unverified", "rudy": "unseen slow-rate", "ddossim": "unseen flood", "hulk": "unseen flood", "goldeneye": "unseen flood"}
col = {"trained tool": "#1f4e79", "slowhttptest family,\nmode unverified": "#5a8fc7", "unseen slow-rate": "#9dc3e6", "unseen flood": "#c0504d"}
q = B[(B.id == "main17_fgsan") & (B.tg == "cicdos") & (B.thr_type == "target_native") & B.group.isin(tools)]
q.to_csv(f"{OUT}/fig2_source.csv", index=False)
fig, a = plt.subplots(figsize=(10, 4.3)); w = .26; hat = {0.001: "///", 0.01: "", 0.05: ""}; alp = {0.001: .45, 0.01: .7, 0.05: 1}
for k, f in enumerate([0.001, 0.01, 0.05]):
    r = q[q.fpr_budget == f].set_index("group").reindex(tools); x = np.arange(len(tools)) + (k - 1) * w
    a.bar(x, r.recall, w, color=[col[expo[t]] for t in tools], alpha=alp[f], edgecolor="k", lw=.4, hatch=hat[f])
    a.errorbar(x, r.recall, yerr=[np.clip(r.recall - r.ci_lo, 0, None), np.clip(r.ci_hi - r.recall, 0, None)], fmt="none", ecolor="k", capsize=2, lw=.7)
a.set_xticks(range(len(tools))); a.set_xticklabels(tools); a.set_ylim(0, 1); a.grid(axis="y", alpha=.3)
a.set_ylabel("Recall on CIC-DoS2017 (10 seeds, 95% CI)")
from matplotlib.patches import Patch
h1 = [Patch(facecolor=c, label=l.replace("\n", " ")) for l, c in col.items()]
h2 = [Patch(facecolor="grey", alpha=alp[f], hatch=hat[f], edgecolor="k", label="budget {:g}%".format(f * 100)) for f in (0.001, 0.01, 0.05)]
a.legend(handles=h1 + h2, fontsize=7, ncol=2, loc="upper right")
fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(f"{OUT}/fig2_per_tool.{e}", dpi=300)
# ---- Fig 3 transfer vs LOTO vs native (0.1% and 1%)
S = pd.read_csv(T + "/seed_table_all.csv", low_memory=False)
slow = ["slowloris", "slowheaders", "slowbody2", "slowread", "rudy"]
rows = []
for t in slow:
    for f in (0.001, 0.01):
        tr = S[(S.id == "main17_fgsan") & (S["eval"] == "transfer") & (S.target == "cicdos|benign|keep_first|block_then_dedup") & (S.thr_type == "target_native") & (S.group == t) & (S.fpr_budget == f)].recall.iloc[0]
        lo = S[(S.id == "loto_" + t) & (S["eval"] == "self") & (S.group == t) & (S.fpr_budget == f)].recall.iloc[0]
        na = S[(S.id == "native_cd_fgsan") & (S["eval"] == "self") & (S.group == t) & (S.fpr_budget == f)].recall.iloc[0]
        rows.append({"tool": t, "fpr_budget": f, "transfer_CICIDS2017": tr, "leave_one_tool_out": lo, "native_all_tools": na})
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/fig3_source.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, f in zip(ax, (0.001, 0.01)):
    r = R[R.fpr_budget == f].set_index("tool").reindex(slow); x = np.arange(len(slow))
    for k, (c, lab, cl) in enumerate((("transfer_CICIDS2017", "trained on CICIDS2017", "#c0504d"),
                                      ("leave_one_tool_out", "CIC-DoS2017, tool held out", "#9dc3e6"),
                                      ("native_all_tools", "CIC-DoS2017, tool trained", "#1f4e79"))):
        a.bar(x + (k - 1) * .27, r[c], .27, color=cl, edgecolor="k", lw=.4, label=lab)
    a.set_xticks(x); a.set_xticklabels(slow, fontsize=8); a.set_title("budget {:g}%".format(f * 100)); a.grid(axis="y", alpha=.3); a.set_ylim(0, 1.02)
ax[0].set_ylabel("Recall on CIC-DoS2017 (FGSAN)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
for e in ("pdf", "png"): fig.savefig(f"{OUT}/fig3_transfer_loto_native.{e}", dpi=300)
print(R.round(3).to_string(index=False))
