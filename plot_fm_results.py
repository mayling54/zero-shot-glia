"""Tables, statistics and figures for Experiment 2 (FM embeddings vs preliminary baselines).  Run in env.

Usage: python plot_fm_results.py <loso_dir>     (reads <loso_dir>/loso_metrics.csv, writes into <loso_dir>)
Tables:  per_study_balanced_accuracy.csv (study x method, plus a median row)
         summary_by_method.csv            (median / IQR / min / max of balanced accuracy, medians of other metrics)
         wilcoxon_tests.csv               (paired two-sided Wilcoxon signed-rank on the 12 per-study balanced accuracies,
                                           Holm correction within each family:
                                           A = each FM method vs each baseline (up to 24 tests),
                                           B = cancer-specific vs standard checkpoint, same model and classifier (up to 4))
Figures (PNG + PDF): fig_heatmap, fig_boxplot, fig_hard_studies, fig_standard_vs_cancer
"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

D = sys.argv[1]
res = pd.read_csv(f"{D}/loso_metrics.csv")
BASE = ["PCA + kNN", "PCA + LR", "HVG + LR"]
FMS = ["scGPT", "scGPT cancer", "Geneformer", "Geneformer cancer"]
ORDER = BASE + [f"{m} + {c}" for m in FMS for c in ["kNN", "LR"]]
ORDER = [m for m in ORDER if m in set(res.method)]
FM_METHODS = [m for m in ORDER if m not in BASE]
studies = list(dict.fromkeys(res.study))                       # audit order (largest study first)
HARD = [s for s in ["Wu2020", "Bhaduri2020", "Zhao2020"] if s in studies]

# ---- palette (dataviz reference palette; validated: blue/orange pass CVD + normal-vision checks on white)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY = {"Baseline": "#8a8a8a", "scGPT": "#257de0", "Geneformer": "#f47230"}
family = lambda m: "Baseline" if m in BASE else ("scGPT" if m.startswith("scGPT") else "Geneformer")
is_cancer = lambda m: "cancer" in m
plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "hatch.color": "white", "hatch.linewidth": 1.2, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(f"{D}/{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(f"{D}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def legend_handles():
    h = [Patch(facecolor=c, label=f) for f, c in FAMILY.items() if any(family(m) == f for m in ORDER)]
    if any(is_cancer(m) for m in ORDER):
        h.append(Patch(facecolor="#bdbdbd", hatch="////", label="cancer-specific checkpoint"))
    return h


# ---- tables
wide = res.pivot(index="study", columns="method", values="balanced_accuracy").reindex(index=studies, columns=ORDER)
tab = pd.concat([wide, wide.median().to_frame("median (12 studies)").T])
tab.round(4).to_csv(f"{D}/per_study_balanced_accuracy.csv")
g = res.groupby("method")
summ = pd.DataFrame({"median_balanced_accuracy": g.balanced_accuracy.median(),
                     "q25": g.balanced_accuracy.quantile(.25), "q75": g.balanced_accuracy.quantile(.75),
                     "min": g.balanced_accuracy.min(), "max": g.balanced_accuracy.max(),
                     "median_auroc": g.auroc.median(), "median_sensitivity": g.sensitivity.median(),
                     "median_specificity": g.specificity.median(), "median_f1": g.f1.median(),
                     "n_studies": g.size()}).reindex(ORDER).round(4)
summ.to_csv(f"{D}/summary_by_method.csv")
print(summ.to_string())


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj


def test(a, b, fam):
    d = (wide[a] - wide[b]).dropna()
    nz = d[d != 0]
    st = wilcoxon(d.values) if len(nz) else None
    return {"family": fam, "method": a, "reference": b, "n_studies": len(d), "median_diff": d.median(),
            "mean_diff": d.mean(), "n_method_better": int((d > 0).sum()), "n_reference_better": int((d < 0).sum()),
            "n_ties": int((d == 0).sum()), "W": None if st is None else st.statistic,
            "p": 1.0 if st is None else st.pvalue}


tests = [test(m, b, "A: FM vs baseline") for m in FM_METHODS for b in BASE]
for m in ["scGPT", "Geneformer"]:
    for c in ["kNN", "LR"]:
        a, b = f"{m} cancer + {c}", f"{m} + {c}"
        if a in wide and b in wide:
            tests.append(test(a, b, "B: cancer vs standard"))
tt = pd.DataFrame(tests)
if len(tt):
    tt["p_holm"] = tt.groupby("family")["p"].transform(lambda p: holm(p.values))
    tt["significant_holm_0.05"] = tt.p_holm < 0.05
    tt.round(5).to_csv(f"{D}/wilcoxon_tests.csv", index=False)
    print(tt[["family", "method", "reference", "median_diff", "n_method_better", "p", "p_holm"]].round(4).to_string(index=False))

# ---- figure 1: heatmap (sequential blue, 0.5 = chance .. 1.0)
cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f4f9ff", "#9dc8f7", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(studies), 0.9 + 0.36 * len(ORDER)))
M = wide.T.values
im = ax.imshow(M, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isfinite(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if M[i, j] > 0.82 else TEXT)
ax.set_xticks(range(len(studies)), studies, rotation=45, ha="right"); ax.set_yticks(range(len(ORDER)), ORDER)
ax.set_xticks(np.arange(-.5, len(studies)), minor=True); ax.set_yticks(np.arange(-.5, len(ORDER)), minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
if len(BASE) < len(ORDER):
    ax.axhline(len(BASE) - .5, color=TEXT, linewidth=1)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("balanced accuracy (held-out study)"); cb.outline.set_visible(False)
ax.set_title("Leave-one-study-out balanced accuracy, malignant vs non-malignant", loc="left", fontsize=10)
save(fig, "fig_heatmap")

# ---- figure 2: box plot per method with the 12 studies as dots
fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.38 * len(ORDER)))
y = np.arange(len(ORDER))[::-1]
for yi, m in zip(y, ORDER):
    v = wide[m].dropna().values; c = FAMILY[family(m)]
    ax.boxplot(v, positions=[yi], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=c, alpha=0.18, edgecolor=c, linewidth=1.2, hatch="////" if is_cancer(m) else None),
               medianprops=dict(color=c, linewidth=2), whiskerprops=dict(color=c, linewidth=1.2),
               capprops=dict(color=c, linewidth=1.2))
    jit = np.random.default_rng(0).uniform(-0.14, 0.14, len(v))
    ax.scatter(v, yi + jit, s=16, color=c, edgecolor="white", linewidth=0.8, zorder=3)
    ax.text(1.03, yi, f"{np.median(v):.3f}", va="center", ha="left", fontsize=8, color=TEXT2, transform=ax.get_yaxis_transform())
ax.set_yticks(y, ORDER); ax.set_xlabel("balanced accuracy (one dot per held-out study; label = median)")
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.set_xlim(min(0.45, np.nanmin(M) - .02), 1.005)
ax.text(1.03, len(ORDER) - 0.35, "median", fontsize=8, color=TEXT2, transform=ax.get_yaxis_transform())
ax.legend(handles=legend_handles(), frameon=False, loc="upper left", bbox_to_anchor=(0, -0.09), ncol=4, fontsize=8)
ax.set_title("Per-study balanced accuracy across the 12 held-out studies", loc="left", fontsize=10)
save(fig, "fig_boxplot")

# ---- figure 3: hard studies, bars per method (small multiples)
if HARD:
    fig, axs = plt.subplots(1, len(HARD), figsize=(3.3 * len(HARD), 0.8 + 0.34 * len(ORDER)), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, s in zip(axs, HARD):
        for yi, m in zip(y, ORDER):
            v = wide.loc[s, m]
            ax.barh(yi, v - 0.5, left=0.5, height=0.72, color=FAMILY[family(m)], hatch="////" if is_cancer(m) else None,
                    edgecolor="white", linewidth=2)
            ax.text(v + 0.006, yi, f"{v:.2f}", va="center", fontsize=7.5, color=TEXT2)
        ax.axvline(0.5, color=TEXT2, linewidth=0.8)
        ax.set_xlim(0.5, 1.04); ax.set_title(f"{s}  (n={int(res[res.study == s].n_test.iloc[0])}, "
                                             f"{int(res[res.study == s].n_malignant.iloc[0])} malignant)", fontsize=9, loc="left")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.set_xlabel("balanced accuracy")
    axs[0].set_yticks(y, ORDER)
    fig.suptitle("The three hardest held-out studies in the preliminary analysis (axis starts at chance, 0.5)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=legend_handles(), frameon=False, loc="lower center", ncol=4, fontsize=8)
    save(fig, "fig_hard_studies")

# ---- figure 4: cancer-specific minus standard checkpoint, per study
pairs = [(f"{m} cancer + {c}", f"{m} + {c}") for m in ["scGPT", "Geneformer"] for c in ["kNN", "LR"]
         if f"{m} cancer + {c}" in wide and f"{m} + {c}" in wide]
if pairs:
    fig, axs = plt.subplots(1, len(pairs), figsize=(2.4 * len(pairs) + 1.2, 0.8 + 0.3 * len(studies)), sharey=True)
    axs = np.atleast_1d(axs); ys = np.arange(len(studies))[::-1]
    lim = max(0.02, np.nanmax(np.abs([wide[a] - wide[b] for a, b in pairs])) * 1.15)
    for ax, (a, b) in zip(axs, pairs):
        d = (wide[a] - wide[b]).values; c = FAMILY[family(a)]
        ax.axvline(0, color=TEXT2, linewidth=0.8)
        ax.hlines(ys, 0, d, color=c, linewidth=2)
        ax.scatter(d, ys, s=30, color=c, edgecolor="white", linewidth=1, zorder=3)
        ax.axvline(np.nanmedian(d), color=c, linestyle="--", linewidth=1.2)
        row = tt[(tt.method == a) & (tt.reference == b)].iloc[0]
        ax.set_title(f"{b.replace(' + ', ', ')}\nmedian Δ {row.median_diff:+.3f}, Holm p {row.p_holm:.2f}", fontsize=8.5, loc="left")
        ax.set_xlim(-lim, lim); ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        ax.set_xlabel("Δ balanced accuracy\n(cancer − standard)")
    axs[0].set_yticks(ys, studies)
    fig.suptitle("Cancer-specific vs standard checkpoint, same model and classifier (right of 0 = cancer checkpoint better)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig_standard_vs_cancer")
print(f"wrote tables and figures to {D}")
