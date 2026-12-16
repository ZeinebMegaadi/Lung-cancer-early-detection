"""Figures for the report, drawn ONLY from saved CSVs (cv/, final/, test/) and the training cohort.
Every figure states its population and sample size in the title or axis label."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import config as C  # noqa: E402
from . import data, metrics  # noqa: E402

FIG = C.RESULTS / "figures"
# dataviz reference palette: the first three categorical slots (validated all-pairs), neutrals for references
COLOR = {
    "logreg_reduced": "#257de0",
    "logreg_full": "#f47230",
    "xgb_reduced": "#00b894",
    "xgb_full": "#8a8985",
    "logreg_age_only": "#b8b8b4",
    "logreg_age_smoking": "#8a8985",
    "uspstf_proxy": "#191919",
}
LABEL = {
    "logreg_age_only": "LR, age only",
    "logreg_age_smoking": "LR, age + ever-smoking",
    "logreg_reduced": "LR, reduced (primary)",
    "xgb_reduced": "XGBoost, reduced",
    "logreg_full": "LR, full (sensitivity)",
    "xgb_full": "XGBoost, full",
    "uspstf_proxy": "USPSTF-age/ever-smoking proxy",
    "lr_reduced": "LR, reduced (primary)",
    "lr_full": "LR, full (sensitivity)",
}
TEST_KEY = {"lr_reduced": "logreg_reduced", "lr_full": "logreg_full", "xgb_reduced": "xgb_reduced"}
OP_LABEL = {
    "recall_0.60": "recall-0.60 threshold",
    "max_f1": "max-F1 threshold",
    "matched_workload": "matched-workload threshold",
    "fixed_0.5": "threshold 0.5",
    "rule": "proxy rule",
}


def _style():
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e3",
            "grid.linewidth": 0.6,
            "font.size": 9,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "axes.edgecolor": "#666666",
            "xtick.color": "#444444",
            "ytick.color": "#444444",
        }
    )


def _save(fig, name, rect=None):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def _strip(ax, groups, metric, order, ref=None, ref_label=None):
    for i, a in enumerate(order):
        v = groups.get_group(a)[metric].to_numpy()
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        ax.scatter(v, i + jitter, s=12, color=COLOR.get(a, "#8a8985"), alpha=0.6, linewidths=0)
        ax.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color="#191919", lw=2)
    ax.set_yticks(range(len(order)), [LABEL[a] for a in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    if ref is not None:
        ax.axvline(ref, color="#666666", ls="--", lw=1)
        ax.text(ref, len(order) - 0.45, f" {ref_label}", fontsize=7.5, color="#444444", va="bottom")


# ---------------------------------------------------------------- descriptive (training rows only)
def descriptive():
    d = data.load_cohort("train")
    y = d["lung_cancer"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    by = d.groupby("year")["lung_cancer"].agg(["sum", "size"])
    axes[0].bar(by.index.astype(str), 100 * by["sum"] / by["size"], color="#257de0", width=0.6)
    for x, (s, n) in enumerate(by.itertuples(index=False)):
        axes[0].text(x, 100 * s / n, f"{s}/{n:,}", ha="center", va="bottom", fontsize=7)
    axes[0].set(
        ylabel="Cases (% of adults)",
        xlabel="Survey year",
        title=f"Reported lung-cancer history by year\n(training rows, n = {len(d):,}, {int(y.sum())} cases)",
    )
    yrs = d.loc[y == 1, "years_since_dx"].dropna()
    axes[1].hist(yrs, bins=np.arange(0, yrs.max() + 2) - 0.5, color="#257de0", edgecolor="white", linewidth=0.4)
    axes[1].axvline(2.5, color="#f47230", lw=1.2, ls="--")
    axes[1].text(
        2.7,
        axes[1].get_ylim()[1] * 0.9,
        "≤ 2 years:\nrecent-diagnosis\nsensitivity",
        fontsize=7,
        color="#444444",
        va="top",
    )
    axes[1].set(
        xlabel="Years from diagnosis to interview",
        ylabel="Cases",
        title=f"Time since diagnosis (training cases with an\nexact interval, n = {len(yrs)} of {int(y.sum())})",
    )
    _save(fig, "desc_target_and_timing")

    fields = list(C.CATEGORIES) + ["age"]
    miss = {f: 100 * (d[f] == "Unknown").mean() if f != "age" else 100 * d["age"].isna().mean() for f in fields}
    miss = pd.Series(miss).sort_values()
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.barh(miss.index, miss.values, color="#257de0", height=0.6)
    for i, v in enumerate(miss.values):
        ax.text(v, i, f" {v:.2f}%", va="center", fontsize=7)
    ax.set(
        xlabel="'Unknown' / missing answers (% of training rows)",
        title=f"Missing answers per input field (training rows, n = {len(d):,})",
    )
    ax.set_xlim(0, miss.max() * 1.25)
    _save(fig, "desc_missingness")


# ---------------------------------------------------------------- cross-validation
def cv_figures():
    out = C.RESULTS / "cv"
    fm = pd.read_csv(out / "fold_metrics.csv")
    om = pd.read_csv(out / "operating_points.csv")
    a = fm[fm["cohort"] == "all"]
    g = a.groupby("analysis")
    order = ["logreg_age_only", "logreg_age_smoking", "logreg_reduced", "xgb_reduced", "logreg_full", "xgb_full"]
    prev = a["prevalence"].mean()
    r0 = a[(a["analysis"] == "logreg_reduced") & (a["rep"] == 0)]
    n, cases = int(r0["n"].sum()), int(r0["cases"].sum())  # one repetition covers every training row once
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    _strip(axes[0], g, "ap", order, prev, f"prevalence {prev:.4f}")
    axes[0].set(xlabel="Average precision (AP)", xlim=(0, None))
    _strip(axes[1], g, "roc_auc", order, 0.5, "chance")
    axes[1].set(xlabel="ROC-AUC", xlim=(0.45, 1))
    fig.suptitle(
        f"Repeated grouped CV, outer-validation folds (5 folds x 5 repetitions = 25 dots; bar = mean)\n"
        f"training rows: {n:,} adults, {cases} cases; each fold about {n // 5:,} adults and {cases // 5} cases",
        fontsize=9.5,
    )
    _save(fig, "cv_discrimination_by_fold")

    # reduced vs full, paired by fold
    r = g.get_group("logreg_reduced").set_index(["rep", "fold"])
    f = g.get_group("logreg_full").set_index(["rep", "fold"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1))
    for ax, m, lab in ((axes[0], "ap", "AP"), (axes[1], "roc_auc", "ROC-AUC")):
        ax.scatter(r[m], f.loc[r.index, m], s=16, color="#257de0", alpha=0.75, linewidths=0)
        lo, hi = min(r[m].min(), f[m].min()), max(r[m].max(), f[m].max())
        pad = (hi - lo) * 0.08
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#666666", ls="--", lw=1)
        ax.set(
            xlabel=f"{lab}, reduced feature set",
            ylabel=f"{lab}, full feature set",
            title=f"{int((f.loc[r.index, m] > r[m]).sum())} of {len(r)} folds above the diagonal",
        )
    fig.suptitle("Reduced vs full feature set, logistic regression, same 25 outer folds (training rows)", fontsize=9.5)
    _save(fig, "cv_reduced_vs_full")

    # PR / ROC / calibration: repetition 0, out-of-fold scores of the same procedure pooled over its 5 folds
    oof = pd.read_csv(out / "oof_all.csv.gz")
    y = oof["y"].to_numpy()
    rule = oof["proxy"].to_numpy()
    rc = metrics.confusion(y, rule)
    show = ["logreg_reduced", "logreg_full", "xgb_reduced"]
    _curves(
        {a_: oof[f"{a_}_rep0"].to_numpy() for a_ in show},
        y,
        rc,
        f"repeated-CV repetition 0, out-of-fold predictions pooled over 5 folds\n(training rows, n = {len(y):,}, "
        f"{int(y.sum())} cases)",
        "cv",
    )
    _calibration(
        {a_: oof[f"{a_}_rep0"].to_numpy() for a_ in show},
        y,
        f"Calibration, repetition-0 out-of-fold predictions (training rows, n = {len(y):,}, {int(y.sum())} cases)",
        "cv_calibration",
    )

    # confusion matrices: repetition 0, counts summed over its 5 folds (thresholds differ by fold)
    o0 = om[(om["cohort"] == "all") & (om["rep"] == 0)]
    panels = [("logreg_reduced", "recall_0.60"), ("logreg_reduced", "max_f1"), ("uspstf_proxy", "rule")]
    _confusions(
        [
            (
                LABEL[a_] + ("" if op == "rule" else f"\n{OP_LABEL[op]} (per-fold, inner-chosen)"),
                o0[(o0["analysis"] == a_) & (o0["operating_point"] == op)][["tn", "fp", "fn", "tp"]].sum(),
            )
            for a_, op in panels
        ],
        f"Outer-validation confusion counts, repetition 0, summed over 5 folds (training rows, n = {len(y):,})",
        "cv_confusion",
    )

    # threshold transfer: realized outer recall / flag rate at the inner-chosen recall-0.60 threshold
    t = om[(om["cohort"] == "all") & (om["operating_point"] == "recall_0.60")]
    tg = t.groupby("analysis")
    order2 = ["logreg_age_smoking", "logreg_reduced", "xgb_reduced", "logreg_full", "xgb_full"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    _strip(axes[0], tg, "recall", order2, C.RECALL_TARGET, "inner target 0.60")
    axes[0].set(xlabel="Outer-fold recall at the inner-chosen threshold", xlim=(0.3, 0.9))
    _strip(axes[1], tg, "flagged_pct", order2)
    axes[1].set(xlabel="Adults flagged (% of outer fold)")
    fig.suptitle(
        "Does a threshold chosen on inner predictions keep its meaning on the refitted model?\n"
        "(25 outer folds per model, training rows)",
        fontsize=9.5,
    )
    _save(fig, "cv_threshold_transfer")

    # recent-diagnosis sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for j, (m, lab) in enumerate((("roc_auc", "ROC-AUC"), ("lift", "AP / prevalence (lift over chance)"))):
        ax = axes[j]
        for i, a_ in enumerate(["logreg_age_smoking", "logreg_reduced", "logreg_full"]):
            for k, (coh, mk) in enumerate((("all", "o"), ("recent", "^"))):
                s = fm[(fm["cohort"] == coh) & (fm["analysis"] == a_)].copy()
                s["lift"] = s["ap"] / s["prevalence"]
                yy = i + (k - 0.5) * 0.35
                ax.scatter(s[m], np.full(len(s), yy), s=10, marker=mk, color=COLOR[a_], alpha=0.55, linewidths=0)
                ax.plot([s[m].mean()] * 2, [yy - 0.13, yy + 0.13], color="#191919", lw=2)
        ax.set_yticks(range(3), [LABEL[a_] for a_ in ["logreg_age_smoking", "logreg_reduced", "logreg_full"]])
        ax.set(xlabel=lab)
    h = [
        axes[0].scatter([], [], marker="o", color="#666666", label="all cases (lifetime history)"),
        axes[0].scatter([], [], marker="^", color="#666666", label="only cases diagnosed ≤ 2 years before interview"),
    ]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.9))
    rec = fm[(fm["cohort"] == "recent") & (fm["analysis"] == "logreg_reduced") & (fm["rep"] == 0)]
    fig.suptitle(
        f"Recent-diagnosis sensitivity, training rows, 25 folds per model (recent cohort: {int(rec['n'].sum()):,} "
        f"adults, {int(rec['cases'].sum())} cases)",
        fontsize=9.5,
    )
    _save(fig, "cv_recent_vs_all", rect=(0, 0, 1, 0.84))


def _curves(scores, y, rule_c, subtitle, prefix):
    prev = y.mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for a_, p in scores.items():
        pr, rc, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(rc, pr, color=COLOR[a_], lw=1.6, label=LABEL[a_])
        axes[1].plot(fpr, tpr, color=COLOR[a_], lw=1.6, label=LABEL[a_])
    axes[0].axhline(prev, color="#666666", ls="--", lw=1, label=f"prevalence {prev:.4f} (no skill)")
    axes[0].plot(
        rule_c["recall"],
        rule_c["precision"],
        "*",
        ms=10,
        color=COLOR["uspstf_proxy"],
        label="USPSTF-age/ever-smoking proxy",
    )
    axes[0].set(xlabel="Recall", ylabel="Precision (axis capped at 0.20)", ylim=(0, 0.2), title="Precision-recall")
    axes[1].plot([0, 1], [0, 1], color="#666666", ls="--", lw=1, label="chance")
    axes[1].plot(
        1 - rule_c["specificity"],
        rule_c["recall"],
        "*",
        ms=10,
        color=COLOR["uspstf_proxy"],
        label="USPSTF-age/ever-smoking proxy",
    )
    axes[1].set(xlabel="False-positive rate (1 - specificity)", ylabel="Recall (true-positive rate)", title="ROC")
    axes[0].legend(loc="upper right")
    fig.suptitle(subtitle, fontsize=9.5)
    _save(fig, f"{prefix}_pr_roc")


def _calibration(scores, y, title, name):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    top = 0
    for a_, p in scores.items():
        rel = pd.DataFrame(metrics.reliability(y, p, 10))
        top = max(top, rel["mean_p"].max(), rel["observed"].max())
        axes[0].plot(rel["mean_p"], rel["observed"], "o-", color=COLOR[a_], ms=4, lw=1.3, label=LABEL[a_])
        axes[1].plot(
            np.arange(1, len(rel) + 1),
            rel["observed"] / rel["mean_p"].where(rel["mean_p"] > 0),
            "o-",
            color=COLOR[a_],
            ms=4,
            lw=1.3,
        )
    axes[0].plot([0, top * 1.05], [0, top * 1.05], color="#666666", ls="--", lw=1, label="perfect calibration")
    axes[0].set(
        xlabel="Mean predicted probability (decile of score)",
        ylabel="Observed proportion of cases",
        title="Reliability by score decile",
    )
    axes[0].legend(loc="upper left")
    axes[1].axhline(1, color="#666666", ls="--", lw=1)
    axes[1].set(
        xlabel="Score decile (1 = lowest)", ylabel="Observed / expected", title="O/E by decile", xticks=range(1, 11)
    )
    fig.suptitle(title, fontsize=9.5)
    _save(fig, name)


def _confusions(panels, title, name):
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.9))
    for ax, (lab, c) in zip(np.atleast_1d(axes), panels, strict=True):
        cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], float)
        share = cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            ax.text(
                j,
                i,
                f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]}\n{int(cm[i, j]):,}\n{100 * share[i, j]:.1f}% of row",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if share[i, j] > 0.55 else "#191919",
            )
        ax.set_xticks([0, 1], ["not flagged", "flagged"])
        ax.set_yticks([0, 1], ["non-case", "case"])
        ax.grid(False)
        ax.set_title(lab, fontsize=8)
    fig.suptitle(title, fontsize=9)
    _save(fig, name)


# ---------------------------------------------------------------- final models and the single test evaluation
def test_figures():
    out = C.RESULTS / "test"
    pr = pd.read_csv(out / "test_predictions.csv.gz")
    ops = pd.read_csv(out / "test_operating_points.csv")
    y = pr["y"].to_numpy()
    rc = metrics.confusion(y, pr["proxy"].to_numpy())
    scores = {TEST_KEY[m]: pr[m].to_numpy() for m in ("lr_reduced", "lr_full", "xgb_reduced")}
    _curves(scores, y, rc, f"Held-out test set, frozen models (n = {len(y):,}, {int(y.sum())} cases)", "test")
    _calibration(
        scores, y, f"Calibration on the held-out test set (n = {len(y):,}, {int(y.sum())} cases)", "test_calibration"
    )
    a = ops[ops["subset"] == "all"]
    panels = [
        (
            f"{LABEL['logreg_reduced']}\n{OP_LABEL[op]} (frozen)",
            a[(a["model"] == "lr_reduced") & (a["operating_point"] == op)].iloc[0],
        )
        for op in ("recall_0.60", "max_f1")
    ]
    panels.append((LABEL["uspstf_proxy"], a[a["model"] == "uspstf_proxy"].iloc[0]))
    _confusions(
        panels, f"Held-out test set confusion matrices (n = {len(y):,}, {int(y.sum())} cases)", "test_confusion"
    )


def make_all():
    _style()
    descriptive()
    if (C.RESULTS / "cv" / "fold_metrics.csv").exists():
        cv_figures()
    if (C.RESULTS / "test" / "test_predictions.csv.gz").exists():
        test_figures()
