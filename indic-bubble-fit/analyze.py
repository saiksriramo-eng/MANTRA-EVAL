import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")


def best_limit(counts, actual_pass):
    """Find the count cutoff (pass if count <= limit) with highest accuracy."""
    best_acc = -1.0
    best_limits = []
    for lim in range(1, int(counts.max()) + 2):
        acc = ((counts <= lim) == actual_pass).mean()
        if acc > best_acc:
            best_acc = acc
            best_limits = [lim]
        elif acc == best_acc:
            best_limits.append(lim)
    return int(round(np.median(best_limits))), min(best_limits), max(best_limits), best_acc


def eval_rule(sub, count_col, lim, metric, thresh):
    actual = sub[metric] >= thresh
    pred = sub[count_col] <= lim
    fp = int((pred & ~actual).sum())   # rule approves, text overflows
    fn = int((~pred & actual).sum())   # rule rejects, text fits
    return fp, fn, fp + fn


def print_summary(box_name, metric="dom_max_px", thresholds=(12, 14, 16)):
    bdf = df[df["box"] == box_name]
    print(f"\n=== Box: {box_name} | Metric: {metric} ===")
    for thresh in thresholds:
        en = bdf[bdf["lang"] == "en"]
        en_lim, lo, hi, en_acc = best_limit(en["code_points"], en[metric] >= thresh)
        print(
            f"\nThreshold >= {thresh}px | Best EN limit <= {en_lim} "
            f"(tie range {lo}-{hi}, EN acc {int(round(en_acc * len(en)))}/{len(en)})"
        )
        print(
            "| Lang | Actual Pass | EN Limit (Code Pts) Err (FP/FN) | "
            "EN Limit (Graphemes) Err (FP/FN) | Per-Script Code Pts (Err) | "
            "Per-Script Graphemes (Err) |"
        )
        print("|------|-------------|---------------------------------|----------------------------------|---------------------------|----------------------------|")
        for lang in ["en", "hi", "te"]:
            sub = bdf[bdf["lang"] == lang]
            n = len(sub)
            n_pass = int((sub[metric] >= thresh).sum())
            fp_c, fn_c, err_c = eval_rule(sub, "code_points", en_lim, metric, thresh)
            fp_g, fn_g, err_g = eval_rule(sub, "graphemes", en_lim, metric, thresh)
            l_cp, _, _, a_cp = best_limit(sub["code_points"], sub[metric] >= thresh)
            l_gr, _, _, a_gr = best_limit(sub["graphemes"], sub[metric] >= thresh)
            e_cp = int(round((1 - a_cp) * n))
            e_gr = int(round((1 - a_gr) * n))
            print(
                f"| {lang} | {n_pass}/{n} | {err_c}/{n} ({fp_c} FP / {fn_c} FN) | "
                f"{err_g}/{n} ({fp_g} FP / {fn_g} FN) | <= {l_cp} ({e_cp}/{n}) | "
                f"<= {l_gr} ({e_gr}/{n}) |"
            )


def plot_scatter(box_name="narrow_90x80", metric="dom_max_px", thresh=14):
    bdf = df[df["box"] == box_name]
    en = bdf[bdf["lang"] == "en"]
    en_lim, _, _, _ = best_limit(en["code_points"], en[metric] >= thresh)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    colors = {"en": "#2563eb", "hi": "#ea580c", "te": "#16a34a"}
    labels = {
        "en": "English (Noto Sans)",
        "hi": "Hindi (Noto Sans Devanagari)",
        "te": "Telugu (Noto Sans Telugu)",
    }

    for ax, col, title in [
        (axes[0], "code_points", "Code Points vs. Max Fitting Font Size"),
        (axes[1], "graphemes", "Grapheme Clusters vs. Max Fitting Font Size"),
    ]:
        for lang in ["en", "hi", "te"]:
            sub = bdf[bdf["lang"] == lang]
            ax.scatter(
                sub[col],
                sub[metric],
                color=colors[lang],
                label=labels[lang],
                s=55,
                alpha=0.85,
            )
        ax.axhline(thresh, color="#6b7280", linestyle="--", linewidth=1.2, label=f"{thresh} px fit threshold")
        ax.axvline(en_lim, color="#dc2626", linestyle=":", linewidth=1.4, label=f"EN limit (<= {en_lim})")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Code points" if col == "code_points" else "Grapheme clusters")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Max fitting font size (px, Chrome DOM)")
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.suptitle(
        "Narrow Speech Bubble Proxy (90 x 80 px): Why an English Limit Fails Indic Scripts",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    out_file = f"scatter_{box_name}.png"
    plt.savefig(out_file, dpi=180)
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    print_summary("narrow_90x80", "dom_max_px", thresholds=(12, 14, 16))
    print_summary("narrow_90x80", "canvas_max_px", thresholds=(14,))
    print_summary("wide_140x90", "dom_max_px", thresholds=(14,))
    plot_scatter("narrow_90x80", "dom_max_px", thresh=14)
