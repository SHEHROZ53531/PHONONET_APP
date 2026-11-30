"""Result analysis for the dashboard (pandas / scipy only, no Streamlit)."""
import os
import numpy as np, pandas as pd
from scipy import stats

SEVS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
NAMES = {"TFIDF-Word-LR": "TF-IDF word + LR", "TFIDF-Char-LR": "TF-IDF char + LR", "Char-CNN": "Char-CNN",
         "Char-BiLSTM": "Char-BiLSTM", "Char-BiLSTM-Attn": "Char-BiLSTM-Attn", "PhonoNet-masked": "PhonoNet",
         "PhonoNet-unmasked": "PhonoNet (unmasked)", "XLM-R": "XLM-R"}
COLORS = {"TF-IDF word + LR": "#8c8c8c", "TF-IDF char + LR": "#2ca02c", "Char-CNN": "#9467bd",
          "Char-BiLSTM": "#8c564b", "Char-BiLSTM-Attn": "#e377c2", "PhonoNet (unmasked)": "#ffbb78",
          "PhonoNet": "#ff7f0e", "XLM-R": "#1f77b4"}
T4 = stats.t.ppf(0.975, 4)

def load_per_run(data_dir):
    """One macro-F1 per (model, severity, training seed): noise seeds are averaged first."""
    m = pd.read_csv(os.path.join(data_dir, "multiseed_results.csv")); m = m[m.model == "XLM-R"]
    b = pd.read_csv(os.path.join(data_dir, "baselines_results.csv"))
    cols = ["model", "train_seed", "severity", "noise_seed", "f1"]
    a = pd.concat([b[cols], m[cols]])
    return a.groupby(["model", "severity", "train_seed"])["f1"].mean().reset_index()

def vec(pr, key, s):
    return pr[(pr.model == key) & (pr.severity == s)].sort_values("train_seed").f1.values

def mean_sd_ci(pr, key):
    rows = []
    for s in SEVS:
        v = vec(pr, key, s); n = len(v)
        sd = v.std(ddof=1) if n > 1 else 0.0
        rows.append({"severity": s, "mean": v.mean(), "sd": sd, "ci": T4 * sd / np.sqrt(n) if n > 1 else 0.0, "n": n})
    return pd.DataFrame(rows)

def summary_table(pr, keys):
    rows = []
    for k in keys:
        c, h = vec(pr, k, 0.0), vec(pr, k, 0.5)
        rows.append({"Model": NAMES[k], "Clean F1": round(c.mean(), 4), "F1 at s=0.5": round(h.mean(), 4),
                     "Drop (points)": round(100 * (c.mean() - h.mean()), 2),
                     "Retained (%)": round(100 * h.mean() / c.mean(), 1),
                     "Std clean": round(c.std(ddof=1), 4) if len(c) > 1 else None})
    return pd.DataFrame(rows)

def ablation_table(pr):
    spec = [("Char-CNN", "Char-CNN", "yes", "-", "-"), ("Char-BiLSTM", "Char-BiLSTM", "-", "yes", "-"),
            ("Char-BiLSTM-Attn", "Char-BiLSTM-Attn", "-", "yes", "yes"),
            ("PhonoNet (unmasked)", "PhonoNet-unmasked", "yes", "yes", "yes"), ("PhonoNet", "PhonoNet-masked", "yes", "yes", "yes")]
    rows = []
    for label, key, cnn, lstm, att in spec:
        c, h = vec(pr, key, 0.0), vec(pr, key, 0.5)
        rows.append({"Model": label, "CNN": cnn, "BiLSTM": lstm, "Attention": att,
                     "Clean F1": f"{c.mean():.3f} ± {c.std(ddof=1):.3f}", "F1 at s=0.5": f"{h.mean():.3f} ± {h.std(ddof=1):.3f}",
                     "_clean": c.mean(), "_noisy": h.mean()})
    return pd.DataFrame(rows)

def paired_tables(pr, a="XLM-R", b="PhonoNet-masked"):
    """(1) absolute-F1 gap per severity, (2) degradation from clean text per severity; paired t-tests over 5 seeds."""
    gap, deg = [], []
    for s in SEVS:
        x, y = vec(pr, a, s), vec(pr, b, s)
        gap.append({"Severity": s, "XLM-R": round(x.mean(), 4), "PhonoNet": round(y.mean(), 4),
                    "Gap (PhonoNet - XLM-R)": round(y.mean() - x.mean(), 4),
                    "p (paired t)": round(stats.ttest_rel(y, x).pvalue, 3), "PhonoNet wins": f"{int((y > x).sum())}/5"})
    for s in SEVS[1:]:
        dx, dy = vec(pr, a, 0.0) - vec(pr, a, s), vec(pr, b, 0.0) - vec(pr, b, s)
        d = dx - dy
        deg.append({"Severity": s, "XLM-R drop": round(dx.mean(), 4), "PhonoNet drop": round(dy.mean(), 4),
                    "Difference": round(d.mean(), 4), "PhonoNet drops less": f"{int((d > 0).sum())}/5",
                    "p (paired t)": round(stats.ttest_rel(dx, dy).pvalue, 3)})
    return pd.DataFrame(gap), pd.DataFrame(deg)

def efficiency_table(data_dir):
    p = os.path.join(data_dir, "efficiency_results.csv")
    return pd.read_csv(p) if os.path.exists(p) else None
