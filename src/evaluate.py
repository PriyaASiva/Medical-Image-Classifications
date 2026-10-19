"""Evaluate a classifier's test predictions at a clinically chosen operating point, overall and per subgroup.

Input: a CSV with one row per test image, a score column and a target column (e.g. the
`predictions.test.csv` written by the training code: class_<k> = score, target_<k> = label),
optionally joined with demographic columns (race, age group, ...).

    python -m src.evaluate --preds outputs/predictions.test.csv --label 0 --target-fpr 0.2 \
        --groups data/sample_test.csv --group-cols race age_group

The threshold is chosen once on the full test set to hit the target false-positive rate, then applied
unchanged to every subgroup. Differences in TPR/FPR between subgroups at that shared threshold are the
fairness gaps the thesis studies (a single deployed model uses one threshold for everyone).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, _, thr = roc_curve(y, scores)
    return float(thr[np.argmin(np.abs(fpr - target_fpr))])


def rates_at(y: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    pred = scores >= thr
    pos, neg = y == 1, y == 0
    return {"n": int(len(y)), "prevalence": float(pos.mean()),
            "tpr": float(pred[pos].mean()) if pos.any() else float("nan"),
            "fpr": float(pred[neg].mean()) if neg.any() else float("nan"),
            "auc": float(roc_auc_score(y, scores)) if pos.any() and neg.any() else float("nan")}


def subgroup_table(df: pd.DataFrame, score: str, target: str, thr: float, group_cols: list[str],
                   min_n: int = 30) -> pd.DataFrame:
    rows = []
    for col in group_cols:
        for value, g in df.groupby(col):
            if len(g) < min_n:
                continue
            rows.append({"attribute": col, "group": value, **rates_at(g[target].to_numpy(), g[score].to_numpy(), thr)})
    t = pd.DataFrame(rows)
    if not t.empty:
        overall = rates_at(df[target].to_numpy(), df[score].to_numpy(), thr)
        t["tpr_gap"] = t["tpr"] - overall["tpr"]
        t["fpr_gap"] = t["fpr"] - overall["fpr"]
    return t


def plot_roc(y, scores, thr, title, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y, scores)
    op = rates_at(y, scores, thr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=1.5, label=f"AUC = {op['auc']:.3f}")
    ax.plot(op["fpr"], op["tpr"], "X", ms=10, label=f"operating point TPR={op['tpr']:.2f} FPR={op['fpr']:.2f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title, xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    ax.spines[["right", "top"]].set_visible(False); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--label", type=int, default=0)
    ap.add_argument("--label-name", default="Healthy")
    ap.add_argument("--target-fpr", type=float, default=0.2)
    ap.add_argument("--groups", help="CSV aligned row-by-row with --preds holding demographic columns")
    ap.add_argument("--group-cols", nargs="*", default=[])
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()

    df = pd.read_csv(a.preds)
    score, target = f"class_{a.label}", f"target_{a.label}"
    if a.groups:
        g = pd.read_csv(a.groups)
        if len(g) != len(df):
            raise ValueError("--groups must have one row per prediction, in the same order")
        df = pd.concat([df, g[a.group_cols].reset_index(drop=True)], axis=1)

    y, s = df[target].to_numpy(), df[score].to_numpy()
    thr = threshold_at_fpr(y, s, a.target_fpr)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    result = {"label": a.label_name, "target_fpr": a.target_fpr, "threshold": thr, "overall": rates_at(y, s, thr)}
    plot_roc(y, s, thr, f"{a.label_name} - test set", out / "roc_test.png")
    if a.group_cols:
        t = subgroup_table(df, score, target, thr, a.group_cols)
        t.to_csv(out / "subgroup_metrics.csv", index=False)
        result["subgroups"] = t.to_dict(orient="records")
    (out / "evaluation.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
