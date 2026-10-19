import numpy as np
import pandas as pd

from src.evaluate import rates_at, subgroup_table, threshold_at_fpr


def test_threshold_hits_target_fpr():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    s = y + rng.normal(0, 1, 5000)
    thr = threshold_at_fpr(y, s, 0.2)
    assert abs(rates_at(y, s, thr)["fpr"] - 0.2) < 0.01


def test_subgroup_gap_is_detected():
    rng = np.random.default_rng(1)
    n = 4000
    group = rng.choice(["a", "b"], n)
    y = rng.integers(0, 2, n)
    noise = np.where(group == "b", 2.0, 0.5)   # model is worse on group b
    df = pd.DataFrame({"class_0": y + rng.normal(0, noise), "target_0": y, "grp": group})
    thr = threshold_at_fpr(df.target_0.values, df.class_0.values, 0.2)
    t = subgroup_table(df, "class_0", "target_0", thr, ["grp"]).set_index("group")
    assert t.loc["a", "auc"] > t.loc["b", "auc"] + 0.1
