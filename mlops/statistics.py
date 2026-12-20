import numpy as np
import pandas as pd


def compare_errors(y, baseline, candidate, groups, repeats=10000, seed=42):
    arrays = [np.asarray(v) for v in (y, baseline, candidate, groups)]
    if not len(arrays[0]) or len({len(v) for v in arrays}) != 1:
        raise ValueError("Inputs must have equal, nonzero lengths")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    truth, first, second = [v.astype(float) for v in arrays[:3]]
    if not all(np.isfinite(v).all() for v in (truth, first, second)) or pd.isna(arrays[3]).any():
        raise ValueError("Missing or non-finite values")
    differences = np.abs(truth - first) - np.abs(truth - second)
    clusters = pd.DataFrame({"group": arrays[3], "difference": differences}).groupby("group")["difference"].agg(["sum", "size"])
    if len(clusters) < 2:
        raise ValueError("At least two independent listings are required")
    sums, sizes = clusters["sum"].to_numpy(), clusters["size"].to_numpy()
    observed = float(differences.mean())
    rng = np.random.default_rng(seed)
    bootstrap, extreme = [], 0
    for start in range(0, repeats, 100):
        n = min(100, repeats - start)
        indices = rng.integers(0, len(sums), size=(n, len(sums)))
        bootstrap.extend(sums[indices].sum(axis=1) / sizes[indices].sum(axis=1))
        signs = rng.choice([-1, 1], size=(n, len(sums)))
        null = (signs * sums).sum(axis=1) / sizes.sum()
        extreme += int((np.abs(null) >= abs(observed) - 1e-12).sum())
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {"baseline_mae": float(np.abs(truth - first).mean()),
            "candidate_mae": float(np.abs(truth - second).mean()),
            "mae_improvement": observed, "ci_95_low": float(low), "ci_95_high": float(high),
            "permutation_p": (extreme + 1) / (repeats + 1),
            "rows": len(truth), "listings": len(sums)}
