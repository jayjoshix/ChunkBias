"""Exploratory global valid versus equal-window ridge control on the separate toy sample."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from chunkbias.audit import coefficients

ROOT = Path(__file__).resolve().parent


def ridge():
    """Fit separate predictions for each offset. Hold out entire episodes."""

    rows = pq.read_table(ROOT.parent / "samples/toys/data").to_pylist()
    x = np.array([r["observation.state"] for r in rows])
    y = np.array([r["action"] for r in rows])
    ep = np.array([r["episode_index"] for r in rows])
    assert np.array_equal(np.unique(ep), np.arange(18))
    assert all(i == r["index"] for i, r in enumerate(rows))
    h = 50
    ix = np.arange(len(x))[:, None] + np.arange(h)
    ends = np.repeat(np.cumsum(np.bincount(ep)), np.bincount(ep))
    valid = ix < ends[:, None]
    tail = ix >= ends[:, None] - 10
    res = []
    for k in range(6):
        train = ep % 6 != k
        X = (x - x[train].mean(0)) / x[train].std(0)
        X = np.c_[X, np.ones(len(x))]
        Y = (y - y[train].mean(0)) / y[train].std(0)
        v = valid.sum(1)
        arms = coefficients(v, v[train].sum(), train.sum(), 1.0)
        for arm, w in [
            ("valid", arms["pooled"]),
            ("window", arms["window"]),
            ("hold", arms["pooled"]),
        ]:
            scores = np.zeros_like(ix, dtype=float)
            for j in range(h):
                use = valid[:, j] & train
                test = valid[:, j] & ~train
                A = X[use]
                wt = np.broadcast_to(w, v.shape)[use, None]
                if arm == "hold":
                    pred = (x[test] - y[train].mean(0)) / y[train].std(0)
                else:
                    coef = np.linalg.solve(
                        A.T @ (A * wt) + 1e-6 * np.eye(A.shape[1]), A.T @ (Y[ix[use, j]] * wt)
                    )
                    pred = X[test] @ coef
                scores[test, j] = np.mean((pred - Y[ix[test, j]]) ** 2, axis=1)
            evalmask = valid & ~train[:, None]
            res.append(
                dict(
                    fold=k,
                    arm=arm,
                    all=scores[evalmask].mean(),
                    tail=scores[tail & evalmask].mean(),
                    first=scores[~train, 0].mean(),
                )
            )
    return res


if __name__ == "__main__":
    print(json.dumps(ridge(), indent=2))
