"""ARCQR: select one complete mask from two aligned probability maps."""

from dataclasses import dataclass
from math import exp, log

import numpy as np
from skimage.measure import euler_number, label
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def _branch(p):
    """Nine response statistics and five structural statistics."""
    h = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    active = p[p > 0.5]
    counts, eulers = [], []
    for threshold in np.linspace(0.3, 0.7, 5):
        mask = p > threshold
        labels, count = label(mask, connectivity=2, return_num=True)
        counts.append(count)
        eulers.append(euler_number(mask, connectivity=2))
        if threshold == 0.5:
            largest = np.bincount(labels.ravel())[1:].max(initial=0)
    return dict(
        mean=p.mean(), std=p.std(), maximum=p.max(), p95=np.quantile(p, 0.95),
        entropy=h.mean(), entropy95=np.quantile(h, 0.95), area=active.size / p.size,
        active_mean=active.mean() if active.size else 0.0,
        confidence=2 * np.abs(active - 0.5).mean() if active.size else 0.0,
        count=counts[2], euler=eulers[2], count_std=np.std(counts),
        euler_std=np.std(eulers), largest=largest / max(active.size, 1),
    )


def descriptor(base, candidate):
    """Compute the 43 features in archive order without using annotations."""
    b, c = (np.asarray(x, dtype=float) for x in (base, candidate))
    if b.shape != c.shape or b.ndim != 2 or not b.size:
        raise ValueError("Expected two nonempty, aligned H x W maps.")
    for p in (b, c):
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Use finite probabilities in [0, 1], not logits.")
    b, c = (np.clip(p, 1e-6, 1 - 1e-6) for p in (b, c))
    left, right = _branch(b), _branch(c)
    delta = c - b
    diff = np.abs(delta)
    changed = (diff > 0.1).mean()
    ratio = right["area"] / max(left["area"], 1e-8)
    conf, entropy = right["confidence"], right["entropy"]
    sc, se = right["count_std"], right["euler_std"]
    reliability = (0.35 * conf + 0.25 * (1 - min(entropy / log(2), 1))
                   + 0.20 * exp(-sc) + 0.10 * exp(-se) + 0.10 * exp(-10 * changed))
    # Repeated summaries are intentional: 14 + 14 + 7 + 8.
    return np.array([
        *left.values(), *right.values(),
        reliability, conf, entropy, sc, se, ratio, changed,
        delta.mean(), diff.mean(), np.quantile(diff, 0.95),
        ((b > 0.5) != (c > 0.5)).mean(), right["area"] - left["area"], ratio,
        right["count"] - left["count"], right["euler"] - left["euler"],
    ], dtype=float)


def iou(mask, truth):
    """Image IoU of two binary masks. Two empty masks score one."""
    mask, truth = np.asarray(mask, dtype=bool), np.asarray(truth, dtype=bool)
    if mask.shape != truth.shape or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected aligned, nonempty 2D arrays.")
    union = (mask | truth).sum()
    return float((mask & truth).sum() / union) if union else 1.0


@dataclass(frozen=True)
class Record:
    source: str
    target: str
    features: np.ndarray
    base_iou: float
    candidate_iou: float

    @classmethod
    def from_maps(cls, source, target, base, candidate, truth):
        x = descriptor(base, candidate)
        return cls(source, target, x, iou(np.asarray(base) > 0.5, truth),
                   iou(np.asarray(candidate) > 0.5, truth))


@dataclass(frozen=True)
class Selector:
    model: Pipeline
    threshold: float

    def select(self, base, candidate):
        """Return a binary mask, the selected branch and the predicted gain."""
        score = float(self.model.predict(descriptor(base, candidate)[None, :])[0])
        if score > self.threshold:
            return np.asarray(candidate) > 0.5, "Candidate", score
        return np.asarray(base) > 0.5, "Base", score


def _regressor():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def fit(records, *, held_out):
    """Exclude the evaluation dataset in both roles before any fitting."""
    rows = [r for r in records if r.source != r.target
            and held_out not in (r.source, r.target)]
    directions = [(r.source, r.target) for r in rows]
    ids = {pair: i for i, pair in enumerate(sorted(set(directions)))}
    if len(ids) < 2:
        raise ValueError("Need at least two historical transfer directions after holdout.")
    groups = np.array([ids[pair] for pair in directions])
    x = np.asarray([r.features for r in rows], dtype=float)
    if x.shape != (len(rows), 43):
        raise ValueError("Expected 43 features per record.")
    x[~np.isfinite(x)] = 0.0
    b, c = np.array([(r.base_iou, r.candidate_iou) for r in rows], dtype=float).T
    if not all(np.all((v >= 0) & (v <= 1)) for v in (b, c)):
        raise ValueError("IoU values must be in [0, 1].")
    gain = c - b
    oof = np.empty(len(rows))
    for train, valid in GroupKFold(n_splits=len(ids)).split(x, groups=groups):
        model = _regressor().fit(x[train], gain[train])
        oof[valid] = model.predict(x[valid])

    quantiles = np.quantile(oof, np.linspace(0.02, 0.98, 49))
    grid = np.unique(np.r_[[-0.05, -0.02, -0.01, 0, 0.01, 0.02, 0.05], quantiles])
    # The grid is sorted, so ties select the smallest threshold.
    threshold = max(grid, key=lambda t: np.where(oof > t, c, b).mean())
    return Selector(_regressor().fit(x, gain), float(threshold))
