"""CPU-only example using synthetic predictions, not benchmark results."""

import numpy as np

from arcqr import Record, fit, iou


def example(rng, clutter):
    truth = np.zeros((32, 32), dtype=bool)
    y, x = rng.integers(4, 23, size=2)
    truth[y:y+3, x:x+3] = True
    base = rng.uniform(0.01, 0.15, truth.shape)
    base[truth] = 0.85
    base[y, x:x+3] = 0.4  # Base misses one edge.
    candidate = base.copy()
    candidate[truth] = 0.9
    if clutter:
        candidate[1:5, 26:30] = 0.75  # Extra foreground can outweigh recovery.
    return base, candidate, truth


def main():
    rng = np.random.default_rng(42)
    records = []
    for source, target in [("A", "B"), ("B", "A")]:
        for i in range(20):
            pair = example(rng, clutter=i % 2 == 1)
            records.append(Record.from_maps(source, target, *pair))
    selector = fit(records, held_out="C")
    print(f"Synthetic demo | threshold: {selector.threshold:.4f}")
    for clutter in (False, True):
        base, candidate, truth = example(rng, clutter)
        mask, branch, score = selector.select(base, candidate)
        print(f"clutter={clutter!s:5} | {branch:9} | predicted gain: {score:+.4f}"
              f" | selected IoU: {iou(mask, truth):.4f}")


if __name__ == "__main__":
    main()
