# ARCQR | Infrared small-target mask selection

**Auxiliary-Record Candidate-Quality Routing** chooses one complete segmentation
mask for each image. Given two aligned probability maps, should a system keep
the **Base** prediction or switch to the **Candidate**?

This repository implements the **Ridge selector** from *Utility-Based Mask
Selection for Cross-Dataset Infrared Small-Target Segmentation*. It starts
with two predictions, not a raw infrared image. Detector training, datasets,
weights and the experimental prediction archive are not included.

## Quick start

In a clean Python environment, run from the repository root:

```bash
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

Tested with Python 3.9.23 on CPU. No GPU or data download is needed for the demo.
The demo uses synthetic 32 × 32 maps and a fixed seed (42). In one example
the Candidate recovers a missing edge. In the other it also introduces a
false component, so the selector keeps Base. These are examples of the
decision rule, not benchmark scores.

## Use your own predictions

For each historical image, provide two probability maps and a binary annotation.
Use aligned, unpadded 2D arrays of the same shape. Maps must contain finite
probabilities in `[0, 1]`; convert logits first. Use `0` for background and `1`
for foreground in the annotation.

```python
from arcqr import Record, fit

# historical_samples yields (source, target, base_probs, candidate_probs, truth).
# source = detector training dataset; target = image dataset.
records = [Record.from_maps(*sample) for sample in historical_samples]
selector = fit(records, held_out="C")

# No annotation is needed at inference.
mask, branch, predicted_gain = selector.select(new_base, new_candidate)
print(branch, predicted_gain, selector.threshold)
```

Use consistent dataset identifiers. To evaluate on `C`, supply at least two
other transfer directions, e.g. `A → B` and `B → A`. The selector drops
same-dataset records and all records with `C` in **either** role. Use historical
predictions from images separate from evaluation data, including across aliases.

## How it works

1. `descriptor` computes 43 features: 14 per branch, 7 Candidate summaries
   and 8 pairwise changes. They describe response strength, entropy, connected
   components, Euler number, threshold stability and disagreement.
2. The label is `IoU(Candidate, truth) - IoU(Base, truth)`. Each inner fold
   holds out one ordered transfer direction and fits a fresh standardizer and
   Ridge regressor (`alpha=1`) on the other directions.
3. Out-of-fold scores determine the threshold that maximizes pooled image IoU.
   Ties favor the smallest threshold. The model is then refitted on all eligible
   records and frozen.
4. `select` returns Candidate only when its predicted gain **exceeds** the
   learned threshold. Otherwise it returns Base. Both binary masks use `p > 0.5`.
   The returned mask is boolean; no pixels from the two masks are blended.

The selector was developed for target-present images. Empty-scene false-alarm
suppression requires separate evaluation.
