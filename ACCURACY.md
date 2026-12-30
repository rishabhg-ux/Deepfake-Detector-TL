# Accuracy notes

Evaluated on the official Celeb-DF v2 test list (518 videos: 178 real, 340 fake) using the same pipeline as the app: MTCNN, EfficientNet-B4 with SBI weights, 8 frames, mean score, threshold 0.65. No settings were tuned on these videos.

| Metric | Value |
|---|---|
| AUC | 0.907 (95% range 0.880 to 0.931) |
| Balanced accuracy | 82.4% |
| Accuracy | 83.2% (always answering "Fake" gives 65.6%) |
| Precision / Recall / F1 (Fake) | 88.9% / 85.0% / 86.9% |
| Real videos wrongly called Fake | 20.2% (36 of 178) |
| Fake videos missed | 15.0% (51 of 340) |

## By source
| Source | Videos | Classified correctly |
|---|---|---|
| Celeb-real | 108 | 89.8% |
| Celeb-synthesis (fake) | 340 | 85.0% |
| YouTube-real | 70 | 64.3% |

![Evaluation plots](results/evaluation_plots.png)

## Where it fails
- Real YouTube videos are flagged as Fake far more often than real celebrity videos. The cause is not yet known.
- Some face swaps receive low scores and are missed.
- In a separate one-image test, compression hid fakes (see the Phase 2 notebook).

## Files
- `results/test_split.csv`: file names, labels, scores and verdicts
- `results/metrics.csv`: the metrics above
- `notebooks/04_evaluation.ipynb`: code to reproduce them (needs your own copy of Celeb-DF v2)
