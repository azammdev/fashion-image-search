# Initial experiment

Run date: 2026-10-25. Python 3.12, PyTorch 2.14.1, Torchvision 0.29.1.
Hardware: Apple M5, 16 GB memory. Training device: MPS. Seed: 42.

Architecture and settings are documented in the README. Training used 54,000 images;
validation used 6,000. No augmentation or hyperparameter search was performed.

| Epoch | Training loss | Validation loss | Training accuracy | Validation accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.5394 | 0.3608 | 80.74% | 86.78% |
| 2 | 0.3427 | 0.2932 | 87.66% | 88.73% |
| 3 | 0.2956 | 0.2436 | 89.25% | 91.07% |
| 4 | 0.2649 | 0.2347 | 90.43% | 91.30% |
| 5 | 0.2376 | 0.2306 | 91.21% | 91.53% |

Epoch 5 had the lowest validation loss and was evaluated on the official 10,000-image
test set. Classification accuracy was **90.06%** and macro F1 was **0.9008**.

| Retrieval method | Precision@5 | Hit rate@5 |
|---|---:|---:|
| Normalized raw pixels | 77.00% | 93.30% |
| CNN embeddings | 88.76% | 96.80% |

Both methods used the same 1,000 stratified test queries and 5,000 stratified training
catalog images. CNN embeddings improved category Precision@5 by 11.76 percentage points.
Relevance means matching category labels; this experiment does not measure subjective
style similarity or performance on ordinary photographs.

Checkpoint SHA-256:

```text
ada4a3ce6f4426c121155382a626bdfee00d24f34979917f353eb0bfa807afc2
```

The complete per-class report and confusion matrix are in the locally generated
`artifacts/evaluation.json`. Raw epoch measurements are in `artifacts/training.json`.
These larger generated artifacts and the model are excluded from Git and can be regenerated
using the README commands. Future runs can differ across devices and library versions.
