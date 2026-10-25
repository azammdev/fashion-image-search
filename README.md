# Fashion Image Search

A beginner-friendly deep learning project: train a small convolutional neural network
to recognize clothing categories, then use its learned features to retrieve similar images.
A dark Streamlit dashboard shows the query, predicted category, and five closest matches.

This project uses **Fashion-MNIST**, not a catalog of high-resolution product photographs.
Its images are 28×28 grayscale clothing silhouettes. Uploaded real-world photos are outside
the training distribution and may give poor results. Use the built-in held-out samples first.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).
Run the following commands from the `fashion-image-search` project directory.

```bash
uv sync
uv run fashion-search all --epochs 5
uv run streamlit run app.py
```

If you already generated the model and catalog, start only the Streamlit command.
Open the local URL printed in the terminal. To use port 8502, add `--server.port 8502`.

## Docker

Build from the project directory with Docker Desktop or a running Docker engine:

```bash
docker build -t fashion-image-search:local .
mkdir -p data artifacts
docker run --rm -p 127.0.0.1:8502:8501 \
  --mount type=bind,src="$(pwd)/data",dst=/app/data \
  --mount type=bind,src="$(pwd)/artifacts",dst=/app/artifacts \
  fashion-image-search:local
```

Open <http://localhost:8502>. Stop the existing local dashboard first if that port is in use,
or change the host port before `:8501`. The image serves Streamlit as a non-root user and
contains locked runtime dependencies, not datasets or trained weights. Mount your existing
folders to reuse the trained model. Without artifacts, the app displays setup instructions.

To prepare data and train **inside the container**, using the same persistent folders:

```bash
docker run --rm \
  --mount type=bind,src="$(pwd)/data",dst=/app/data \
  --mount type=bind,src="$(pwd)/artifacts",dst=/app/artifacts \
  fashion-image-search:local fashion-search all --epochs 5 --device cpu
```

Initial training downloads Fashion-MNIST. Linux uses CPU-only PyTorch wheels to avoid
bundling CUDA libraries; the native macOS installation keeps its MPS-capable build.
The image does not enable GPU acceleration. If Linux bind mounts reject writes, add
`--user "$(id -u):$(id -g)" -e HOME=/tmp` to the `docker run` command.

`Dockerfile` defines installation, the startup command, and an HTTP health check.
`.dockerignore` excludes `.env` files, Git history, virtual environments, datasets,
model artifacts, and caches from the build context. Model training never runs during image build.

## Using the dashboard

1. Select **Test sample** to try an image from the held-out test partition.
2. Choose a clothing category and move **Sample number** to browse examples.
3. View the predicted category and the five closest training-catalog images.
   A higher cosine score indicates a closer embedding; it is not a probability.
4. Select **Upload image** to try a PNG or JPEG. Use a single clothing item on a
   plain background. Enable **Invert colours for a white background** when appropriate.
   The preview shows the resized grayscale image actually passed to the CNN.
5. Expand **How it works and measured results** to compare CNN and pixel retrieval.

Uploads are processed in memory; this application does not write them to disk.
Both classification and search run locally on CPU in the dashboard.

## What you learn

| Concept | Where it appears |
|---|---|
| Convolution, ReLU, and pooling | CNN image feature extraction in `model.py` |
| Cross-entropy and backpropagation | Weight updates in `pipeline.run_epoch` |
| Adam optimizer | Training loop in `pipeline.train` |
| Dropout and validation | Classification head and checkpoint selection |
| Embeddings and cosine similarity | `FashionCNN.encode` and `search.nearest` |
| Fair evaluation | Held-out test queries and the shared raw-pixel baseline |
| Saving and serving a model | State dictionary checkpoint and Streamlit inference |

## Running the pipeline

The first pipeline run downloads the dataset, trains the model, creates a catalog of
5,000 training images, and evaluates the saved model. Internet access is needed for
installation and the initial data download. Subsequent training and inference run locally.
There are no API keys, LLM calls, or paid services.

The default device is CUDA when available, otherwise Apple MPS, otherwise CPU.
Override it with `--device cpu`, `--device mps`, or `--device cuda`.
Training duration depends on hardware; five epochs is an initial experiment, not a
guarantee of a particular accuracy.

Run stages separately:

```bash
uv run fashion-search download
uv run fashion-search train --epochs 5 --seed 42
uv run fashion-search index --gallery-size 5000
uv run fashion-search evaluate --queries 1000
```

Retraining invalidates the previous catalog and evaluation. Rebuild both afterward.
Commands work from this checkout; optional `--root PATH` selects another data/artifact directory
for the CLI. The dashboard always reads this project's own `data/` and `artifacts/`.

## What happens step by step

1. Torchvision downloads the official Fashion-MNIST training and test partitions.
2. A fixed seed makes a stratified 54,000/6,000 training/validation split from the
   original 60,000 training images. The official 10,000 test images stay separate.
3. Convert pixels to tensors and normalize from `[0, 1]` to `[-1, 1]`.
   Training, search, and uploads use the same normalization. No augmentation is used in v1.
4. Train the CNN using categorical cross-entropy, Adam (`lr=0.001`), batch size 128,
   and dropout 0.25. Save the epoch with the lowest **validation loss**.
5. Extract 128-dimensional features from a stratified sample of the training split.
   Normalize each vector to unit length and save the catalog with its images and IDs.
6. Classify every official test image. Search with 1,000 fixed, stratified test queries
   and compare the learned embeddings with a normalized raw-pixel baseline.
7. In the dashboard, choose a test sample or upload an image. The saved model predicts
   its category and ranks catalog images by cosine similarity. The dashboard does not train.

## CNN architecture

```text
Input: 1 × 28 × 28
  → Conv2d(1, 32, 3×3, padding=1) → ReLU → MaxPool2d(2)
  → Conv2d(32, 64, 3×3, padding=1) → ReLU → MaxPool2d(2)
  → Flatten: 64 × 7 × 7 = 3136
  → Linear(3136, 128) → ReLU       ← features for search
  → Dropout(0.25)
  → Linear(128, 10)               ← category logits
```

Convolutions learn local patterns, pooling reduces spatial size, and the dense layer
combines the features. Backpropagation updates weights to reduce classification loss.
The network is trained from scratch; no pretrained model is downloaded.

For search, `embedding = features / ||features||₂`. The cosine similarity of two
normalized vectors is their dot product. NumPy ranks the scores directly; a small
catalog does not require a vector database. Classification uses the original features
and softmax is applied only for display, after training.

## Evaluation and honest limits

- Classification: accuracy, per-class precision/recall/F1, macro/weighted averages,
  and a confusion matrix on the 10,000 test images.
- Retrieval **Precision@5**: the fraction of five returned images sharing the query category.
- Retrieval **Hit rate@5**: the fraction of queries with at least one same-category result.
  This is not the fraction of all relevant catalog items retrieved.
- Compare the same queries and catalog for raw-pixel cosine search and CNN cosine search.

Category agreement is a simple proxy for relevance. It does not measure matching style,
color, brand, or exact product identity. A classifier's probability is not calibrated certainty.
The catalog uses training images only, never validation or test indices. We use the standard
dataset partitions; no near-duplicate audit has been performed. Seeds improve repeatability,
but results can differ across devices and PyTorch versions. The test set is for final reporting,
not choosing epochs or repeatedly tuning hyperparameters.

### Initial measured run

Five epochs, seed 42, Apple M5 / MPS, with epoch 5 selected by validation loss:

| Metric | Result |
|---|---:|
| Classification accuracy, 10,000 test images | 90.06% |
| Classification macro F1 | 0.9008 |
| Raw-pixel Precision@5 | 77.00% |
| CNN Precision@5 | 88.76% |
| Raw-pixel Hit rate@5 | 93.30% |
| CNN Hit rate@5 | 96.80% |

Retrieval used 1,000 test queries and the same 5,000-image training catalog for both
methods. These are measured results from one run, not promised performance.
See [docs/RESULTS.md](docs/RESULTS.md) for the training history and checkpoint identity.

Outputs are local and excluded from Git:

| Artifact | Contents |
|---|---|
| `artifacts/model.pt` | Best validation checkpoint, seed, epoch, split indices |
| `artifacts/training.json` | Per-epoch loss, accuracy, and timing |
| `artifacts/gallery.npz` | Images, labels, source IDs, embeddings, checkpoint hash |
| `artifacts/evaluation.json` | Classification and retrieval results |
| `data/FashionMNIST/` | Downloaded dataset |

The checkpoint hash prevents using a catalog with different model weights. Checkpoints
use state dictionaries and are loaded with `weights_only=True`.

## Code structure

| File | Responsibility |
|---|---|
| `app.py` | Streamlit controls, cached model loading, prediction and result display |
| `src/fashion_search/__init__.py` | Package overview and module responsibilities |
| `src/fashion_search/model.py` | CNN architecture and normalized feature extraction |
| `src/fashion_search/data.py` | Dataset loading, splits, sampling, device selection, upload preprocessing |
| `src/fashion_search/pipeline.py` | CLI, training, checkpoint loading, indexing, evaluation |
| `src/fashion_search/search.py` | Cosine ranking and retrieval metrics |
| `tests/test_core.py` | Learning, split isolation, ranking, metric and preprocessing checks |
| `pyproject.toml` / `uv.lock` | Package configuration and locked dependencies |
| `.streamlit/config.toml` | Dark dashboard theme |
| `.python-version` / `.gitignore` | Python version and generated-file exclusions |
| `docs/CODE_GUIDE.md` | File, function, and class walkthrough |
| `docs/RESULTS.md` | Initial training history and evaluation results |

Every module, function, and class has a docstring. See [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md)
for the function-by-function walkthrough.

## Development

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Tests use synthetic inputs and do not download or train on the full dataset.
Model/data artifacts are regenerated with the CLI; they are not committed.

## Common setup issues

| Symptom | Action |
|---|---|
| Missing dataset files or a failed download | Check internet access and run `uv run fashion-search download` again. |
| Dashboard asks for model artifacts | Run `uv run fashion-search all --epochs 5` first. |
| Catalog weights are stale | Run `uv run fashion-search index`, then `uv run fashion-search evaluate`. |
| GPU backend is unavailable | Add `--device cpu` to the pipeline command. |
| Streamlit's port is occupied | Start with `uv run streamlit run app.py --server.port 8502`. |
| Uploaded photo gives poor matches | Try the built-in samples; natural photos differ from the training images. |

## Dataset and references

- [Fashion-MNIST, Zalando Research](https://github.com/zalandoresearch/fashion-mnist):
  dataset description and upstream MIT license. Retain upstream notices when redistributing data.
- [Torchvision FashionMNIST API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html)
- [PyTorch saving and loading weights](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)

This is a learning project, not a production shopping recommendation system.
