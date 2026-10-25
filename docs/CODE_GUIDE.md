# Code walkthrough

Read in this order: `data.py` → `model.py` → `pipeline.py` → `search.py` → `app.py`.

Python files have module docstrings explaining their purpose. The CNN class describes
its layers and expected tensor shapes. Core processing functions document inputs,
returned values, generated files, and relevant errors alongside their implementation.

## `src/fashion_search/__init__.py`

Marks the importable package and explains how its modules fit together. Importing the
package itself does not start training or launch the dashboard.

## `src/fashion_search/data.py`

Shared dataset and preprocessing utilities. `CLASSES` follows Fashion-MNIST label order.
`TRANSFORM` converts an image to a tensor and normalizes it to `[-1, 1]`.

- `seed_everything(seed)`: seeds Python, NumPy, and PyTorch random generators.
- `choose_device(name)`: selects CUDA/MPS/CPU automatically or validates an explicit choice.
- `load_dataset(root, train, download)`: wraps Torchvision's Fashion-MNIST reader.
- `split_indices(labels, seed)`: creates stratified, disjoint training/validation IDs.
- `balanced_sample(indices, labels, limit, seed)`: selects a reproducible stratified subset.
- `prepare_image(image, invert)`: corrects orientation, converts to grayscale, optionally
  inverts colors, and resizes/pads an upload to 28×28. It does not remove photo backgrounds.

## `src/fashion_search/model.py`

- `FashionCNN`: a PyTorch `nn.Module` with two convolution blocks and a 128-unit feature layer.
- `FashionCNN.__init__()`: constructs feature layers and a dropout/classification head.
- `FashionCNN.forward(images)`: returns ten logits for each input image. Training loss
  receives these logits directly, without softmax.
- `FashionCNN.encode(images)`: returns normalized 128-dimensional feature vectors.
  Call in evaluation mode for inference.

The input is `(N, 1, 28, 28)`: batch size, grayscale channel, height, and width.
`forward` returns `(N, 10)` logits; `encode` returns `(N, 128)` embeddings.
The classifier uses dropout during training. The shared feature layers receive their
training signal through classification loss; retrieval does not have a separate loss.

## `src/fashion_search/pipeline.py`

Orchestrates training and writes artifacts. `PROJECT_ROOT` locates this editable checkout.

- `write_json(path, value)`: creates the parent directory and writes readable JSON.
- `model_digest(path)`: hashes checkpoint bytes to identify compatible artifacts.
- `read_model(root, device)`: loads tensor weights and metadata and returns an evaluation-mode CNN.
- `make_loader(dataset, indices, batch_size, shuffle)`: wraps a subset in a DataLoader.
- `run_epoch(model, loader, device, optimizer)`: runs training with gradients when an
  optimizer exists; otherwise validates without gradients. Returns mean loss and accuracy.
- `train(root, epochs, batch_size, seed, device)`: downloads training data, builds a fixed
  validation split, trains, saves the lowest-validation-loss checkpoint, and logs each epoch.
- `embed(model, dataset, indices, device, batch_size)`: encodes a subset in order without gradients.
- `build_gallery(root, size, device)`: samples only training IDs and saves vectors, images,
  labels, IDs, and model hash to a compressed NumPy archive.
- `load_gallery(root)`: loads the archive without pickle and rejects mismatched model weights.
- `evaluate(root, query_count, device)`: evaluates classification on the official test
  set, measures CNN and pixel retrieval on the same test queries, and saves the report.
- `main()`: validates command-line arguments and dispatches `download`, `train`, `index`,
  `evaluate`, or the complete `all` pipeline.

## `src/fashion_search/search.py`

- `normalize_rows(values)`: converts to float32 and safely normalizes each row, including zeros.
- `nearest(query, gallery, k)`: computes cosine scores and returns ranked positions and scores.
- `retrieval_metrics(queries, query_labels, gallery, gallery_labels, k)`: computes mean
  category precision and the proportion of queries with at least one category match.

## `app.py`

- `resources(checkpoint_hash, gallery_modified)`: caches the CPU model, catalog, and test
  dataset. Weight/catalog identity arguments invalidate Streamlit's cache when artifacts change.
- `main()`: checks artifacts, renders controls, preprocesses uploads, runs local inference,
  displays the top five matches, and shows compatible evaluation results.

## Tests and configuration

`tests/test_core.py` documents and tests five behaviors: convolution weights update under
backpropagation, split IDs are isolated and repeatable, ranking uses cosine rather than
vector magnitude, retrieval metric definitions match a hand-computed example, and upload
preprocessing handles a white background.

`__init__.py` marks the package. `pyproject.toml` defines dependencies, CLI entry point,
formatting, and tests. `uv.lock` pins the environment. `.python-version` selects Python 3.12.
`.gitignore` excludes datasets, weights, secrets, and caches. `.streamlit/config.toml`
defines the dark theme.

`Dockerfile` installs the locked runtime environment and starts Streamlit on container
port 8501 as a non-root user. `.dockerignore` excludes secrets, datasets, checkpoints,
Git history, and local caches. Mount `/app/data` and `/app/artifacts` for persistent
training/inference files; the README includes both training and serving commands.
Linux PyTorch dependencies use the explicit CPU index; native macOS builds retain MPS.
