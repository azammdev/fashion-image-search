"""Provide the Streamlit interface for local clothing classification and search.

The dashboard loads existing artifacts from this checkout, offers held-out test
samples and file uploads, and displays five nearest catalog images. It performs
CPU inference without training, downloading data, or calling external APIs.
Run with ``uv run streamlit run app.py`` after preparing the CLI pipeline.
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from fashion_search.data import CLASSES, TRANSFORM, load_dataset, prepare_image
from fashion_search.pipeline import load_gallery, model_digest, read_model
from fashion_search.search import nearest

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def resources(checkpoint_hash: str, gallery_modified: int):
    """Load and cache the CPU model, training catalog, and official test samples.

    Args:
        checkpoint_hash: Current weight digest used as a Streamlit cache key.
        gallery_modified: Catalog modification time in nanoseconds, also a cache key.

    Returns:
        Evaluation-mode CNN, catalog array dictionary, and test dataset.

    Artifacts are read from ROOT. Changing either cache key reloads resources;
    a catalog belonging to different weights raises ValueError.
    """
    torch.set_num_threads(4)
    model, _ = read_model(ROOT, torch.device('cpu'))
    return model, load_gallery(ROOT), load_dataset(ROOT / 'data', train=False)


def main() -> None:
    """Render the query controls, CNN prediction, search results, and recorded evaluation."""
    st.set_page_config(page_title='Fashion Image Search', page_icon='👕', layout='wide')
    st.title('Fashion Image Search')
    st.write('Explore a small CNN: choose a clothing image and find five similar catalog items.')
    st.info(
        'This model learns from Fashion-MNIST: 28×28 grayscale clothing silhouettes on a '
        'dark background. Start with a sample. Results on ordinary photos can be unreliable.'
    )
    required = [
        'artifacts/model.pt',
        'artifacts/gallery.npz',
        'data/FashionMNIST/raw/t10k-images-idx3-ubyte',
    ]
    if any(not (ROOT / name).exists() for name in required):
        st.warning('Prepare the model, catalog, and test samples first:')
        st.code('uv run fashion-search all --epochs 5', language='bash')
        st.stop()
    try:
        digest = model_digest(ROOT / 'artifacts/model.pt')
        model, gallery, test = resources(
            digest, (ROOT / 'artifacts/gallery.npz').stat().st_mtime_ns
        )
    except (ValueError, OSError) as error:
        st.error(str(error))
        st.stop()

    controls, result = st.columns([1, 2])
    with controls:
        source = st.radio('Query image', ['Test sample', 'Upload image'], horizontal=True)
        image = None
        if source == 'Test sample':
            category = st.selectbox('Sample category', CLASSES)
            ids = np.flatnonzero(test.targets.numpy() == CLASSES.index(category))
            sample = st.slider('Sample number', 1, min(100, len(ids)), 1)
            image = Image.fromarray(test.data[ids[sample - 1]].numpy())
            st.caption('Held-out test image. The catalog contains training images only.')
        else:
            upload = st.file_uploader('Choose a clothing image', type=['png', 'jpg', 'jpeg'])
            invert = st.checkbox('Invert colours for a white background')
            if upload is not None:
                try:
                    image = prepare_image(Image.open(upload), invert=invert)
                except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                    st.error('Please choose a valid PNG or JPEG image.')
        if image is not None:
            st.image(image, caption='Input seen by the CNN (28×28)', width=168)

    if image is not None:
        tensor = TRANSFORM(image).unsqueeze(0)
        with torch.inference_mode():
            probabilities = model(tensor).softmax(1)[0].numpy()
            vector = model.encode(tensor)[0].numpy()
        positions, scores = nearest(vector, gallery['embeddings'], k=5)
        with result:
            predicted = int(probabilities.argmax())
            st.metric('Predicted category', CLASSES[predicted])
            st.caption(
                f'Model probability: {probabilities[predicted]:.1%}. '
                'This score is not calibrated certainty.'
            )
            st.subheader('Five closest catalog images')
            for column, position, score in zip(st.columns(5), positions, scores, strict=True):
                with column:
                    st.image(gallery['images'][position], width=110)
                    st.write(CLASSES[int(gallery['labels'][position])])
                    st.caption(f'Cosine similarity: {score:.3f}')
                    st.caption(f'Catalog ID: {gallery["indices"][position]}')
            st.caption(
                'Similarity measures learned features; it does not guarantee matching style.'
            )

    with st.expander('How it works and measured results'):
        st.write(
            'Two convolution blocks learn image features. A 128-dimensional layer feeds the '
            'category classifier. For search, we normalize those features and rank catalog '
            'images by cosine similarity. Everything runs locally; no LLM API is used.'
        )
        report_path = ROOT / 'artifacts/evaluation.json'
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report['model_sha256'] == digest:
                st.metric(
                    'Test classification accuracy', f'{report["classification"]["accuracy"]:.2%}'
                )
                st.dataframe(
                    {
                        'Method': ['Raw pixels', 'CNN embeddings'],
                        'Precision@5': [
                            report['pixel_retrieval']['precision@5'],
                            report['cnn_retrieval']['precision@5'],
                        ],
                        'Hit rate@5': [
                            report['pixel_retrieval']['hit_rate@5'],
                            report['cnn_retrieval']['hit_rate@5'],
                        ],
                    },
                    hide_index=True,
                )
                st.caption(
                    f'{report["query_count"]} test queries; '
                    f'{report["gallery_size"]} catalog images. '
                    'Relevance means same category. Precision@5 is the fraction of five results '
                    'with that category; hit rate@5 counts queries with at least one match.'
                )
            else:
                st.warning('Evaluation belongs to older weights. Run fashion-search evaluate.')
        else:
            st.code('uv run fashion-search evaluate', language='bash')


if __name__ == '__main__':
    main()
