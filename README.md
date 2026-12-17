# Currency Authentication with Machine Learning and OpenCV

An educational computer-vision project that extracts visual features from banknote images and trains an SVM classifier.

> **Important:** This is a portfolio prototype, not a reliable counterfeit-detection system. It must not be used to authenticate currency or make financial decisions. Performance depends on a representative, legally obtained, correctly labelled dataset.

## Features
- Reads labelled images from `data/train/genuine/` and `data/train/suspected_counterfeit/`.
- Resizes and normalizes images with OpenCV.
- Extracts simple colour, texture, and edge features.
- Trains an SVM classifier and saves the pipeline.
- Evaluates on a held-out split and reports precision, recall, F1 and confusion matrix.
- Includes a command-line prediction interface.

## Dataset setup
Place images in the folders below. Do not upload copyrighted, confidential, or restricted material.

```text
data/
└── train/
    ├── genuine/
    └── suspected_counterfeit/
```

The code needs examples from **both classes**. Use a balanced, diverse dataset captured under different lighting, angles and backgrounds. Avoid mixing near-duplicate images across train/test splits.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data_dir data/train
python src/predict.py --image path/to/note.jpg
```

The model is saved to `models/currency_svm.joblib`. Metrics are generated from your own dataset; no performance score is claimed in advance.

## Limitations
A simple image classifier can learn backgrounds, lighting, camera and image-source artefacts instead of security features. Real-world validation requires domain expertise, carefully controlled data collection, independent testing, and official verification methods.
