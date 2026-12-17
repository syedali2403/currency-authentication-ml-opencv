import cv2
import numpy as np

IMAGE_SIZE = (256, 128)

def extract_features(image_path: str) -> np.ndarray:
    """Extract basic colour, texture and edge descriptors from an image."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image = cv2.resize(image, IMAGE_SIZE)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []
    for channel in cv2.split(hsv):
        hist = cv2.calcHist([channel], [0], None, [32], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-8)
        features.extend(hist)

    edges = cv2.Canny(gray, 80, 160)
    features.extend([
        float(gray.mean()) / 255.0,
        float(gray.std()) / 255.0,
        float(edges.mean()) / 255.0,
    ])

    # Compact texture descriptor: normalized grayscale grid.
    small = cv2.resize(gray, (16, 8)).astype(np.float32).flatten() / 255.0
    features.extend(small)
    return np.asarray(features, dtype=np.float32)
