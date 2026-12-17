import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from features import extract_features

CLASSES = ["genuine", "suspected_counterfeit"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/train")
    parser.add_argument("--model_path", default="models/currency_svm.joblib")
    args = parser.parse_args()

    root = Path(args.data_dir)
    X, y = [], []
    for label, class_name in enumerate(CLASSES):
        folder = root / class_name
        images = [x for x in folder.rglob("*") if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        for image_path in images:
            try:
                X.append(extract_features(str(image_path)))
                y.append(label)
            except ValueError as exc:
                print(f"Skipping {image_path}: {exc}")

    if len(set(y)) != 2 or min(np.bincount(y)) < 2:
        raise SystemExit("Need at least two readable images in each class. See README dataset instructions.")

    X = np.vstack(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Held-out evaluation (your dataset):")
    print(classification_report(y_test, predictions, target_names=CLASSES, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    output = Path(args.model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": CLASSES}, output)
    print(f"Saved model to {output}")

if __name__ == "__main__":
    main()
