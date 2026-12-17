import argparse
import joblib
from features import extract_features

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model_path", default="models/currency_svm.joblib")
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    model, classes = bundle["model"], bundle["classes"]
    features = extract_features(args.image).reshape(1, -1)
    prediction = int(model.predict(features)[0])
    print(f"Model output: {classes[prediction]}")
    print("This is an experimental classifier output, not currency authentication.")

if __name__ == "__main__":
    main()
