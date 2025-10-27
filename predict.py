# predict.py
import argparse
import joblib
import pandas as pd
import json
import ast
from utils import load_csv, find_label_column, get_env_indicators, build_env_composite

def predict_from_csv(args):
    model = joblib.load(args.model)
    meta = joblib.load(args.prep)
    df = load_csv(args.input_csv)
    # assume CSV has same features as training features (or subset)
    features = meta.get('features')
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required features: {missing}")
    X = df[features]
    preds = model.predict(X)
    df['predicted_env_score'] = preds
    df.to_csv(args.out, index=False)
    print(f"Predictions saved to {args.out}")

def predict_single(args):
    model = joblib.load(args.model)
    meta = joblib.load(args.prep)
    features = meta.get('features')
    # parse JSON-like string
    try:
        inp = json.loads(args.single)
    except json.JSONDecodeError:
        inp = ast.literal_eval(args.single)
    df = pd.DataFrame([inp])
    missing = [c for c in features if c not in df.columns]
    if missing:
        # attempt to add missing as NaN columns
        for m in missing:
            df[m] = None
    X = df[features]
    preds = model.predict(X)
    print("Predicted Environmental Score:", float(preds[0]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict ESG scores using saved model")
    parser.add_argument('--model', type=str, default='Model.pkl', help='Saved model pipeline')
    parser.add_argument('--prep', type=str, default='Preprocessor.pkl', help='Saved metadata')
    parser.add_argument('--input_csv', type=str, help='CSV file with rows to predict')
    parser.add_argument('--out', type=str, default='predictions.csv', help='Output CSV file path')
    parser.add_argument('--single', type=str, help='Single JSON-like input as string')
    args = parser.parse_args()
    if args.input_csv:
        predict_from_csv(args)
    elif args.single:
        predict_single(args)
    else:
        print("Provide --input_csv or --single")
