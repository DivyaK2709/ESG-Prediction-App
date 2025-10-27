# evaluate.py
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import load_csv, find_label_column, get_env_indicators, build_env_composite, safe_select_features

RANDOM_STATE = 42

def prepare_data(df):
    label = find_label_column(df)
    if label is None:
        env = get_env_indicators(df)
        if len(env)==0:
            raise ValueError("No env label/indicators found.")
        df = build_env_composite(df, env)
        label = 'env_composite'
    df[label] = pd.to_numeric(df[label], errors='coerce')
    return df, label

def evaluate(args):
    model = joblib.load(args.model)
    metadata = joblib.load(args.prep)
    df = load_csv(args.data)
    df, label = prepare_data(df)
    features = metadata.get('features', None)
    if features is None:
        num, cat = safe_select_features(df.drop(columns=[label]))
        features = num + cat
    data = df.dropna(subset=[label])
    X = data[features]
    y = data[label].astype(float)
    # simple holdout evaluation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=RANDOM_STATE)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print("=== Evaluation Results ===")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved ESG model")
    parser.add_argument('--data', type=str, required=True, help='Path to CSV data file')
    parser.add_argument('--model', type=str, required=True, help='Saved model pipeline (joblib)')
    parser.add_argument('--prep', type=str, required=True, help='Saved metadata (joblib)')
    parser.add_argument('--test_size', type=float, default=0.2)
    args = parser.parse_args()
    evaluate(args)
