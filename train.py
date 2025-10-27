# train.py
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import load_csv, find_label_column, get_env_indicators, build_env_composite, safe_select_features

RANDOM_STATE = 42

def prepare_data(df, label_col=None):
    if label_col is None:
        label_col = find_label_column(df)
    if label_col is None:
        env_cols = get_env_indicators(df)
        if len(env_cols) == 0:
            raise ValueError("No environmental label or indicators found in dataset. Provide a dataset with env indicators.")
        df = build_env_composite(df, env_cols)
        label_col = 'env_composite'
    # ensure numeric target
    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    return df, label_col

def build_preprocessor(X):
    num_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_features = [c for c in X.columns if c not in num_features]
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, num_features),
        ('cat', categorical_transformer, cat_features)
    ], remainder='drop')
    return preprocessor, num_features, cat_features

def train(args):
    df = load_csv(args.data)
    df, label_col = prepare_data(df, None)
    
    # select features heuristically
    num, cat = safe_select_features(df.drop(columns=[label_col]))
    features = num + cat
    features = [f for f in features if f in df.columns and f != label_col]
    data = df.dropna(subset=[label_col])
    X = data[features]
    y = data[label_col].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=RANDOM_STATE)
    preprocessor, num_f, cat_f = build_preprocessor(X_train)
    model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    print("Training model...")
    pipeline.fit(X_train, y_train)
    print("Training complete.")
    # Evaluate on test
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"Test MAE: {mae:.4f}  RMSE: {rmse:.4f}  R2: {r2:.4f}")
    # Save pipeline and also save the feature lists for later reconstruction
    joblib.dump(pipeline, args.model_out)
    metadata = {'label_col': label_col, 'features': features, 'num_features': num_f, 'cat_features': cat_f}
    joblib.dump(metadata, args.meta_out)
    print(f"Saved model to {args.model_out} and metadata to {args.meta_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ESG prediction model")
    parser.add_argument('--data', type=str, required=True, help='Path to CSV data file')
    parser.add_argument('--model_out', type=str, default='Model.pkl', help='Path to save model pipeline')
    parser.add_argument('--meta_out', type=str, default='Preprocessor.pkl', help='Path to save metadata (feature lists)')
    parser.add_argument('--test_size', type=float, default=0.2, help='Test split fraction')
    args = parser.parse_args()
    train(args)
