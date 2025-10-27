import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

st.set_page_config(page_title="ESG Prediction App", page_icon="🌿", layout="wide")

st.title("🌍 AI-Based ESG Environmental Performance Prediction")
st.markdown("""
Upload your **company ESG dataset (CSV)**, train a model, and predict environmental sustainability scores.
---
""")

# ==== FUNCTIONS ====
def detect_target(df):
    for c in df.columns:
        if 'env' in c.lower():
            return c
    return None

def preprocess_data(df, label_col):
    num_features = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != label_col]
    cat_features = [c for c in df.columns if c not in num_features + [label_col]]

    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, num_features),
        ('cat', categorical_transformer, cat_features)
    ])

    return preprocessor, num_features, cat_features

def train_model(df):
    label_col = detect_target(df)
    if label_col is None:
        st.error("❌ No target column found. Please include a column like 'env_score' or 'environmental_score'.")
        return None

    X = df.drop(columns=[label_col])
    y = df[label_col]

    preprocessor, num, cat = preprocess_data(df, label_col)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    st.success(f"✅ Model Trained Successfully!")
    st.write(f"**MAE:** {mae:.4f}")
    st.write(f"**RMSE:** {rmse:.4f}")
    st.write(f"**R² Score:** {r2:.4f}")

    joblib.dump(pipeline, "Model.pkl")
    st.download_button("⬇️ Download Trained Model", data=open("Model.pkl", "rb"), file_name="Model.pkl")

    return pipeline, label_col

def predict_model(model, df):
    try:
        preds = model.predict(df)
        df['Predicted_Env_Score'] = preds
        st.success("✅ Predictions generated successfully!")
        st.dataframe(df.head())
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ==== MAIN APP ====
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to:", ["Train Model", "Predict ESG Score", "About"])

if page == "Train Model":
    st.subheader("🧠 Train ESG Prediction Model")
    uploaded_file = st.file_uploader("Upload your company ESG dataset (CSV)", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("### Preview of uploaded dataset:")
        st.dataframe(df.head())
        if st.button("🚀 Train Model"):
            train_model(df)

elif page == "Predict ESG Score":
    st.subheader("📊 Predict Environmental Score")
    uploaded_model = st.file_uploader("Upload your trained Model.pkl", type=["pkl"])
    uploaded_data = st.file_uploader("Upload CSV file for prediction", type=["csv"])
    if uploaded_model and uploaded_data:
        model = joblib.load(uploaded_model)
        df = pd.read_csv(uploaded_data)
        st.write("### Preview of data for prediction:")
        st.dataframe(df.head())
        if st.button("🔮 Predict ESG Score"):
            predict_model(model, df)

else:
    st.subheader("ℹ️ About")
    st.markdown("""
    **ESG Prediction App**
    - Predicts corporate environmental sustainability scores using AI.
    - Uses RandomForest Regression trained on financial + environmental indicators.
    - Built with Python, Streamlit, and Scikit-learn.
    
    **Steps to Use:**
    1. Go to **Train Model** tab and upload your training dataset (CSV).  
    2. Train and download the `Model.pkl`.  
    3. Go to **Predict ESG Score** tab, upload the model + new company CSV, and download results.
    
    **Developer:** Divya 🌿  
    """)
