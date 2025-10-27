# utils.py
import pandas as pd
import numpy as np

ENV_KEYWORDS = ['env', 'environment', 'environmental', 'env_score', 'environment_score', 'environmental_score']
ENV_INDICATORS_KEYWORDS = ['co2','emission','emissions','energy','water','waste','ghg','carbon']

def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    return df

def find_label_column(df):
    # try explicit env-like columns
    for c in df.columns:
        low = c.lower()
        for k in ENV_KEYWORDS:
            if k in low:
                return c
    # try esg or e pillar:
    for c in df.columns:
        if c.lower().strip() in ['esg_score', 'esg', 'e_score', 'e']:
            return c
    return None

def get_env_indicators(df):
    cols = [c for c in df.columns if any(k in c.lower() for k in ENV_INDICATORS_KEYWORDS)]
    return cols

def build_env_composite(df, env_cols):
    """Create env_composite: normalize each indicator (min-max) then invert (lower indicator -> higher score)."""
    comp = df[env_cols].apply(pd.to_numeric, errors='coerce')
    comp_norm = comp.copy()
    for c in comp.columns:
        vals = comp[c]
        if vals.dropna().shape[0] == 0:
            comp_norm[c] = np.nan
            continue
        mn = vals.min()
        mx = vals.max()
        if np.isclose(mn, mx):
            comp_norm[c] = 0.5
        else:
            comp_norm[c] = 1.0 - ((vals - mn) / (mx - mn))
    df['env_composite'] = comp_norm.mean(axis=1, skipna=True)
    return df

def safe_select_features(df):
    """Heuristic: numeric features + low-cardinality categoricals"""
    num = [c for c in df.select_dtypes(include='number').columns]
    cat = [c for c in df.columns if (not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() < 100)]
    return num, cat
