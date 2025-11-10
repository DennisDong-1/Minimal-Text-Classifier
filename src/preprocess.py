import pandas as pd
import re

def load_data(path):
    return pd.read_csv(path)

def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"http\S+", "", s)           # remove URLs
    s = re.sub(r"[^a-z0-9\s']", " ", s)     # keep letters, numbers, apostrophe
    s = re.sub(r"\s+", " ", s).strip()
    return s

def prepare_df(df, text_col='text', label_col='label'):
    df = df.dropna(subset=[text_col, label_col]).copy()
    df[text_col] = df[text_col].astype(str).map(clean_text)
    return df