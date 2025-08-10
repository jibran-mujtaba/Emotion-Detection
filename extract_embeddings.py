import pandas as pd
import numpy as np
import os

def load_embeddings(data_path):
    df = pd.read_pickle(os.path.join(data_path, "features.pkl"))
    X = np.array(df["feature"].tolist())
    y = np.array(df["emotion"].tolist())
    return X, y

if __name__ == "__main__":
    PROJECT_PATH = "/content/drive/MyDrive/EmotionDetection"
    DATA_PATH = f"{PROJECT_PATH}/ravdess"
    X, y = load_embeddings(DATA_PATH)
    print(f"Loaded embeddings: X={X.shape}, y={len(y)}")
