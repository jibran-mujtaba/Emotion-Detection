import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from extract_embeddings import load_embeddings

def train_model(data_path):
    print("Starting training...")  

    X, y = load_embeddings(data_path)
    
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    
    joblib.dump(model, f"{data_path}/emotion_model.pkl")
    joblib.dump(encoder, f"{data_path}/label_encoder.pkl")
    print(f"Model and encoder saved to {data_path}")
    
    y_pred = model.predict(X_test)
    
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, xticklabels=encoder.classes_, yticklabels=encoder.classes_, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

if __name__ == "__main__":
    PROJECT_PATH = "/content/drive/MyDrive/EmotionDetection"
    DATA_PATH = f"{PROJECT_PATH}/ravdess"
    train_model(DATA_PATH)
