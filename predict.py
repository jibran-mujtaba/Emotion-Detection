from google.colab import files
import joblib
import librosa
import numpy as np
import os

PROJECT_PATH = "/content/drive/MyDrive/EmotionDetection"
DATA_PATH = f"{PROJECT_PATH}/ravdess"
MODEL_PATH = os.path.join(DATA_PATH, "emotion_model.pkl")
ENCODER_PATH = os.path.join(DATA_PATH, "label_encoder.pkl")

def extract_features(file_name):
    try:
        audio, sr = librosa.load(file_name, res_type='kaiser_fast')
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        return mfccs_mean
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def predict_emotion(file_path):
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    features = extract_features(file_path)
    if features is None:
        return "Could not extract features from the audio."
    prediction = model.predict([features])[0]
    predicted_emotion = encoder.inverse_transform([prediction])[0]
    return predicted_emotion

print("Upload a WAV audio file for emotion prediction:")
uploaded = files.upload()

for filename in uploaded.keys():
    print(f"File uploaded: {filename}")
    emotion = predict_emotion(filename)
    print(f"Predicted emotion: {emotion}")
