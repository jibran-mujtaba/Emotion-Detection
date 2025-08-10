import os
import glob
import librosa
import numpy as np
import pandas as pd

EMOTIONS = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def extract_features(file_name):
    try:
        audio, sr = librosa.load(file_name, res_type='kaiser_fast')
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_mean = np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"Error processing {file_name}: {e}")
        return None
    return mfccs_mean

def create_feature_dataframe(data_path):
    features = []
    for file in glob.glob(os.path.join(data_path, "**", "*.wav"), recursive=True):
        basename = os.path.basename(file)
        emotion_code = basename.split("-")[2]
        emotion = EMOTIONS.get(emotion_code)
        if emotion:
            feature = extract_features(file)
            if feature is not None:
                features.append([feature, emotion])
    df = pd.DataFrame(features, columns=["feature", "emotion"])
    df.to_pickle(os.path.join(data_path, "features.pkl"))
    print(f"Saved features to {os.path.join(data_path, 'features.pkl')} with {len(df)} samples.")

if __name__ == "__main__":
    PROJECT_PATH = "/content/drive/MyDrive/EmotionDetection"
    DATA_PATH = f"{PROJECT_PATH}/ravdess"
    create_feature_dataframe(DATA_PATH)
