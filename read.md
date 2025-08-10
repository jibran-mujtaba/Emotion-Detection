# Speech Emotion Detection

This project detects emotions from speech audio files using the [RAVDESS dataset](https://zenodo.org/record/1188976).  
It classifies emotions such as **angry, calm, disgust, fearful, happy, neutral, sad,** and **surprised** using **Librosa** for feature extraction and a **Random Forest Classifier** for classification.

---

## 📂 Project Structure

EmotionDetection/
│
├── ravdess/ # Dataset (downloaded manually into this folder)
│ ├── audio_speech_actors_01-24/
│
├── preprocess.py # Extracts features from audio files
├── extract_embeddings.py # Saves features & labels as embeddings
├── train.py # Trains model and saves it
├── predict.py # Loads model and predicts emotion for uploaded audio
├── requirements.txt # Required Python packages
└── README.md # This file

---

##  Installation

1. Clone this repository or copy files into your working directory.
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt

## Dataset
We use the RAVDESS dataset:

🎯 RAVDESS: Ryerson Audio-Visual Database of Emotional Speech and Song
📌 Link: https://zenodo.org/record/1188976
📄 Citation:

Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English. PLoS ONE, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391

## License
This project is for educational and research purposes only.
RAVDESS dataset is licensed under Creative Commons Attribution 4.0 International License.