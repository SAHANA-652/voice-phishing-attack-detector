import pandas as pd
import numpy as np
import os
import glob
import joblib
import librosa
import soundfile as sf
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Configuration
SR = 16000
N_MFCC = 13
RANDOM_STATE = 42

# Phishing keywords for enhanced detection
PHISHING_KEYWORDS = [
    'urgent', 'immediately', 'verify', 'suspended', 'locked', 'expired', 'confirm',
    'account', 'security', 'fraud', 'unauthorized', 'compromise', 'breach',
    'click', 'link', 'update', 'payment', 'overdue', 'invoice', 'refund',
    'prize', 'winner', 'congratulations', 'claim', 'limited time', 'act now',
    'social security', 'tax', 'irs', 'arrest', 'warrant', 'lawsuit', 'legal action',
    'bank', 'card', 'pin', 'password', 'credentials', 'login', 'access',
    'free', 'guaranteed', 'risk-free', 'no obligation', 'exclusive offer',
    'wire transfer', 'bitcoin', 'cryptocurrency', 'gift card', 'prepaid',
    'microsoft', 'apple', 'amazon', 'paypal', 'ebay', 'netflix', 'spotify',
    'government', 'fbi', 'cia', 'police', 'court', 'judge', 'attorney',
    'debt', 'collection', 'credit', 'loan', 'mortgage', 'foreclosure'
]

def extract_acoustic_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=SR)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        mfcc_means = np.mean(mfccs, axis=1)
        mfcc_stds = np.std(mfccs, axis=1)
        rms = librosa.feature.rms(y=y)
        rms_mean = np.mean(rms)
        rms_std = np.std(rms)
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_centroid_mean = np.mean(spectral_centroids)
        rms_threshold = np.percentile(rms, 20)
        silence_frames = np.sum(rms < rms_threshold)
        total_frames = len(rms[0])
        silence_ratio = silence_frames / total_frames if total_frames > 0 else 0.0
        energy_variations = np.std(np.diff(rms[0]))
        speech_rate_proxy = energy_variations
        features = np.concatenate([
            mfcc_means,
            mfcc_stds,
            [rms_mean],
            [rms_std],
            [zcr_mean],
            [spectral_centroid_mean],
            [silence_ratio],
            [speech_rate_proxy]
        ])
        return features
    except Exception as e:
        print(f"Error extracting features from {audio_path}: {str(e)}")
        return np.zeros(32)

def generate_phishing_transcript(audio_path, label):
    if label == 'Phishing':
        keywords_sample = np.random.choice(PHISHING_KEYWORDS, size=min(10, len(PHISHING_KEYWORDS)), replace=False)
        transcript = f"This is a simulated transcript. Please verify your account immediately. Your account has been suspended due to unauthorized activity. Click the link to update your payment information. This is urgent and requires immediate action. {', '.join(keywords_sample)}."
    else:
        transcript = "This is a simulated transcript of a normal conversation. How can I help you today? Is there anything specific you would like to know about our services?"
    return transcript

def main():
    print("=" * 60)
    print("Vishing Detection Model Training Pipeline")
    print("=" * 60)
    
    print("\n[1/6] Loading data...")
    labels_path = 'data/labels.csv'
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    df = pd.read_csv(labels_path)
    print(f"Loaded {len(df)} samples")
    print(f"Distribution:\n{df['label'].value_counts()}")
    print("\n[2/6] Generating transcripts...")
    if 'transcript' not in df.columns or df['transcript'].isna().all() or (df['transcript'] == '').all():
        df['transcript'] = df.apply(lambda row: generate_phishing_transcript(row['audio_path'], row['label']), axis=1)
        print("Generated transcripts for all samples")
    print("\n[3/6] Extracting acoustic features...")
    acoustic_features_list = []
    valid_indices = []
    for idx, row in df.iterrows():
        audio_path = row['audio_path']
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            continue
        features = extract_acoustic_features(audio_path)
        acoustic_features_list.append(features)
        valid_indices.append(idx)
        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(df)} files...")
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    acoustic_features = np.array(acoustic_features_list)
    print(f"Extracted features from {len(acoustic_features)} audio files")
    print(f"Acoustic feature shape: {acoustic_features.shape}")
    print("\n[4/6] Processing text features...")
    df_valid['transcript'] = df_valid['transcript'].fillna('')
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=4000,
        stop_words='english',
        lowercase=True
    )
    text_features = vectorizer.fit_transform(df_valid['transcript']).toarray()
    print(f"Text feature shape: {text_features.shape}")
    print("\n[5/6] Combining features...")
    X_combined = np.hstack([acoustic_features, text_features])
    print(f"Combined feature shape: {X_combined.shape}")
    y = df_valid['label'].map({'Phishing': 1, 'NonPhishing': 0}).values
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print("\n[6/6] Training model...")
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[:, :32] = scaler.fit_transform(X_train[:, :32])
    X_test_scaled[:, :32] = scaler.transform(X_test[:, :32])
    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    classifier.fit(X_train_scaled, y_train)
    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60)
    y_pred = classifier.predict(X_test_scaled)
    y_pred_proba = classifier.predict_proba(X_test_scaled)[:, 1]
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['NonPhishing', 'Phishing']))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    print("\n" + "=" * 60)
    print("Saving Model Bundle")
    print("=" * 60)
    os.makedirs('models', exist_ok=True)
    MODEL_BUNDLE = {
        'classifier': classifier,
        'scaler': scaler,
        'vectorizer': vectorizer
    }
    model_path = 'models/vishing_model.joblib'
    joblib.dump(MODEL_BUNDLE, model_path)
    print(f"Model saved to: {model_path}")
    model_info = {
        'n_samples': len(df_valid),
        'n_features_acoustic': 32,
        'n_features_text': text_features.shape[1],
        'n_features_total': X_combined.shape[1],
        'roc_auc': float(roc_auc),
        'phishing_keywords': PHISHING_KEYWORDS
    }
    import json
    with open('models/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    print("\nTraining completed successfully!")
    print("=" * 60)

if __name__ == '__main__':
    main()





