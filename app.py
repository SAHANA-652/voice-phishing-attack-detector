import sys
import subprocess
import os

def check_and_install_dependencies():
    required_packages = {
        'flask': 'Flask==3.0.0',
        'flask_cors': 'flask-cors==4.0.0',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'pandas': 'pandas',
        'librosa': 'librosa',
        'soundfile': 'soundfile==0.12.1',
        'joblib': 'joblib==1.3.2',
        'whisper': 'openai-whisper==20231117',
        'torch': 'torch>=2.0.0'
    }
    
    missing_packages = []
    for package_name, package_install in required_packages.items():
        try:
            if package_name == 'flask_cors':
                __import__('flask_cors')
            elif package_name == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package_name)
        except ImportError:
            missing_packages.append(package_install)
    
    if missing_packages:
        print("=" * 60)
        print("MISSING DEPENDENCIES DETECTED")
        print("=" * 60)
        print("\nThe following packages need to be installed:")
        for pkg in missing_packages:
            print(f"  - {pkg}")
        print("\n" + "=" * 60)
        print("INSTALLATION INSTRUCTIONS:")
        print("=" * 60)
        print("\nOption 1: Install from requirements.txt (Recommended)")
        print("  From project root, run:")
        print("    pip install -r requirements.txt")
        print("\nOption 2: Install missing packages individually")
        print("  Run:")
        for pkg in missing_packages:
            print(f"    pip install {pkg}")
        print("\n" + "=" * 60)
        print("After installation, restart the application.")
        print("=" * 60)
        sys.exit(1)

check_and_install_dependencies()

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import librosa
import soundfile as sf
import tempfile
import uuid
from werkzeug.utils import secure_filename
import whisper

app = Flask(__name__)
CORS(app)

MODEL_PATH = '../models/vishing_model.joblib'
TEMP_UPLOAD_DIR = './temp_uploads'
SR = 16000
N_MFCC = 13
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

MODEL_BUNDLE = None
WHISPER_MODEL = None

def load_model():
    global MODEL_BUNDLE
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        
        MODEL_BUNDLE = joblib.load(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
        print(f"Model bundle keys: {MODEL_BUNDLE.keys()}")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise

def load_whisper_model():
    global WHISPER_MODEL
    try:
        print("Loading Whisper model for transcription...")
        WHISPER_MODEL = whisper.load_model("base")
        print("Whisper model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load Whisper model: {str(e)}")
        print("Falling back to placeholder transcription")
        WHISPER_MODEL = None

def extract_features(audio_path):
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
        raise

def transcribe_audio(audio_path):
    global WHISPER_MODEL
    if WHISPER_MODEL is not None:
        try:
            print(f"Transcribing audio: {audio_path}")
            result = WHISPER_MODEL.transcribe(audio_path, language="en", fp16=False)
            transcript = result["text"].strip()
            if not transcript or len(transcript) < 3:
                transcript = "No speech detected in audio file."
                print("Warning: Empty transcript returned")
            else:
                print(f"Transcription successful: {transcript[:100]}...")
            return transcript
        except Exception as e:
            print(f"Error during Whisper transcription: {str(e)}")
    print("Warning: Using placeholder transcript (Whisper not available)")
    return "Unable to transcribe audio. Please ensure Whisper is installed and working."

def detect_phishing_keywords(transcript):
    transcript_lower = transcript.lower()
    detected_keywords = [keyword for keyword in PHISHING_KEYWORDS if keyword.lower() in transcript_lower]
    return detected_keywords

def get_classification_message(classification, probability, keyword_count):
    if classification == "Phishing":
        if keyword_count > 0:
            return f"⚠️ This audio has been classified as PHISHING based on acoustic analysis and detection of {keyword_count} phishing keyword(s). Exercise caution!"
        else:
            return f"⚠️ This audio has been classified as PHISHING based on acoustic analysis. No specific phishing keywords were detected in the transcript."
    else:
        if keyword_count > 0:
            return f"✅ This audio has been classified as GENUINE. However, {keyword_count} potential phishing keyword(s) were detected - please review carefully."
        else:
            return f"✅ This audio has been classified as GENUINE based on acoustic and text analysis. No phishing keywords detected."

@app.route('/api/analyze', methods=['POST'])
def analyze_audio():
    try:
        if 'audio_file' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        file = request.files['audio_file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        file_extension = os.path.splitext(file.filename)[1] or '.mp3'
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        temp_file_path = os.path.join(TEMP_UPLOAD_DIR, unique_filename)
        file.save(temp_file_path)
        try:
            acoustic_features = extract_features(temp_file_path)
            acoustic_features = acoustic_features.reshape(1, -1)
            scaled_acoustic = MODEL_BUNDLE['scaler'].transform(acoustic_features)
            transcript = transcribe_audio(temp_file_path)
            text_features = MODEL_BUNDLE['vectorizer'].transform([transcript]).toarray()
            X_combined = np.hstack([scaled_acoustic, text_features])
            phishing_probability = MODEL_BUNDLE['classifier'].predict_proba(X_combined)[0, 1]
            detected_keywords = detect_phishing_keywords(transcript)
            keyword_count = len(detected_keywords)
            adjusted_probability = phishing_probability
            if keyword_count > 0:
                keyword_boost = min(0.15, keyword_count * 0.03)
                adjusted_probability = min(1.0, phishing_probability + keyword_boost)
                threshold = 0.4
            else:
                threshold = 0.5
            classification = "Phishing" if adjusted_probability >= threshold else "Genuine"
            if classification == "Phishing":
                classification_score = adjusted_probability
            else:
                classification_score = 1.0 - adjusted_probability
            response = {
                'classification': classification,
                'score': float(adjusted_probability),
                'classification_score': float(max(0.0, min(1.0, classification_score))),
                'transcript': transcript,
                'detected_keywords': detected_keywords,
                'keyword_count': keyword_count,
                'classification_message': get_classification_message(classification, adjusted_probability, keyword_count)
            }
            
            return jsonify(response)
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
    
    except Exception as e:
        print(f"Error in analyze_audio: {str(e)}")
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': MODEL_BUNDLE is not None
    })

if __name__ == '__main__':
    os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
    print("Loading model...")
    load_model()
    load_whisper_model()
    print("Starting Flask server on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)


