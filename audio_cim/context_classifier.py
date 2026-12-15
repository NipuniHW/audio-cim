# MIT License
# Copyright (c) 2024 Modulate Presence
#
# Context classification logic ported from Final/pepper_presence_modulation.py.
# The pipeline is identical to the Pepper version:
#   1. Record 3 s of audio and classify the ambient sound with the CNN (model.h5)
#   2. Transcribe the same audio with Whisper and run sentiment + keyword rules
#   3. Fuse [p_alarmed, p_social, keyword, sentiment] with the Naive Bayes model (v2)
#   4. Map the NB class + probability onto the 5 presence states
# The Pepper-specific parts (qi connection, ALBehaviorManager animations, TTS
# and the GPT reply that Pepper spoke) are removed.

import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import re
import signal
import time
import warnings
import wave
from pathlib import Path

import joblib
import librosa
import numpy as np
import pyaudio

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="Trying to unpickle estimator.*")

BASE_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = BASE_DIR.parent
MODEL_PATH = Path(os.getenv("AUDIO_CIM_MODEL_PATH", str(PACKAGE_DIR / "models" / "model.h5")))
NB_MODEL_PATH = Path(os.getenv("AUDIO_CIM_NB_MODEL_PATH", str(PACKAGE_DIR / "models" / "NB_model.joblib")))

SAMPLE_RATE = 16000
CHUNK_SIZE = 1024
RECORD_SECONDS = 3

CLASS_LABELS = ["Alarmed", "Social", "Disengaged"]
FINAL_LABELS = ["Alarmed", "Alert", "Social", "Passive", "Disengaged"]

# Load environment variables from .env file (OPENAI_API_KEY)
try:
    from dotenv import load_dotenv

    for env_path in (BASE_DIR / ".env", PACKAGE_DIR / ".env", PACKAGE_DIR.parent / ".env"):
        if env_path.is_file():
            load_dotenv(env_path)
            break
except Exception:
    pass

_cloud_setting = os.getenv("ENABLE_CLOUD_TRANSCRIPTION", "true")
CLOUD_TRANSCRIPTION_ENABLED = _cloud_setting.lower() in ("true", "1", "yes")

model = None
input_shape = None
nb_model = None
nlp = None
_openai_client = None


def load_models():
    """Load the CNN, Naive Bayes and sentiment models once (as Final does at start-up)."""
    global model, input_shape, nb_model, nlp
    if model is None:
        from tensorflow.keras.models import load_model

        # Load the CNN model for ambient sound detection
        model = load_model(str(MODEL_PATH), compile=False)
        input_shape = model.input_shape[1:]  # Exclude the batch dimension
    if nb_model is None:
        # Load the Naive Bayes model for final emergency classification
        nb_model = joblib.load(str(NB_MODEL_PATH))
    if nlp is None:
        from transformers import pipeline

        # Load a pre-trained model for sentiment analysis
        nlp = pipeline("sentiment-analysis")


# Function to extract MFCCs from real-time audio for ambient sound classification
def preprocess_audio(audio, sr, n_mfcc=40, n_fft=2048, hop_length=512, fixed_length=200):
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)

    # Pad or truncate the MFCC features to fixed_length
    if mfccs.shape[1] < fixed_length:
        pad_width = fixed_length - mfccs.shape[1]
        mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :fixed_length]

    return mfccs


def record_audio(pa, sr=SAMPLE_RATE):
    """Record 3 seconds of float32 mono audio (same settings as Final)."""
    stream = pa.open(format=pyaudio.paFloat32,
                     channels=1,
                     rate=sr,
                     input=True,
                     frames_per_buffer=CHUNK_SIZE)
    try:
        frames = []
        for _ in range(0, int(sr / CHUNK_SIZE * RECORD_SECONDS)):  # 3 seconds
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            frames.append(np.frombuffer(data, dtype=np.float32))
    finally:
        stream.stop_stream()
        stream.close()
    return np.concatenate(frames, axis=0)


# Function to classify audio (ambient sound)
def classify_real_time_audio(audio, sr=SAMPLE_RATE):
    mfccs = preprocess_audio(audio, sr=sr, fixed_length=input_shape[1])
    mfccs = mfccs.reshape(1, *input_shape)

    prediction = model.predict(mfccs, verbose=0)[0]
    predicted_class = int(np.argmax(prediction))
    confidence = float(prediction[predicted_class])

    # NB v2 takes the CNN's class probabilities directly (no 0.3/0.7/0.2 weighting).
    # p_disengaged = 1 - p_alarmed - p_social, so it is not passed to the NB.
    p_alarmed = float(prediction[0])
    p_social = float(prediction[1])

    return predicted_class, confidence, CLASS_LABELS[predicted_class], p_alarmed, p_social


def audio_to_wav_buffer(audio, sr=SAMPLE_RATE):
    """Encode the recording as an in-memory 16-bit PCM 'mic.wav' for Whisper."""
    pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    buf.seek(0)
    buf.name = "mic.wav"
    return buf


def whisper_transcribe(audio):
    """Speech-to-text with OpenAI Whisper (works with openai>=1.0 and openai==0.28)."""
    global _openai_client
    if not CLOUD_TRANSCRIPTION_ENABLED:
        return ""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("OPENAI_API_KEY is missing; transcription skipped.")
        return ""

    audio_file = audio_to_wav_buffer(audio)
    try:
        try:
            from openai import OpenAI  # openai >= 1.0 (as used in Final)
        except ImportError:
            OpenAI = None

        if OpenAI is not None:
            if _openai_client is None:
                _openai_client = OpenAI(api_key=api_key)
            transcription = _openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
            )
            return transcription.text
        else:
            import openai  # openai == 0.28

            openai.api_key = api_key
            transcription = openai.Audio.transcribe("whisper-1", audio_file)
            return transcription["text"]
    except Exception as exc:
        print(f"Whisper transcription failed: {exc}")
        return ""


# Function to process speech-to-text transcription and analyze sentiment
def process_speech_to_text_and_sentiment(audio):
    transcription_text = whisper_transcribe(audio)
    print(f"Transcription: {transcription_text}")

    # Filter transcription to only allow English text (removes non-ASCII characters, emojis, etc.)
    transcription_text = re.sub(r'[^a-zA-Z\s]', '', transcription_text).strip()

    if len(transcription_text) == 0:
        return 2, 0, 0, "Disengaged", transcription_text

    # Sentiment analysis on the transcribed text
    sentiment_result = nlp(transcription_text)[0]
    sentiment_label = sentiment_result['label']
    sentiment_score = sentiment_result['score']

    alarmed_keywords = ['emergency', 'help', 'accident', 'fire', 'danger']
    found_keywords = any(word in transcription_text.lower() for word in alarmed_keywords)

    if (sentiment_label == 'NEGATIVE' and sentiment_score > 0.7) and found_keywords:
        return 0, max(sentiment_score, 0.7), 1, "Alarmed", transcription_text

    social_keywords = ['hi', 'hello', 'hey', 'how are you']
    identified = any(word in transcription_text.lower() for word in social_keywords)

    if identified and (sentiment_label == 'NEGATIVE'):
        return 1, sentiment_score, 0.4, "Social", transcription_text
    if not identified and (sentiment_label == 'NEGATIVE'):
        return 1, sentiment_score, 0.35, "Social", transcription_text
    if identified and (sentiment_label == 'POSITIVE'):
        return 1, 1 - sentiment_score, 0.4, "Social", transcription_text
    # not identified and POSITIVE
    return 1, 1 - sentiment_score, 0.35, "Social", transcription_text


# Function to combine the two models using Naive Bayes for context classification
def classify_context(p_alarmed, p_social, keyword_confidence, sentiment_confidence):
    # NB v2 input order: [p_alarmed, p_social, keyword_confidence, sentiment_confidence]
    X = np.array([[p_alarmed, p_social, keyword_confidence, sentiment_confidence]])

    # Get the predicted class and the corresponding probability for each class
    combined_class = int(nb_model.predict(X)[0])
    class_probs = nb_model.predict_proba(X)[0]

    context_label = CLASS_LABELS[combined_class]

    # Print the probabilities for each class
    print(f"Naive Bayes Confidence: {dict(zip(CLASS_LABELS, class_probs))}")

    # Final: > 0.8 -> high-confidence state, otherwise the softer state.
    # (Final used 0.8 < p < 1.1 and 0 < p < 0.79, which left 0.79-0.8 unmapped.)
    prob = class_probs[combined_class]
    high = prob > 0.8
    if context_label == 'Disengaged':
        final_label = 'Disengaged' if high else 'Passive'
    elif context_label == 'Social':
        final_label = 'Social' if high else 'Passive'
    else:  # Alarmed
        final_label = 'Alarmed' if high else 'Alert'

    return combined_class, final_label, class_probs


def process_once(pa, sr=SAMPLE_RATE):
    """One full cycle of the Final pipeline. Returns a dict with all results."""
    # Step 1: Record and classify ambient sound
    audio = record_audio(pa, sr=sr)
    ambient_class, ambient_conf, ambient_label, p_alarmed, p_social = classify_real_time_audio(audio, sr=sr)

    # Step 2: Process speech-to-text and sentiment analysis
    speech_class, sentiment_conf, keyword_conf, speech_label, transcription_text = \
        process_speech_to_text_and_sentiment(audio)

    # Step 3: Combine results using Naive Bayes
    context_class, final_label, class_probs = classify_context(p_alarmed, p_social, keyword_conf, sentiment_conf)

    # Display the results
    print(f"Ambient: {ambient_label} (Conf: {ambient_conf:.2f}, "
          f"p_alarmed {p_alarmed:.2f}, p_social {p_social:.2f}), Speech: {speech_label} "
          f"(Keyword Conf: {keyword_conf:.2f}) (Sentiment Conf: {sentiment_conf: .2f})")
    print(f"Final Context: {final_label}\n")

    return {
        "ambient_label": ambient_label,
        "ambient_confidence": float(ambient_conf),
        "p_alarmed": float(p_alarmed),
        "p_social": float(p_social),
        "speech_label": speech_label,
        "keyword_confidence": float(keyword_conf),
        "sentiment_confidence": float(sentiment_conf),
        "context_label": CLASS_LABELS[context_class],
        "final_label": final_label,
        "probabilities": [float(p) for p in class_probs],
        "transcription": transcription_text,
    }


# Real-time listener and processor (standalone, without ROS / Pepper)
def listen_and_process():
    running = True

    def stop(_sig, _frame):
        nonlocal running
        print("Shutting down script.")
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    load_models()
    pa = pyaudio.PyAudio()
    try:
        while running:
            process_once(pa)
            time.sleep(0.1)
    finally:
        pa.terminate()


if __name__ == "__main__":
    listen_and_process()
