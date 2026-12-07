# MIT License
# Copyright (c) 2024 Modulate Presence

import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import re
import signal
import sys
import time
import warnings
import wave
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import openai
import pyaudio

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("AUDIO_CIM_MODEL_PATH", str(BASE_DIR / "models" / "model.h5")))
NB_MODEL_PATH = Path(os.getenv("AUDIO_CIM_NB_MODEL_PATH", str(BASE_DIR / "models" / "NB_model.joblib")))
SAMPLE_RATE = 16000
CHUNK_SIZE = 1024

try:
    from dotenv import load_dotenv
    candidates = (
        BASE_DIR / ".env",
        BASE_DIR.parent / ".env",
        BASE_DIR.parent.parent / ".env",
    )
    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(env_path)
            break
except Exception:
    pass

openai.api_key = os.getenv("OPENAI_API_KEY", "")
_cloud_setting = os.getenv("ENABLE_CLOUD_TRANSCRIPTION")
CLOUD_TRANSCRIPTION_ENABLED = (
    _cloud_setting.lower() == "true"
    if _cloud_setting is not None
    else False
)

ambient_model = None
ambient_input_shape = None
nb_model = None
running = True

SPEECH_STATES = ("Disengaged", "Passive", "Social", "Alert", "Alarmed")

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="Trying to unpickle estimator.*")


def load_context_model():
    global nb_model
    if nb_model is None:
        try:
            nb_model = joblib.load(NB_MODEL_PATH)
        except Exception as exc:
            print(f"Context fusion model unavailable: {exc}")
            nb_model = False
    return nb_model if nb_model is not False else None


def load_ambient_model_lazy():
    global ambient_model, ambient_input_shape
    if ambient_model is None:
        try:
            from tensorflow.keras.models import load_model

            ambient_model = load_model(str(MODEL_PATH), compile=False)
            ambient_input_shape = ambient_model.input_shape[1:]
        except Exception as exc:
            print(f"Ambient model unavailable: {exc}; using speech evidence only.")
            ambient_model = False
    return ambient_model if ambient_model is not False else None


def preprocess_audio(audio, sr=SAMPLE_RATE, n_mfcc=40, n_fft=2048, hop_length=512, fixed_length=200):
    import librosa

    mfccs = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    if mfccs.shape[1] < fixed_length:
        mfccs = np.pad(mfccs, ((0, 0), (0, fixed_length - mfccs.shape[1])), mode="constant")
    else:
        mfccs = mfccs[:, :fixed_length]
    return mfccs


def rms(audio):
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))


def capture_speech_segment(pa, timeout_seconds=3.0, max_seconds=8.0):
    """Return one adaptive-VAD speech segment or None; audio stays in memory."""
    stream = None
    try:
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
        )
        calibration_chunks = max(10, int(SAMPLE_RATE / CHUNK_SIZE * 0.5))
        noise_samples = []
        preroll = deque(maxlen=12)
        segment = []
        active = False
        silent_chunks = 0
        silence_chunks_required = max(12, int(SAMPLE_RATE / CHUNK_SIZE * 0.40))
        start = time.monotonic()

        while time.monotonic() - start < timeout_seconds + max_seconds:
            raw = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            energy = rms(audio)

            if len(noise_samples) < calibration_chunks:
                noise_samples.append(energy)
                preroll.append(audio)
                continue

            noise_floor = float(np.median(noise_samples[-30:]))
            threshold = max(0.008, noise_floor * 2.5)

            if not active:
                preroll.append(audio)
                if energy > threshold:
                    active = True
                    segment.extend(preroll)
                    silent_chunks = 0
                elif time.monotonic() - start >= timeout_seconds:
                    return None
                continue

            segment.append(audio)
            if energy > threshold:
                silent_chunks = 0
            else:
                silent_chunks += 1

            duration = len(segment) * CHUNK_SIZE / SAMPLE_RATE
            if silent_chunks >= silence_chunks_required or duration >= max_seconds:
                break

        if not segment:
            return None
        result = np.concatenate(segment)
        if rms(result) < 0.006:
            return None
        return result
    except Exception as exc:
        print(f"Microphone unavailable: {exc}")
        return None
    finally:
        if stream is not None:
            stream.stop_stream()
            stream.close()


def classify_ambient(audio):
    model = load_ambient_model_lazy()
    if model is None:
        return 0.0, "Unavailable"

    shape = ambient_input_shape
    target_samples = 3 * SAMPLE_RATE
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode="constant")
    else:
        audio = audio[:target_samples]
    mfccs = preprocess_audio(audio, fixed_length=shape[1])
    mfccs = mfccs.reshape(1, *shape)
    probabilities = model.predict(mfccs, verbose=0)[0]
    predicted = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted])
    labels = ["Alarmed", "Social", "Disengaged"]
    label = labels[predicted]

    multiplier = {"Alarmed": 0.3, "Social": 0.7, "Disengaged": 0.2}[label]
    return confidence * multiplier, label


def transcribe_in_memory(audio):
    """Never write audio to disk. Cloud transcription is explicitly opt-in."""
    if not CLOUD_TRANSCRIPTION_ENABLED:
        return ""
    if not openai.api_key:
        print("Cloud transcription is enabled but OPENAI_API_KEY is missing.")
        return ""

    try:
        wav_buffer = io.BytesIO()
        pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        with wave.open(wav_buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm)
        wav_buffer.seek(0)
        wav_buffer.name = "speech.wav"
        transcription = openai.Audio.transcribe("whisper-1", wav_buffer)
        return transcription.get("text", "")
    except Exception as exc:
        print(f"Speech transcription unavailable: {exc}")
        return ""


def process_speech(audio):
    if rms(audio) < 0.006:
        return 2, 0.0, 0.0, "Disengaged", ""

    raw_transcription = transcribe_in_memory(audio)
    transcription = re.sub(r"[^a-zA-Z\s]", " ", raw_transcription).strip()

    if transcription:
        print(f"Transcription: {transcription}")
        emergency_score = emergency_intent_score(transcription)
        if emergency_score > 0:
            return 0, emergency_score, emergency_score, "Alarmed", transcription

    if not transcription:
        if not CLOUD_TRANSCRIPTION_ENABLED:
            print("Transcription: unavailable (cloud transcription disabled)")
        elif not openai.api_key:
            print("Transcription: unavailable (OPENAI_API_KEY is missing)")
        else:
            print("Transcription: unavailable")

        # No speech evidence is available; let the ambient model and NB fusion decide.
        return 2, 0.0, 0.0, "Disengaged", ""

    semantic = classify_speech_semantics(transcription)
    acoustic = classify_speech_acoustics(audio)

    speech_probabilities = {
        state: 0.70 * semantic[state] + 0.30 * acoustic[state]
        for state in SPEECH_STATES
    }

    emergency_score = emergency_intent_score(transcription)
    if emergency_score > 0:
        speech_probabilities["Alarmed"] = max(
            speech_probabilities["Alarmed"], emergency_score
        )

    state = max(speech_probabilities, key=speech_probabilities.get)
    confidence = float(speech_probabilities[state])

    if state in ("Alarmed", "Alert"):
        context_class = 0
        context_label = "Alarmed" if state == "Alarmed" else "Alert"
    elif state in ("Social", "Passive"):
        context_class = 1
        context_label = state
    else:
        context_class = 2
        context_label = "Disengaged"

    return context_class, confidence, confidence, context_label, transcription


def classify_context(ambient_confidence, keyword_confidence, sentiment_confidence,
                    return_probabilities=False):
    context_labels = ["Alarmed", "Social", "Disengaged"]

    if max(ambient_confidence, keyword_confidence, sentiment_confidence) <= 0:
        probabilities = np.array([0.0, 0.0, 1.0])
        final_label = "Disengaged"
        if return_probabilities:
            return "Disengaged", final_label, probabilities
        return "Disengaged", final_label

    fusion_model = load_context_model()
    if fusion_model is not None:
        X = np.array([[ambient_confidence, keyword_confidence, sentiment_confidence]])
        try:
            combined_class = int(fusion_model.predict(X)[0])
            probabilities = fusion_model.predict_proba(X)[0]
            context_label = context_labels[combined_class]
            probability = float(probabilities[combined_class])
        except Exception:
            context_label = "Social"
            probability = 0.5
            probabilities = np.array([0.0, 0.5, 0.5])
    else:
        context_label = "Social" if sentiment_confidence >= 0.35 or keyword_confidence >= 0.35 else "Disengaged"
        probability = 0.5
        probabilities = np.array([0.0, 0.5, 0.5])

    if context_label == "Disengaged":
        final_label = "Passive" if probability < 0.8 else "Disengaged"
    elif context_label == "Alarmed":
        final_label = "Alarmed" if probability >= 0.8 else "Alert"
    else:
        final_label = "Social" if probability >= 0.8 else "Passive"

    if return_probabilities:
        return context_label, final_label, probabilities
    return context_label, final_label


def stop_handler(_signum, _frame):
    global running
    running = False


def listen_and_process():
    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    pa = pyaudio.PyAudio()
    try:
        while running:
            audio = capture_speech_segment(pa, timeout_seconds=3.0)
            if audio is None:
                classify_context(0.0, 0.0, 0.0)
                continue

            ambient_confidence, _ = classify_ambient(audio)
            _, sentiment_confidence, keyword_confidence, _, _ = process_speech(audio)
            classify_context(ambient_confidence, keyword_confidence, sentiment_confidence)
    finally:
        pa.terminate()


def get_speech_context_model():
    global speech_nli
    if speech_nli is None:
        from transformers import pipeline

        speech_nli = pipeline(
            "zero-shot-classification",
            model="typeform/distilbert-base-uncased-mnli",
        )
    return speech_nli


def classify_speech_semantics(transcription):
    if not transcription:
        return {state: 0.2 for state in SPEECH_STATES}

    try:
        result = get_speech_context_model()(
            transcription,
            candidate_labels=list(SPEECH_STATES),
            hypothesis_template="This spoken interaction indicates a {} person or situation.",
        )
        return dict(zip(result["labels"], result["scores"]))
    except Exception as exc:
        print(f"Local speech context model unavailable: {exc}")
        return {state: 0.2 for state in SPEECH_STATES}


def classify_speech_acoustics(audio):
    energy = rms(audio)
    energy_score = min(1.0, energy / 0.12)

    if len(audio) > 1:
        zero_crossings = float(np.mean(np.abs(np.diff(np.signbit(audio)))))
    else:
        zero_crossings = 0.0

    scores = {
        "Disengaged": 0.50 * (1.0 - energy_score) + 0.20 * (1.0 - zero_crossings),
        "Passive": 0.20 * (1.0 - energy_score) + 0.20,
        "Social": 0.20 * energy_score + 0.25 * zero_crossings,
        "Alert": 0.35 * energy_score + 0.25 * zero_crossings,
        "Alarmed": 0.60 * energy_score + 0.30 * zero_crossings,
    }
    total = sum(scores.values())
    return {state: value / total for state, value in scores.items()}


def emergency_intent_score(transcription):
    if not transcription:
        return 0.0

    text = " " + re.sub(r"[^a-zA-Z ]", " ", transcription.lower()) + " "
    concepts = (
        (" fire ", " flame ", " flames ", " smoke ", " burning ", " fire alarm "),
        (" emergency ", " danger ", " dangerous ", " evacuate ", " evacuation ", " explosion "),
        (" help ", " run ", " escape ", " get out ", " alarm ", " 911 ", " call emergency "),
        (" gas leak ", " bomb ", " shooting ", " injured ", " life threat "),
    )
    category_hits = sum(any(term in text for term in terms) for terms in concepts)
    if category_hits >= 2:
        return 0.95
    if category_hits == 1:
        return 0.65
    return 0.0
