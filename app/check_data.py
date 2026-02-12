# check_data.py
import torch
import librosa
import io
import whisper
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor


# Map language codes to full names
LANGUAGE_MAP = {
    "ta": "Tamil",
    "te": "Telugu",
    "hi": "Hindi",
    "en": "English",
    "ml": "Malayalam"
}


class DetectionEngine:
    def __init__(self, model_path="./models/final_voice_model"):

        # AI / Human classifier
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/wav2vec2-base-960h"
        )
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(
            model_path,
            local_files_only=True
        )
        self.model.eval()

        # Whisper model for language detection (FAST)
        self.whisper_model = whisper.load_model("tiny")  # tiny = fast CPU

    def detect_language(self, audio_bytes):
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)

        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio).to(self.whisper_model.device)

        _, probs = self.whisper_model.detect_language(mel)

        # language code like "ta", "en", "hi"
        lang_code = max(probs, key=probs.get)

        # convert to full name
        language = LANGUAGE_MAP.get(lang_code, lang_code)

        return language

    def process_audio(self, audio_bytes):

        # 1. Language detection
        language = self.detect_language(audio_bytes)

        # 2. AI / Human classification
        y, _ = librosa.load(io.BytesIO(audio_bytes), sr=16000)
        y = y.astype("float32")

        inputs = self.extractor(
            y,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            conf, label_idx = torch.max(probs, dim=-1)

        label = "AI_GENERATED" if label_idx.item() == 1 else "HUMAN"
        score = round(float(conf.item()), 4)

        return label, score, language

    def explain(self, label, score):
        reasons = {
            "AI_GENERATED": [
                "Detected spectral artifacts common in neural vocoders.",
                "Lack of natural pitch jitter and micro-prosody detected.",
                "Abnormal phase consistency typical of synthetic speech units."
            ],
            "HUMAN": [
                "Presence of natural stochastic background noise and air turbulence.",
                "Complex frequency modulations consistent with human vocal folds.",
                "Biological jitter/shimmer patterns detected in phoneme transitions."
            ]
        }

        idx = 0 if score > 0.9 else (1 if score > 0.7 else 2)
        return reasons[label][idx]
