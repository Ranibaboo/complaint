"""
src/features/feature_pipeline.py - Unified feature engineering pipeline.

Converts raw complaints (text / audio / video) into ML-ready feature vectors.
Offline fallback: TF-IDF when sentence-transformers unavailable.
"""

from __future__ import annotations
import os
import re
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

USE_TFIDF_FALLBACK = os.environ.get("USE_TFIDF_FALLBACK", "1") == "1"


class TFIDFEmbedding:
    """Offline TF-IDF fallback for embeddings when sentence-transformers unavailable."""

    def __init__(self, max_features: int = 384):
        self.max_features = max_features
        self.vectorizer = None

    def fit(self, texts: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        vocab_size = min(self.max_features, max(len(texts), 10))
        self.vectorizer = TfidfVectorizer(
            max_features=vocab_size,
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.95 if len(texts) > 1 else 1.0,
            sublinear_tf=True,
            analyzer='word',
            token_pattern=r'(?u)\b\w+\b',
        )
        self.vectorizer.fit(texts)
        logger.info(f"TF-IDF vectorizer fitted on {len(texts)} texts, vocab size: {len(self.vectorizer.vocabulary_)}")
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("TF-IDF not fitted. Call fit() first.")
        arr = self.vectorizer.transform(texts).toarray().astype(np.float32)
        
        if arr.shape[1] < self.max_features:
            pad_width = ((0, 0), (0, self.max_features - arr.shape[1]))
            arr = np.pad(arr, pad_width, mode='constant', constant_values=0)
        
        return arr

    def transform_single(self, text: str) -> np.ndarray:
        return self.transform([text])[0]


# ─────────────────────────────────────────────
# Text Processor
# ─────────────────────────────────────────────

class TextProcessor:
    """
    Handles multilingual text cleaning and normalization.
    Uses sentence-transformers for multilingual embeddings.
    Falls back to TF-IDF when sentence-transformers unavailable.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self._model = None
        self._lang_detector = None
        self._tfidf_fallback = None
        self._use_tfidf = False

    def _load_model(self):
        if self._model is None:
            if USE_TFIDF_FALLBACK:
                self._use_tfidf = True
                logger.warning("Using TF-IDF fallback (offline mode)")
                return
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
            except Exception as e:
                logger.warning(f"sentence-transformers unavailable ({e}), using TF-IDF fallback")
                self._use_tfidf = True

    def _ensure_tfidf(self, texts: List[str]):
        if self._tfidf_fallback is None:
            self._tfidf_fallback = TFIDFEmbedding(max_features=384)
            self._tfidf_fallback.fit(texts)
        elif len(texts) == 1:
            current_dim = len(self._tfidf_fallback.transform_single("test"))
            check_emb = self._tfidf_fallback.transform_single(texts[0])
            if len(check_emb) != current_dim:
                logger.warning(f"Re-fitting TF-IDF due to dimension mismatch: {len(check_emb)} vs {current_dim}")
                self._tfidf_fallback = TFIDFEmbedding(max_features=384)
                self._tfidf_fallback.fit(texts)

    def _load_lang_detector(self):
        if self._lang_detector is None:
            try:
                from langdetect import detect
                self._lang_detector = detect
            except ImportError:
                logger.warning("langdetect not installed, language detection disabled.")

    def clean_text(self, text: str) -> str:
        """Basic cleaning: strip extra whitespace, remove control chars."""
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def detect_language(self, text: str) -> Optional[str]:
        self._load_lang_detector()
        if self._lang_detector:
            try:
                return self._lang_detector(text)
            except Exception:
                return None
        return None

    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Return (N, dim) float32 embedding matrix."""
        self._load_model()
        cleaned = [self.clean_text(t) for t in texts]
        
        if self._use_tfidf:
            self._ensure_tfidf(cleaned)
            embeddings = self._tfidf_fallback.transform(cleaned)
            return embeddings.astype(np.float32)
        
        embeddings = self._model.encode(
            cleaned,
            batch_size=batch_size,
            show_progress_bar=len(cleaned) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def embed_single(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


# ─────────────────────────────────────────────
# Audio Processor
# ─────────────────────────────────────────────

class AudioProcessor:
    """
    Offline speech-to-text using Vosk (offline STT).
    Optionally extracts acoustic features with librosa.
    """

    def __init__(self, whisper_model: str = "base"):
        self.whisper_model_size = whisper_model
        self._vosk_model = None
        self._vosk_recognizer = None

    def _load_vosk(self):
        if self._vosk_model is None:
            try:
                import vosk
                model_path = os.path.join("data", "models", "vosk-model")
                if os.path.exists(model_path):
                    logger.info(f"Loading Vosk model from: {model_path}")
                    self._vosk_model = vosk.Model(model_path)
                else:
                    logger.warning(f"Vosk model not found at {model_path}. Using fallback.")
            except Exception as e:
                logger.error(f"Vosk load failed: {e}")
                raise

    def transcribe(self, audio_path: str) -> Dict[str, Any]:
        """
        Transcribe audio file → {text, language, segments}.
        Returns empty dict if Vosk unavailable.
        """
        self._load_vosk()
        try:
            import vosk
            import subprocess
            import json
            
            # Convert to wav 16kHz first
            wav_path = audio_path.replace(".wav", "_16k.wav")
            subprocess.run([
                "ffmpeg", "-i", audio_path, "-ar", "16000", "-ac", "1",
                wav_path, "-y", "-loglevel", "quiet"
            ], check=True)
            
            recognizer = vosk.KaldiRecognizer(self._vosk_model, 16000)
            result_text = []
            
            with subprocess.Popen(
                ["ffmpeg", "-i", wav_path, "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
                stdout=subprocess.PIPE
            ) as process:
                while True:
                    data = process.stdout.read(4000)
                    if not data:
                        break
                    if recognizer.AcceptWaveform(data, len(data)):
                        res = json.loads(recognizer.Result())
                        if res.get("text"):
                            result_text.append(res["text"])
            
            final = json.loads(recognizer.FinalResult())
            if final.get("text"):
                result_text.append(final["text"])
            
            os.remove(wav_path)
            
            return {
                "text": " ".join(result_text).strip(),
                "language": "en",
                "segments": result_text,
            }
        except Exception as e:
            logger.warning(f"Vosk transcription failed for {audio_path}: {e}")
            return {"text": "", "language": "unknown", "segments": []}

    def extract_acoustic_features(self, audio_path: str) -> np.ndarray:
        """Extract MFCC + spectral features (13-dim) for acoustic context."""
        try:
            import librosa
            y, sr = librosa.load(audio_path, sr=16000)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            zcr = librosa.feature.zero_crossing_rate(y)
            features = np.concatenate([
                np.mean(mfcc, axis=1),     # 13
                np.std(mfcc, axis=1),      # 13
                np.mean(chroma, axis=1),   # 12
                [np.mean(zcr)],            # 1
            ])
            return features.astype(np.float32)
        except Exception as e:
            logger.warning(f"Acoustic feature extraction failed: {e}")
            return np.zeros(39, dtype=np.float32)


# ─────────────────────────────────────────────
# Video Processor
# ─────────────────────────────────────────────

class VideoProcessor:
    """
    Extracts audio from video, then uses AudioProcessor for transcription.
    Optionally extracts keyframes.
    """

    def __init__(self, frame_interval: int = 30):
        self.frame_interval = frame_interval
        self._audio_proc = AudioProcessor()

    def extract_audio(self, video_path: str, output_dir: str = "data/temp") -> Optional[str]:
        """Extract audio track from video file → wav path."""
        try:
            import subprocess
            os.makedirs(output_dir, exist_ok=True)
            audio_path = os.path.join(output_dir, "extracted_audio.wav")
            
            # Try ffmpeg first
            subprocess.run([
                "ffmpeg", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                audio_path, "-y", "-loglevel", "quiet"
            ], check=True)
            return audio_path
        except Exception as e:
            logger.warning(f"Audio extraction failed: {e}")
            # Fallback: try copying video as audio
            try:
                import shutil
                audio_path = video_path.rsplit(".", 1)[0] + ".wav"
                shutil.copy(video_path, audio_path)
                return audio_path
            except:
                return None

    def extract_keyframes(self, video_path: str, max_frames: int = 5) -> List[np.ndarray]:
        """Extract representative frames from video."""
        frames = []
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            interval = max(1, total // max_frames)
            for idx in range(0, total, interval):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
                if len(frames) >= max_frames:
                    break
            cap.release()
        except Exception as e:
            logger.warning(f"Keyframe extraction failed: {e}")
        return frames

    def process_video(self, video_path: str) -> Dict[str, Any]:
        """Full video → transcript + metadata."""
        audio_path = self.extract_audio(video_path)
        if not audio_path:
            return {"text": "", "language": "unknown"}
        return self._audio_proc.transcribe(audio_path)


# ─────────────────────────────────────────────
# Unified Feature Pipeline
# ─────────────────────────────────────────────

class FeaturePipeline:
    """
    Orchestrates text/audio/video processing into a single embedding vector.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.text_proc = TextProcessor(
            model_name=config.get("embedding", {}).get(
                "model_name",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
        )
        self.audio_proc = AudioProcessor(
            whisper_model=config.get("audio", {}).get("whisper_model", "base")
        )
        self.video_proc = VideoProcessor(
            frame_interval=config.get("video", {}).get("frame_interval", 30)
        )

    def process_complaint_text(self, text: str) -> Tuple[str, np.ndarray, Optional[str]]:
        """
        Process text complaint.
        Returns: (cleaned_text, embedding, detected_language)
        """
        cleaned = self.text_proc.clean_text(text)
        language = self.text_proc.detect_language(cleaned)
        embedding = self.text_proc.embed_single(cleaned)
        return cleaned, embedding, language

    def process_batch(self, texts: List[str], df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Batch process texts - fits TF-IDF on all texts first.
        Returns: (embeddings, tabular_features, languages, cleaned_texts)
        """
        cleaned = [self.text_proc.clean_text(t) for t in texts]
        
        self.text_proc._ensure_tfidf(cleaned)
        embeddings = self.text_proc._tfidf_fallback.transform(cleaned)
        
        languages = ["en"] * len(texts)
        
        tabular_list = []
        for i, txt in enumerate(cleaned):
            row = df.iloc[i] if i < len(df) else None
            cat = row.get("category") if row is not None else None
            ts = row.get("timestamp") if row is not None else None
            tab = self.extract_tabular_features(txt, category=cat, language="en", timestamp=ts)
            tabular_list.append(tab)
        
        tabular_features = np.array(tabular_list, dtype=np.float32)
        return embeddings, tabular_features, languages, cleaned

    def process_audio_complaint(self, audio_path: str) -> Tuple[str, np.ndarray, Optional[str]]:
        """
        Process audio complaint: transcribe → embed.
        Returns: (transcript, embedding, language)
        """
        result = self.audio_proc.transcribe(audio_path)
        transcript = result.get("text", "")
        language = result.get("language")
        if transcript:
            embedding = self.text_proc.embed_single(transcript)
        else:
            embedding = np.zeros(384, dtype=np.float32)
        return transcript, embedding, language

    def process_video_complaint(self, video_path: str) -> Tuple[str, np.ndarray, Optional[str]]:
        """
        Process video complaint: extract audio → transcribe → embed.
        """
        result = self.video_proc.process_video(video_path)
        transcript = result.get("text", "")
        language = result.get("language")
        if transcript:
            embedding = self.text_proc.embed_single(transcript)
        else:
            embedding = np.zeros(384, dtype=np.float32)
        return transcript, embedding, language

    def process_officer_profile(self, officer) -> np.ndarray:
        """
        Build a text description of an officer and embed it.
        Used for semantic matching.
        """
        profile_text = (
            f"Department: {officer.department.value}. "
            f"Skills: {', '.join(officer.skills)}. "
            f"Expertise: {', '.join(officer.expertise_keywords)}. "
            f"Location: {officer.location.district if officer.location else 'unknown'}."
        )
        return self.text_proc.embed_single(profile_text)

    def extract_tabular_features(self, text: str, category: Optional[str] = None,
                                  language: Optional[str] = None,
                                  timestamp: Optional[Any] = None) -> np.ndarray:
        """
        Extract handcrafted tabular features for classical ML models.
        Returns a fixed-size numeric vector.
        """
        features = {}

        # Text length features
        features["text_len"] = len(text)
        features["word_count"] = len(text.split())
        features["sentence_count"] = text.count('.') + text.count('!') + text.count('?')
        features["exclamation_count"] = text.count('!')
        features["uppercase_ratio"] = sum(1 for c in text if c.isupper()) / max(len(text), 1)

        # Urgency keywords
        urgent_keywords = ["urgent", "emergency", "immediately", "critical", "danger",
                           "accident", "fire", "flood", "outbreak", "attack", "burst"]
        features["urgency_score"] = sum(1 for kw in urgent_keywords if kw in text.lower())

        # Category one-hot (8 categories)
        categories = list(["Water & Sanitation", "Electricity", "Roads & Infrastructure",
                           "Health Services", "Environment", "Taxation",
                           "Public Safety", "Housing"])
        for cat in categories:
            features[f"cat_{cat.replace(' ', '_').replace('&', 'n')}"] = 1.0 if category == cat else 0.0

        # Language one-hot
        langs = ["en", "hi", "fr", "ur", "te", "ta"]
        for lang in langs:
            features[f"lang_{lang}"] = 1.0 if language == lang else 0.0

        # Time features
        if timestamp is not None:
            dt = pd.Timestamp(timestamp)
            features["hour_of_day"] = dt.hour / 23.0
            features["day_of_week"] = dt.dayofweek / 6.0
            features["month"] = dt.month / 12.0
        else:
            features["hour_of_day"] = 0.5
            features["day_of_week"] = 0.5
            features["month"] = 0.5

        return np.array(list(features.values()), dtype=np.float32)

    def build_full_feature_vector(self, embedding: np.ndarray,
                                   tabular: np.ndarray) -> np.ndarray:
        """Concatenate semantic embedding + tabular features."""
        return np.concatenate([embedding, tabular]).astype(np.float32)