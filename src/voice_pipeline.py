"""Streaming voice-AI pipeline simulation (original code).

No microphone, network, or paid API is required. Real Whisper/TTS systems
plug in through the optional hook callables documented in the README.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np


@dataclass
class AudioChunk:
    samples: np.ndarray
    sample_rate: int
    index: int = 0
    start_ms: float = 0.0

    @property
    def duration_ms(self) -> float:
        return 1000.0 * len(self.samples) / self.sample_rate if self.sample_rate else 0.0


@dataclass
class ChunkFeatures:
    index: int
    start_ms: float
    rms: float
    peak: float
    zero_crossing_rate: float
    spectral_centroid_hz: float
    is_speech: bool = False


def synthetic_conversation(sample_rate=16000, seed=7):
    """Silence, speech-like tone+noise, silence, shorter speech, silence."""
    rng = np.random.default_rng(seed)
    parts = []
    def silence(sec): return 0.002 * rng.standard_normal(int(sec*sample_rate))
    def speech(sec, base):
        t = np.arange(int(sec*sample_rate)) / sample_rate
        env = 0.6 + 0.4*np.sin(2*np.pi*3*t)
        sig = env*(0.35*np.sin(2*np.pi*base*t) + 0.15*np.sin(2*np.pi*2*base*t))
        return sig + 0.03*rng.standard_normal(len(t))
    parts = [silence(0.4), speech(1.2, 140), silence(0.6), speech(0.8, 190), silence(0.4)]
    return np.concatenate(parts).astype(np.float64), sample_rate


def chunk_audio(signal, sample_rate=16000, chunk_ms=20):
    """Split a 1-D signal into fixed-duration streaming chunks."""
    if sample_rate <= 0 or chunk_ms <= 0:
        raise ValueError("sample_rate and chunk_ms must be positive")
    signal = np.asarray(signal, dtype=np.float64).ravel()
    size = max(1, int(sample_rate * chunk_ms / 1000))
    chunks = []
    for i, start in enumerate(range(0, len(signal), size)):
        chunks.append(AudioChunk(signal[start:start+size], sample_rate, i,
                                 1000.0*start/sample_rate))
    return chunks


def extract_features(chunk: AudioChunk) -> ChunkFeatures:
    x = np.asarray(chunk.samples, dtype=np.float64)
    if len(x) == 0:
        return ChunkFeatures(chunk.index, chunk.start_ms, 0, 0, 0, 0)
    rms = float(np.sqrt(np.mean(x*x)))
    peak = float(np.max(np.abs(x)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x))))) if len(x) > 1 else 0.0
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), d=1.0/chunk.sample_rate)
    centroid = float(np.sum(freqs*spectrum)/np.sum(spectrum)) if np.sum(spectrum) > 0 else 0.0
    return ChunkFeatures(chunk.index, chunk.start_ms, rms, peak, zcr, centroid)


class VoiceActivityDetector:
    """Energy VAD with hangover so brief pauses do not chop a sentence."""

    def __init__(self, threshold=0.05, hangover_chunks=5):
        self.threshold = threshold
        self.hangover_chunks = hangover_chunks
        self._hangover = 0
        self.active = False

    def process(self, features: ChunkFeatures) -> str | None:
        loud = features.rms >= self.threshold
        event = None
        if loud:
            self._hangover = self.hangover_chunks
            if not self.active:
                self.active = True
                event = "speech_start"
        elif self.active:
            self._hangover -= 1
            if self._hangover <= 0:
                self.active = False
                event = "speech_end"
        features.is_speech = self.active
        return event


class TurnState(Enum):
    IDLE = "idle"; LISTENING = "listening"; USER_SPEAKING = "user_speaking"
    PROCESSING = "processing"; AGENT_SPEAKING = "agent_speaking"


class TurnTakingMachine:
    """Explicit turn-taking, including barge-in while the agent speaks."""
    TRANSITIONS = {
        (TurnState.IDLE, "start"): TurnState.LISTENING,
        (TurnState.LISTENING, "speech_start"): TurnState.USER_SPEAKING,
        (TurnState.USER_SPEAKING, "speech_end"): TurnState.PROCESSING,
        (TurnState.PROCESSING, "response_ready"): TurnState.AGENT_SPEAKING,
        (TurnState.AGENT_SPEAKING, "tts_end"): TurnState.LISTENING,
        (TurnState.AGENT_SPEAKING, "speech_start"): TurnState.USER_SPEAKING,  # barge-in
        (TurnState.LISTENING, "stop"): TurnState.IDLE,
        (TurnState.USER_SPEAKING, "stop"): TurnState.IDLE,
        (TurnState.PROCESSING, "stop"): TurnState.IDLE,
        (TurnState.AGENT_SPEAKING, "stop"): TurnState.IDLE,
    }

    def __init__(self):
        self.state = TurnState.IDLE
        self.history = [self.state.value]
        self.barge_ins = 0

    def handle(self, event: str) -> TurnState:
        nxt = self.TRANSITIONS.get((self.state, event))
        if nxt is None:
            return self.state  # ignore impossible events instead of crashing a call
        if self.state is TurnState.AGENT_SPEAKING and event == "speech_start":
            self.barge_ins += 1
        self.state = nxt
        self.history.append(nxt.value)
        return self.state


@dataclass
class LatencyBudget:
    """Per-stage latency accounting against a conversational budget."""
    budget_ms: float = 800.0
    stages: dict = field(default_factory=dict)

    def record(self, stage: str, ms: float):
        if ms < 0: raise ValueError("latency cannot be negative")
        self.stages.setdefault(stage, []).append(float(ms))

    @staticmethod
    def _p95(values):
        return float(np.percentile(np.array(values), 95)) if values else 0.0

    def summary(self):
        rows = {k: {"mean_ms": float(np.mean(v)), "p95_ms": self._p95(v), "n": len(v)}
                for k, v in self.stages.items()}
        total_p95 = sum(r["p95_ms"] for r in rows.values())
        return {"stages": rows, "total_p95_ms": total_p95,
                "budget_ms": self.budget_ms, "within_budget": total_p95 <= self.budget_ms}

    def report(self) -> str:
        s = self.summary()
        lines = ["Latency budget report", "-"*52]
        for name, r in s["stages"].items():
            bar = "#" * max(1, int(r["p95_ms"] / 20))
            lines.append(f"{name:<16} mean {r['mean_ms']:6.1f} ms  p95 {r['p95_ms']:6.1f} ms  {bar}")
        verdict = "WITHIN" if s["within_budget"] else "OVER"
        lines.append(f"Total p95 {s['total_p95_ms']:.1f} ms vs budget {s['budget_ms']:.0f} ms: {verdict}")
        return "\n".join(lines)


class StreamingPipeline:
    """Chunk -> features -> VAD -> turn machine, with optional ASR/TTS hooks.

    asr_hook(samples, sample_rate) -> str and tts_hook(text) -> samples are
    where a real Whisper / TTS engine would be attached. Defaults simulate.
    """
    def __init__(self, asr_hook=None, tts_hook=None, vad=None):
        self.asr_hook = asr_hook or (lambda samples, sr: f"[simulated transcript: {len(samples)/sr:.2f}s of speech]")
        self.tts_hook = tts_hook or (lambda text: np.zeros(1600))
        self.vad = vad or VoiceActivityDetector()
        self.turns = TurnTakingMachine()
        self.latency = LatencyBudget()
        self.events, self.transcripts, self.features = [], [], []

    def run(self, signal, sample_rate=16000, chunk_ms=20):
        self.turns.handle("start")
        speech_buffer = []
        for chunk in chunk_audio(signal, sample_rate, chunk_ms):
            feats = extract_features(chunk)
            self.features.append(feats)
            event = self.vad.process(feats)
            self.latency.record("vad", 0.4 + feats.rms)  # simulated stage cost
            if feats.is_speech:
                speech_buffer.append(chunk.samples)
            if event:
                self.events.append((round(chunk.start_ms), event))
                self.turns.handle(event)
                if event == "speech_end" and speech_buffer:
                    audio = np.concatenate(speech_buffer); speech_buffer = []
                    self.latency.record("asr", 120 + 40*len(audio)/sample_rate)
                    text = self.asr_hook(audio, sample_rate)
                    self.transcripts.append(text)
                    self.latency.record("llm", 220)
                    reply = f"Echo: {text}"
                    self.latency.record("tts_first_audio", 90)
                    self.tts_hook(reply)
                    self.turns.handle("response_ready")
                    self.turns.handle("tts_end")
        return {"events": self.events, "transcripts": self.transcripts,
                "turn_history": self.turns.history, "latency": self.latency.summary(),
                "speech_ratio": float(np.mean([f.is_speech for f in self.features])) if self.features else 0.0}
