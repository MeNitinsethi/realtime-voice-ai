# Realtime Voice AI — Streaming Pipeline Simulation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/realtime-voice-ai/blob/main/notebook.ipynb)

## The layman story
Imagine a good phone receptionist. She does not wait for you to finish a
whole paragraph before thinking, and she notices instantly when you start
talking over her. A realtime voice agent needs the same reflexes: listen in
tiny slices, notice when speech starts and stops, take turns politely, allow
interruptions (barge-in), and answer fast enough that the pause does not feel
awkward. This project simulates that whole reflex loop offline — no
microphone, no paid API — so the timing and turn-taking logic can be tested
like any other software.

**Why it is used:** voice agents fail on feel, not just accuracy. If the
system chops sentences, talks over the user, or replies after two seconds,
people hang up. Measuring each stage against a latency budget (here 800 ms)
finds the slow stage before users do.

**Where else it is usable:** call-centre copilots, voice ordering, language
practice apps, accessibility tools, meeting assistants, and any product where
a person speaks and expects a spoken reply.

**How Nitin can explain he worked on it:** "I built the streaming core of a
voice agent: 20 ms audio chunks, NumPy feature extraction (RMS energy,
zero-crossing rate, spectral centroid), an energy voice-activity detector
with hangover so pauses do not cut sentences, an explicit turn-taking state
machine with barge-in, and a per-stage latency budget report with p95. Real
Whisper ASR and TTS plug in behind two hook functions; everything else is
testable offline with synthetic audio."

## Architecture
```
signal -> chunk_audio (20 ms) -> extract_features (NumPy FFT)
       -> VoiceActivityDetector (threshold + hangover)
       -> TurnTakingMachine (idle/listening/speaking/processing/agent)
       -> asr_hook -> reply -> tts_hook
       -> LatencyBudget (mean / p95 per stage vs 800 ms)
```
- `src/voice_pipeline.py` — all components, documented hooks for Whisper/TTS.
- `src/demo.py` — synthetic conversation end to end.
- `tests/` — 9 tests. `notebook.ipynb` — explained walkthrough with charts.

## Optional real Whisper / TTS hooks
```python
def my_asr(samples, sample_rate):   # e.g. faster-whisper transcribe
    ...
def my_tts(text):                   # e.g. a local TTS engine -> samples
    ...
pipe = StreamingPipeline(asr_hook=my_asr, tts_hook=my_tts)
```
They are intentionally not dependencies: tests must run anywhere, offline.

## Run it
```bash
pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
```

## Credit
Inspiration: Instagram @jaggs.hq "30 AI Projects" list (reference only).
All code here is original; no third-party code was copied.
