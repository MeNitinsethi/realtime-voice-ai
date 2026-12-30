import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.voice_pipeline import (AudioChunk, LatencyBudget, StreamingPipeline,
    TurnState, TurnTakingMachine, VoiceActivityDetector, chunk_audio,
    extract_features, synthetic_conversation)

class TestVoicePipeline(unittest.TestCase):
    def test_chunking_covers_signal(self):
        chunks = chunk_audio(np.zeros(16000), 16000, 20)
        self.assertEqual(len(chunks), 50)
        self.assertAlmostEqual(chunks[1].start_ms, 20.0)
    def test_chunking_rejects_bad_rate(self):
        with self.assertRaises(ValueError): chunk_audio(np.zeros(10), 0)
    def test_features_of_tone(self):
        t = np.arange(320)/16000
        f = extract_features(AudioChunk(0.5*np.sin(2*np.pi*440*t), 16000))
        self.assertGreater(f.rms, 0.3); self.assertGreater(f.spectral_centroid_hz, 300)
    def test_silence_is_quiet(self):
        f = extract_features(AudioChunk(np.zeros(320), 16000))
        self.assertEqual(f.rms, 0.0)
    def test_vad_detects_speech_and_end(self):
        vad = VoiceActivityDetector(threshold=0.05, hangover_chunks=2)
        loud = extract_features(AudioChunk(np.full(320, 0.4), 16000))
        quiet = extract_features(AudioChunk(np.zeros(320), 16000))
        self.assertEqual(vad.process(loud), "speech_start")
        self.assertIsNone(vad.process(quiet))
        self.assertEqual(vad.process(quiet), "speech_end")
    def test_turn_machine_and_barge_in(self):
        m = TurnTakingMachine()
        for e in ["start","speech_start","speech_end","response_ready"]:
            m.handle(e)
        self.assertEqual(m.state, TurnState.AGENT_SPEAKING)
        m.handle("speech_start")  # user interrupts
        self.assertEqual(m.state, TurnState.USER_SPEAKING); self.assertEqual(m.barge_ins, 1)
    def test_impossible_event_ignored(self):
        m = TurnTakingMachine(); m.handle("tts_end")
        self.assertEqual(m.state, TurnState.IDLE)
    def test_latency_budget(self):
        b = LatencyBudget(budget_ms=500)
        for ms in [100,110,120]: b.record("asr", ms)
        b.record("llm", 200)
        s = b.summary(); self.assertTrue(s["within_budget"]); self.assertIn("WITHIN", b.report())
    def test_end_to_end_pipeline(self):
        signal, sr = synthetic_conversation()
        result = StreamingPipeline().run(signal, sr)
        self.assertEqual(len(result["transcripts"]), 2)
        self.assertGreater(result["speech_ratio"], 0.3)
        self.assertIn("agent_speaking", result["turn_history"])

if __name__ == "__main__": unittest.main()
