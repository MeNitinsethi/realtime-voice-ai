import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.voice_pipeline import StreamingPipeline, synthetic_conversation

def main():
    signal, sr = synthetic_conversation()
    pipe = StreamingPipeline()
    result = pipe.run(signal, sr)
    print(f"Signal: {len(signal)/sr:.1f}s at {sr} Hz, {len(pipe.features)} chunks of 20 ms")
    print("VAD events (ms, event):", result["events"])
    print(f"Speech ratio: {result['speech_ratio']:.2f}")
    for t in result["transcripts"]: print("Transcript:", t)
    print("Turn history:", " -> ".join(result["turn_history"]))
    print(pipe.latency.report())

if __name__ == "__main__":
    main()
