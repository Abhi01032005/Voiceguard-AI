from voice_engine import load_voice_model, verify_voice
import sounddevice as sd
import soundfile as sf
import numpy as np

SAMPLE_RATE = 16000
DURATION = 8

def record_voice():
    print("\nSpeak this sentence:")
    print("My voice is my identity. VoiceGuard AI protects my applications.")

    input("\nPress ENTER to start recording...")

    print("Recording...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    sf.write("verification.wav", audio, SAMPLE_RATE)

    print("Recording completed.")

    return "verification.wav"


if __name__ == "__main__":

    print("Loading AI voice recognition model...")

    model = load_voice_model()

    audio_path = record_voice()

    similarity = verify_voice(model, audio_path)

    print("\n========== VOICE VERIFICATION ==========")
    print(f"Voice Similarity: {similarity:.2f}%")

    if similarity >= 75:
        print("Voice appears to match the enrolled speaker.")
    else:
        print("Voice does not appear to match the enrolled speaker.")