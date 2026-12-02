import os
import sounddevice as sd
import soundfile as sf
import numpy as np

# Configuration
DURATION = 8
SAMPLE_RATE = 16000
CHANNELS = 1

SAMPLES_DIR = "voice_samples"

os.makedirs(SAMPLES_DIR, exist_ok=True)


def record_sample(sample_number):

    print(f"\nPreparing Voice Sample {sample_number}")

    print("Speak the following sentence:")

    print("My voice is my identity. VoiceGuard AI protects my applications.")

    input("\nPress ENTER when you are ready to record...")

    print("\nRecording started. Speak now!")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    )

    sd.wait()

    peak = float(np.max(np.abs(audio)))

    if peak < 0.005:
        print("Recording level is too low. Please try again.")
        return False

    filename = os.path.join(
        SAMPLES_DIR,
        f"sample_{sample_number}.wav"
    )

    sf.write(filename, audio, SAMPLE_RATE)

    print(f"Sample {sample_number} saved: {filename}")

    print(f"Audio peak: {peak:.5f}")

    return True


def enroll_voice():

    print("=" * 45)
    print("       VOICEGUARD AI ENROLLMENT")
    print("=" * 45)

    for number in range(1, 4):

        while not record_sample(number):
            print("\nPlease record this sample again.")

    print("\nAll three voice samples recorded successfully!")

    print("Your recordings are saved in the voice_samples folder.")


if __name__ == "__main__":
    enroll_voice()
    