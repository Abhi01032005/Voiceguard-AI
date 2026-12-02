import sounddevice as sd
import soundfile as sf
import numpy as np

# Recording configuration
DURATION = 5
CHANNELS = 1
OUTPUT_FILE = "test_recording.wav"


def show_microphones():
    """Display all available microphone devices."""

    print("\nAvailable Microphones")
    print("-" * 50)

    devices = sd.query_devices()

    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            print(
                f"Device ID: {index} | "
                f"Name: {device['name']} | "
                f"Sample Rate: {device['default_samplerate']}"
            )


def record_voice():
    """Record voice using the selected microphone."""

    show_microphones()

    try:
        device_id = int(input("\nEnter your microphone Device ID: "))

        device = sd.query_devices(device_id)

        if device["max_input_channels"] < 1:
            print("Selected device is not a microphone.")
            return

        sample_rate = int(device["default_samplerate"])

        print("\nMicrophone selected:", device["name"])
        print("Recording will start in 2 seconds...")

        sd.sleep(2000)

        print("\nRecording started. Speak now!")

        audio = sd.rec(
            int(DURATION * sample_rate),
            samplerate=sample_rate,
            channels=CHANNELS,
            dtype="float32",
            device=device_id
        )

        sd.wait()

        print("\nRecording completed!")

        # Calculate audio levels
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))

        print(f"Peak audio level: {peak:.6f}")
        print(f"Average audio level (RMS): {rms:.6f}")

        # Save the recording
        sf.write(
            OUTPUT_FILE,
            audio,
            sample_rate
        )

        print(f"\nRecording saved successfully: {OUTPUT_FILE}")

        if peak < 0.005:
            print("Warning: Audio level is very low.")
        else:
            print("Microphone is capturing audio successfully!")

    except ValueError:
        print("Please enter a valid microphone Device ID.")

    except Exception as error:
        print("Microphone error:", error)


if __name__ == "__main__":
    record_voice()