import os
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from speechbrain.inference.speaker import EncoderClassifier


# =====================================
# CONFIGURATION
# =====================================

SAMPLE_RATE = 16000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SAMPLES_DIR = os.path.join(BASE_DIR, "voice_samples")

TEMPLATE_FILE = os.path.join(
    BASE_DIR,
    "voice_template.npy"
)

MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"


# =====================================
# LOAD AI MODEL
# =====================================

def load_voice_model():

    print("Loading ECAPA-TDNN model...")

    model = EncoderClassifier.from_hparams(
        source=MODEL_ID,
        savedir=os.path.join(
            BASE_DIR,
            "pretrained_models",
            "ecapa"
        ),
        run_opts={"device": "cpu"}
    )

    print("Voice recognition model loaded!")

    return model


# =====================================
# AUDIO PREPROCESSING
# =====================================

def load_audio(audio_path):

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32"
    )

    # Convert stereo to mono.
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if audio.size == 0:
        raise ValueError("Audio file is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    # Convert NumPy audio to PyTorch tensor.
    waveform = torch.from_numpy(audio.copy())

    # Resample to 16 kHz when necessary.
    if sample_rate != SAMPLE_RATE:

        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=sample_rate,
            new_freq=SAMPLE_RATE
        )

    # Add batch dimension.
    waveform = waveform.unsqueeze(0)

    return waveform


# =====================================
# EXTRACT SPEAKER EMBEDDING
# =====================================

def extract_embedding(model, audio_path):

    waveform = load_audio(audio_path)

    with torch.inference_mode():

        embedding = model.encode_batch(waveform)

    embedding = embedding.squeeze().cpu()

    embedding = F.normalize(
        embedding,
        p=2,
        dim=0
    )

    return embedding.numpy()


# =====================================
# CREATE VOICE PROFILE
# =====================================

def enroll_voice(model):

    print("\nStarting voice enrollment...")

    sample_paths = [
        os.path.join(SAMPLES_DIR, "sample_1.wav"),
        os.path.join(SAMPLES_DIR, "sample_2.wav"),
        os.path.join(SAMPLES_DIR, "sample_3.wav")
    ]

    embeddings = []

    for index, path in enumerate(sample_paths, start=1):

        if not os.path.isfile(path):

            raise FileNotFoundError(
                f"Missing enrollment recording: {path}"
            )

        print(f"Processing voice sample {index}...")

        embedding = extract_embedding(
            model,
            path
        )

        embeddings.append(embedding)

    # Average the three speaker embeddings.
    average_embedding = np.mean(
        embeddings,
        axis=0
    )

    # Normalize the final voice profile.
    average_embedding = average_embedding / (
        np.linalg.norm(average_embedding) + 1e-10
    )

    np.save(
        TEMPLATE_FILE,
        average_embedding
    )

    print("\nVoice profile created successfully!")

    print("Saved to:", TEMPLATE_FILE)

    return average_embedding


# =====================================
# VERIFY VOICE
# =====================================

def verify_voice(model, audio_path):

    # Load the saved voice template
    if not os.path.exists(TEMPLATE_FILE):
        raise FileNotFoundError("Voice template not found. Enroll your voice first.")

    template = np.load(TEMPLATE_FILE)

    # Extract embedding from the new recording
    embedding = extract_embedding(model, audio_path)

    # Calculate cosine similarity
    similarity = float(np.dot(template, embedding))

    similarity = np.clip(similarity, -1.0, 1.0)

    # Convert to percentage for display
    similarity_percentage = similarity * 100

    print("Voice similarity:", similarity_percentage)

    return similarity_percentage

# =====================================
# MAIN TEST
# =====================================

if __name__ == "__main__":

    model = load_voice_model()

    enroll_voice(model)