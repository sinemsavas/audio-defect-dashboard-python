import json
import os
import random
import shutil

import librosa
import numpy as np
import soundfile as sf


INPUT_FOLDER = "IRMAS_subset"
OUTPUT_ROOT = "generated_dataset"
OUTPUT_CLEAN = os.path.join(OUTPUT_ROOT, "clean")
OUTPUT_DEFECTIVE = os.path.join(OUTPUT_ROOT, "defective")
LABELS_FILE = "labels.json"
METADATA_FILE = "defect_metadata.json"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def reset_output_folders():
    if os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)

    os.makedirs(OUTPUT_CLEAN, exist_ok=True)
    os.makedirs(OUTPUT_DEFECTIVE, exist_ok=True)

    for f in [LABELS_FILE, METADATA_FILE]:
        if os.path.exists(f):
            os.remove(f)


def normalize_audio(audio, target_peak=0.95):
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * target_peak
    return np.clip(audio, -1.0, 1.0)


def rms(x):
    return np.sqrt(np.mean(np.square(x)) + 1e-12)


def match_rms(reference, signal, max_gain=1.2, min_gain=0.85):
    ref_rms = rms(reference)
    sig_rms = rms(signal)
    if sig_rms < 1e-10:
        return signal
    gain = ref_rms / sig_rms
    gain = np.clip(gain, min_gain, max_gain)
    return signal * gain


def soft_clip(x, drive=1.2):
    return np.tanh(drive * x) / np.tanh(drive)


def add_clicks(audio, sr, num_clicks=20, strength_range=(0.7, 1.0), width_range=(1, 8)):
    y = audio.copy()
    n = len(y)
    positions = []

    for _ in range(num_clicks):
        width = random.randint(*width_range)
        if n <= width + 1:
            continue

        pos = random.randint(0, n - width - 1)
        strength = random.uniform(*strength_range)
        sign = random.choice([-1, 1])

        impulse = np.linspace(strength, strength * 0.1, width) * sign
        y[pos:pos + width] += impulse
        positions.append(pos / sr)

    return np.clip(y, -1.0, 1.0), positions


def add_pops(audio, sr, num_pops=6, strength_range=(0.3, 0.8), dur_ms_range=(8, 30)):
    y = audio.copy()
    n = len(y)
    positions = []

    for _ in range(num_pops):
        dur_ms = random.randint(*dur_ms_range)
        width = int(sr * dur_ms / 1000)

        if width < 10 or n <= width + 1:
            continue

        pos = random.randint(0, n - width - 1)
        strength = random.uniform(*strength_range)
        sign = random.choice([-1, 1])

        t = np.linspace(0, np.pi, width)
        pulse = np.sin(t) * strength * sign

        y[pos:pos + width] += pulse
        positions.append(pos / sr)

    return np.clip(y, -1.0, 1.0), positions


def add_crackle(audio, sr, bursts=60, burst_len_range=(10, 80), intensity_range=(0.04, 0.14)):
    y = audio.copy()
    n = len(y)
    positions = []

    for _ in range(bursts):
        burst_len = random.randint(*burst_len_range)
        if n <= burst_len + 1:
            continue

        pos = random.randint(0, n - burst_len - 1)
        intensity = random.uniform(*intensity_range)

        noise = np.random.normal(0, intensity, burst_len)
        mask = np.random.choice([0, 1], size=burst_len, p=[0.45, 0.55])
        noise = noise * mask

        y[pos:pos + burst_len] += noise
        positions.append(pos / sr)

    return np.clip(y, -1.0, 1.0), positions


def add_dropout(audio, sr, num_dropouts=3, dur_ms_range=(20, 120), attenuation_range=(0.0, 0.25)):
    y = audio.copy()
    n = len(y)
    positions = []

    for _ in range(num_dropouts):
        dur_ms = random.randint(*dur_ms_range)
        width = int(sr * dur_ms / 1000)

        if width < 10 or n <= width + 1:
            continue

        pos = random.randint(0, n - width - 1)
        attenuation = random.uniform(*attenuation_range)

        y[pos:pos + width] *= attenuation
        positions.append(pos / sr)

    return np.clip(y, -1.0, 1.0), positions


def add_hiss(audio, intensity=0.004):
    y = audio.copy()
    hiss = np.random.normal(0, intensity, len(y))
    y += hiss
    return np.clip(y, -1.0, 1.0)


def create_defective_version(audio, sr):
    clean_ref = normalize_audio(audio)
    y = clean_ref.copy()

    metadata = {}

    y, click_pos = add_clicks(
    y, sr,
    num_clicks=random.randint(45, 90),
    strength_range=(0.85, 1.0),
    width_range=(1, 10)
)

    y, pop_pos = add_pops(
        y, sr,
        num_pops=random.randint(10, 22),
        strength_range=(0.45, 0.95),
        dur_ms_range=(10, 40)
    )

    y, crackle_pos = add_crackle(
        y, sr,
        bursts=random.randint(160, 300),
        burst_len_range=(8, 90),
        intensity_range=(0.06, 0.20)
    )

    y, dropout_pos = add_dropout(
        y, sr,
        num_dropouts=random.randint(3, 7),
        dur_ms_range=(20, 140),
        attenuation_range=(0.0, 0.15)
    )

    y = add_hiss(y, intensity=random.uniform(0.003, 0.007))

    # Keep defects clearly audible / measurable for threshold-based detection.
    # Do not strongly compress transients.
    y = np.clip(y, -1.0, 1.0)

    metadata["num_clicks"] = len(click_pos)
    metadata["num_pops"] = len(pop_pos)
    metadata["num_crackle_bursts"] = len(crackle_pos)
    metadata["num_dropouts"] = len(dropout_pos)

    return y, metadata


def main():
    reset_output_folders()

    labels = []
    metadata_all = []
    files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(".wav")]
    files.sort()

    if not files:
        print(f"No .wav files found in {INPUT_FOLDER}")
        return

    for file_name in files:
        input_path = os.path.join(INPUT_FOLDER, file_name)

        audio, sr = librosa.load(input_path, sr=None, mono=True)
        clean_audio = normalize_audio(audio)

        clean_name = f"clean_{file_name}"
        clean_path = os.path.join(OUTPUT_CLEAN, clean_name)
        sf.write(clean_path, clean_audio, sr)

        labels.append({"file": clean_path, "label": "clean"})

        defective_audio, defect_meta = create_defective_version(audio, sr)
        defective_name = f"defective_{file_name}"
        defective_path = os.path.join(OUTPUT_DEFECTIVE, defective_name)
        sf.write(defective_path, defective_audio, sr)

        labels.append({"file": defective_path, "label": "scratched"})

        metadata_all.append({
            "source_file": file_name,
            "defective_file": defective_path,
            **defect_meta
        })

        print(f"Processed: {file_name}")

    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=4)

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata_all, f, indent=4)

    print(f"\nDone. Labels saved to {LABELS_FILE}")
    print(f"Metadata saved to {METADATA_FILE}")
    print(f"Clean files: {len(files)}")
    print(f"Defective files: {len(files)}")
    print(f"Total labeled files: {len(labels)}")


if __name__ == "__main__":
    main()