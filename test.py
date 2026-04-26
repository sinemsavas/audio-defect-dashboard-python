#pip install librosa

import librosa
import os
import numpy as np
import json
from scipy.signal import butter, filtfilt

# -----------------------
# High-Pass Filter for Vinyl
# -----------------------
def high_pass_filter(audio, sr, cutoff=20.0, order=4):
    """Removes low-frequency rumble typical of vinyl."""
    nyq = 0.5 * sr
    norm_cutoff = cutoff / nyq
    b, a = butter(order, norm_cutoff, btype='high', analog=False)
    return filtfilt(b, a, audio)

# ------------
# File Loading
# ------------
def load_file(percorso_file, apply_filter=True, target_sr=None):
    if not os.path.isfile(percorso_file):
        raise Exception(f"File not found: {percorso_file}")
    audio, sr = librosa.load(percorso_file, sr=target_sr, mono=True)
    print(f"Loaded: {os.path.basename(percorso_file)} @ {sr} Hz, duration {len(audio)/sr:.2f}s")
    if apply_filter:
        audio = high_pass_filter(audio, sr)
        print("High-pass filter applied (20 Hz cutoff)")
    return audio, sr

# -------------------
# Click/Pop/Crackle Detection
# -------------------
def detect_issue(audio, sample_rate, hop_length=256, window_ms=30, percent=95):
    """Detects rapid transients classifying them as click, pop or crackle."""
    rms = librosa.feature.rms(y=audio, hop_length=hop_length)[0]
    diff_rms = np.diff(rms)
    # dynamic threshold based on percentile and deviation
    threshold = np.percentile(diff_rms, percent) + np.std(diff_rms)*0.5
    indices = np.where(diff_rms > threshold)[0] + 1
    w = int(window_ms/1000 * sample_rate)
    events = []
    median_rms = np.median(rms)
    for idx in indices:
        center = idx * hop_length
        start = max(center - w//2, 0)
        end = min(center + w//2, len(audio))
        seg = audio[start:end]
        if len(seg) < 10:
            continue
        cent = np.mean(librosa.feature.spectral_centroid(y=seg, sr=sample_rate))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=seg))
        seg_r = np.mean(librosa.feature.rms(y=seg))
        # classification adapted for vinyl
        if cent > 3500 and zcr > 0.25:
            t = 'click'
        elif cent < 1500 and seg_r > median_rms * 1.5:
            t = 'pop'
        else:
            t = 'crackle'
        events.append({'time': center/sample_rate, 'type': t, 'centroid': cent, 'zcr': zcr, 'rms': seg_r})
    return events

# ------------------------
# Frequency Exit Detection
# ------------------------
def detect_frequency_exit(audio, sample_rate, target_freq, tolerance, hop_length=256,
                           fmin=librosa.note_to_hz('E2'), fmax=librosa.note_to_hz('A6')):
    f0, voiced_flag, _ = librosa.pyin(audio, fmin=fmin, fmax=fmax, sr=sample_rate, hop_length=hop_length)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sample_rate, hop_length=hop_length)
    in_range = np.array([not np.isnan(p) and abs(p-target_freq)<=tolerance for p in f0])
    intervals, start = [], None
    for flag, t in zip(in_range, times):
        if not flag and start is None:
            start = t
        elif flag and start is not None:
            intervals.append((start, t))
            start = None
    if start is not None:
        intervals.append((start, times[-1]))
    return intervals

# ------------------
# Main & JSON Output
# ------------------
if __name__ == '__main__':
    percorso = input("Enter audio file path: ")
    audio, sr = load_file(percorso)
    try:
        with open('info.json', 'r') as f:
            data = json.load(f)
            print("JSON file loaded:", data)
    except FileNotFoundError:
        print("No JSON found, creating a new one.")
        data = {k: None for k in [
            'name','cycles','length','pop_count','pop_info','click_count',
            'click_info','crackle_count','crackle_info',
            'frequency_exit_1','frequency_exit_count_1',
            'frequency_exit_2','frequency_exit_count_2',
            'issue_valide_check','frequency_exit_check','total_audio_check'
        ]}
        data.update({'cycles': 0, 'pop_info': [], 'click_info': [], 'crackle_info': []})
    data['name'] = percorso
    if data.get('cycles',0) >= 3:
        raise Exception("Too many cycles: file considered corrupted")
    if data.get('total_audio_check'):
        raise Exception("File already validated")

    # transient analysis
    events = detect_issue(audio, sr)
    # frequency analysis
    intervals1 = detect_frequency_exit(audio, sr, sr, 100.0)

    # populate JSON structure
    data.update({
        'length': len(audio)/sr,
        'cycles': data.get('cycles',0)+1,
        'pop_count': len([e for e in events if e['type']=='pop']),
        'click_count': len([e for e in events if e['type']=='click']),
        'crackle_count': len([e for e in events if e['type']=='crackle']),
        'pop_info': [e for e in events if e['type']=='pop'],
        'click_info': [e for e in events if e['type']=='click'],
        'crackle_info': [e for e in events if e['type']=='crackle'],
        'frequency_exit_1': intervals1,
        'frequency_exit_count_1': len(intervals1),
        'issue_valide_check': len(events) < (len(audio)/sr)/5,
        'frequency_exit_check': len(intervals1) < (len(audio)/sr)/5,
        'total_audio_check': (len(events) < (len(audio)/sr)/5) and (len(intervals1) < (len(audio)/sr)/5)
    })

    with open('info.json','w') as f:
        json.dump(data, f, indent=4, default=lambda x: float(x) if isinstance(x,np.floating) else x)
    print("Analysis completed, JSON updated.")