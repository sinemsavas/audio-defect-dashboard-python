# pip install librosa reportlab
# python -m pip install reportlab
# to run -> python main.py

from datetime import datetime #for timestamping the email report
from email import encoders #for email attachment encoding
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import json
import os
import smtplib
import librosa
import numpy as np
from reportlab.lib.styles import getSampleStyleSheet #for PDF report generation
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer #for PDF report generation
from scipy.signal import medfilt 


# ⚠️ USER CONFIGURATION REQUIRED:
# Replace this email and password with your own credentials before using the system.
# Use a Gmail App Password instead of your real password.
def send_alert_email(subject, body, to_email, attachment_path=None):
    from_email = "example@gmail.com" #sender email address
    app_password = "abcs adsds dsk oith" # Replace with your app password (generate one in your email account settings)

    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email

    msg.attach(MIMEText(body, "plain"))

    if attachment_path and os.path.exists(attachment_path):
        with open(attachment_path, "rb") as f:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(f.read())

        encoders.encode_base64(part)
        part.add_header(
            "Content-Disposition",
            f"attachment; filename={os.path.basename(attachment_path)}",
        )
        msg.attach(part)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(from_email, app_password)
            server.send_message(msg)
        print(f"Summary email sent to {to_email}")
    except Exception as e:
        print("Failed to send email:", e)


def create_pdf_report(file_path, data):
    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Audio Defect Detection Report", styles["Title"]))
    elements.append(Spacer(1, 12))

    for item in data:
        elements.append(Paragraph(f"<b>File:</b> {item['file']}", styles["Normal"]))
        elements.append(Paragraph(f"Path: {item['path']}", styles["Normal"]))
        elements.append(Paragraph(f"Length: {item['length']:.2f} sec", styles["Normal"]))
        elements.append(
            Paragraph(
                f"Pop: {item['pop_count']} | Click: {item['click_count']} | Crackle: {item['crackle_count']}",
                styles["Normal"],
            )
        )
        elements.append(
            Paragraph(
                f"Extra Pop: {item['pop_count_extra']} | Extra Click: {item['click_count_extra']} | Extra Crackle: {item['crackle_count_extra']}",
                styles["Normal"],
            )
        )
        elements.append(
            Paragraph(
                f"Frequency Exit Count: {item['frequency_exit_count_1']} / {item['frequency_exit_count_2']}",
                styles["Normal"],
            )
        )
        elements.append(Spacer(1, 10))

    doc.build(elements)


def load_file(percorso_file):
    if not os.path.isfile(percorso_file):
        raise Exception("File not found")
    try:
        audio, sample_rate = librosa.load(percorso_file, sr=None)
        print("Audio file loaded successfully!")
        print(f"Sample Rate: {sample_rate} Hz")
        durata = len(audio) / sample_rate
        print(f"Duration: {durata:.2f} seconds")
        return audio, sample_rate
    except Exception as e:
        raise Exception(f"Error loading audio file: {e}")


def detect_issue(audio, sample_rate):
    hop_length = 512
    rms = librosa.feature.rms(y=audio, hop_length=hop_length, frame_length=1024)[0]
    diff_rms = np.abs(np.diff(rms))

    if len(diff_rms) < 2:
        print("Warning: not enough frames for RMS analysis.")
        return []

    rms_std_factor = 1.0
    mean_diff = np.mean(diff_rms)
    std_diff = np.std(diff_rms)
    threshold = mean_diff + rms_std_factor * std_diff
    event_indices = np.where(diff_rms > threshold)[0] + 1

    events = []
    window_duration_sec = 0.02
    window_size = int(window_duration_sec * sample_rate)
    median_rms = np.median(rms)

    for idx in event_indices:
        center_sample = idx * hop_length
        start = max(center_sample - window_size // 2, 0)
        end = min(center_sample + window_size // 2, len(audio))
        segment = audio[start:end]

        if len(segment) < 10:
            continue

        centroid = np.mean(librosa.feature.spectral_centroid(y=segment, sr=sample_rate))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=segment))
        segment_rms = np.mean(librosa.feature.rms(y=segment))

        if centroid > 3000 and zcr > 0.12:
            event_type = "click"
        elif centroid < 1200 and segment_rms > median_rms * 1.4:
            event_type = "pop"
        else:
            event_type = "crackle"

        events.append({
            "time": center_sample / sample_rate,
            "centroid": float(centroid),
            "zcr": float(zcr),
            "rms": float(segment_rms),
            "type": event_type
        })

    return events


def detect_extra_issue(audio, sample_rate):
    hop_length = 256
    rms = librosa.feature.rms(y=audio, hop_length=hop_length, frame_length=1024)[0]
    diff_rms = np.abs(np.diff(rms))

    if len(diff_rms) < 2:
        print("Warning: not enough frames for RMS analysis.")
        return []

    threshold = np.mean(diff_rms) + 0.8 * np.std(diff_rms)
    event_indices = np.where(diff_rms > threshold)[0] + 1

    events = []
    window_duration_sec = 0.015
    window_size = int(window_duration_sec * sample_rate)
    median_rms = np.median(rms)

    for idx in event_indices:
        center_sample = idx * hop_length
        start = max(center_sample - window_size // 2, 0)
        end = min(center_sample + window_size // 2, len(audio))
        segment = audio[start:end]

        if len(segment) < 10:
            continue

        centroid = np.mean(librosa.feature.spectral_centroid(y=segment, sr=sample_rate))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=segment))
        segment_rms = np.mean(librosa.feature.rms(y=segment))

        if centroid > 2800 and zcr > 0.10:
            event_type = "click"
        elif centroid < 1200 and segment_rms > median_rms * 1.3:
            event_type = "pop"
        else:
            event_type = "crackle"

        events.append({
            "time": center_sample / sample_rate,
            "centroid": float(centroid),
            "zcr": float(zcr),
            "rms": float(segment_rms),
            "type": event_type
        })

    return events


def detect_frequency_exit(
    audio,
    sample_rate,
    target_freq=None,
    tol_pct=0.02,
    fmin=None,
    fmax=None,
    hop_length=2048,
    voiced_prob_thresh=0.8,
    median_kernel=5,
):
    if fmin is None:
        fmin = librosa.note_to_hz("G2")
    if fmax is None:
        fmax = librosa.note_to_hz("A6")

    y_harmonic, _ = librosa.effects.hpss(audio)

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic, fmin=fmin, fmax=fmax, sr=sample_rate, hop_length=hop_length
    )

    voiced_mask = voiced_probs >= voiced_prob_thresh
    f0_clean = np.where(voiced_mask, f0, np.nan)

    if np.all(np.isnan(f0_clean)):
        print("Warning: no voiced frames detected for pitch calculation.")
        return []

    median_f0 = np.nanmedian(f0_clean)
    if target_freq is None:
        target_freq = median_f0

    f0_filled = np.where(np.isnan(f0_clean), median_f0, f0_clean)
    f0_smooth = medfilt(f0_filled, kernel_size=median_kernel)

    tolerance = target_freq * tol_pct
    times = librosa.frames_to_time(np.arange(len(f0_smooth)), sr=sample_rate, hop_length=hop_length)
    in_range = np.abs(f0_smooth - target_freq) <= tolerance

    intervals = []
    current_start = None
    for t, flag in zip(times, in_range):
        if not flag and current_start is None:
            current_start = t
        elif flag and current_start is not None:
            intervals.append((current_start, t))
            current_start = None
    if current_start is not None:
        intervals.append((current_start, times[-1]))

    return intervals


def detect_frequency_exit_extra(
    audio,
    sample_rate,
    target_freq=None,
    tol_pct=0.02,
    fmin=None,
    fmax=None,
    hop_length=1024,
    voiced_prob_thresh=0.8,
    median_kernel=5,
):
    if fmin is None:
        fmin = librosa.note_to_hz("G2")
    if fmax is None:
        fmax = librosa.note_to_hz("A6")

    y_harmonic, _ = librosa.effects.hpss(audio)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_harmonic, fmin=fmin, fmax=fmax, sr=sample_rate, hop_length=hop_length
    )

    voiced_mask = voiced_probs >= voiced_prob_thresh
    f0_clean = np.where(voiced_mask, f0, np.nan)

    if np.all(np.isnan(f0_clean)):
        print("Warning: no voiced frames detected for pitch calculation (extra version).")
        return []

    median_f0 = np.nanmedian(f0_clean)
    if target_freq is None:
        target_freq = median_f0

    f0_filled = np.where(np.isnan(f0_clean), median_f0, f0_clean)
    f0_smooth = medfilt(f0_filled, kernel_size=median_kernel)

    tolerance = target_freq * tol_pct
    times = librosa.frames_to_time(np.arange(len(f0_smooth)), sr=sample_rate, hop_length=hop_length)
    in_range = np.abs(f0_smooth - target_freq) <= tolerance

    intervals = []
    current_start = None
    for t, flag in zip(times, in_range):
        if not flag and current_start is None:
            current_start = t
        elif flag and current_start is not None:
            intervals.append((current_start, t))
            current_start = None
    if current_start is not None:
        intervals.append((current_start, times[-1]))

    return intervals


if __name__ == "__main__":
    MODE = "dataset"  # "dataset" or "single"

    if MODE == "dataset":
        base_path = "DATA"   # old dataset folder
        results = []
        scratched_files_for_email = []

        def split_events(events):
            pop, click, crackle = [], [], []
            for e in events:
                if e["type"] == "pop":
                    pop.append(e)
                elif e["type"] == "click":
                    click.append(e)
                else:
                    crackle.append(e)
            return pop, click, crackle

        for root, dirs, files in os.walk(base_path):
            for file in files:
                if file.endswith(".wav"):
                    path = os.path.join(root, file)
                    audio, sr = load_file(path)
                    length = len(audio) / sr

                    vector_issue = detect_issue(audio, sr)
                    vector_issue_extra = detect_extra_issue(audio, sr)

                    pop, click, crackle = split_events(vector_issue)
                    pop_ex, click_ex, crackle_ex = split_events(vector_issue_extra)

                    intervals_1 = detect_frequency_exit(
                        audio, sr, tol_pct=0.01, hop_length=2048, voiced_prob_thresh=0.9, median_kernel=7
                    )
                    intervals_2 = detect_frequency_exit_extra(
                        audio, sr, tol_pct=0.01, hop_length=1024, voiced_prob_thresh=0.9, median_kernel=7
                    )

                    # old threshold logic
                    check_artefact = (
                        len(pop) + len(click) + len(crackle) < (length / 4)
                        and len(pop_ex) + len(click_ex) + len(crackle_ex) < ((length / 4) * 1.1)
                    )

                    check_frequency = (
                        len(intervals_1) < (length / 12)
                        and len(intervals_2) < (length / 12)
                    )

                    total_check = check_artefact and check_frequency
                    prediction = "clean" if total_check else "scratched"

                    if prediction == "scratched":
                        scratched_files_for_email.append({
                            "file": file,
                            "path": path,
                            "length": length,
                            "pop_count": len(pop),
                            "click_count": len(click),
                            "crackle_count": len(crackle),
                            "pop_count_extra": len(pop_ex),
                            "click_count_extra": len(click_ex),
                            "crackle_count_extra": len(crackle_ex),
                            "frequency_exit_count_1": len(intervals_1),
                            "frequency_exit_count_2": len(intervals_2),
                        })

                    label = "unknown"
                    if "scratched" in root.lower():
                        label = "scratched"
                    elif "clean" in root.lower():
                        label = "clean"

                    results.append({
                        "file": file,
                        "path": path,
                        "length": length,
                        "pop_count": len(pop),
                        "click_count": len(click),
                        "crackle_count": len(crackle),
                        "pop_times": [e["time"] for e in pop],
                        "click_times": [e["time"] for e in click],
                        "crackle_times": [e["time"] for e in crackle],
                        "pop_count_extra": len(pop_ex),
                        "click_count_extra": len(click_ex),
                        "crackle_count_extra": len(crackle_ex),
                        "frequency_exit_count_1": len(intervals_1),
                        "frequency_exit_count_2": len(intervals_2),
                        "artefact_valide_check": check_artefact,
                        "frequency_exit_check": check_frequency,
                        "total_audio_check": total_check,
                        "prediction": prediction,
                        "label": label,
                    })

                    print(file, "→", prediction, "| events:", len(pop) + len(click) + len(crackle))

        if scratched_files_for_email:
            pdf_path = "audio_defect_report.pdf"
            create_pdf_report(pdf_path, scratched_files_for_email)
            print(f"PDF report created: {pdf_path}")
            print("Email not sent automatically. Open the dashboard and use the Email Report button to send it.")

        with open("dataset_results.json", "w") as f:
            json.dump(results, f, indent=4)

        print("Dataset JSON created!")

    elif MODE == "single":
        percorso = "C:/Users/ssine/Desktop/internship/SINEM/Audio per test/test_audio_1.mp3"
        audio, sample_rate = load_file(percorso)

        try:
            with open("info.json", "r") as file:
                data = json.load(file)
                print("JSON file found and loaded:", data)
                if data.get("name") != percorso:
                    data["cycles"] = 0
        except FileNotFoundError:
            print("JSON file not found.")
            data = {
                "name": "default",
                "cycles": 0,
                "length": len(audio) / sample_rate,
                "pop_count": 0,
                "pop_info": [],
                "click_count": 0,
                "click_info": [],
                "crackle_count": 0,
                "crackle_info": [],
                "pop_count_extra": 0,
                "pop_info_extra": [],
                "click_count_extra": 0,
                "click_info_extra": [],
                "crackle_count_extra": 0,
                "crackle_info_extra": [],
                "frequency_exit_1": [],
                "frequency_exit_count_1": 0,
                "frequency_exit_2": [],
                "frequency_exit_count_2": 0,
                "artefact_valide_check": False,
                "frequency_exit_check": False,
                "total_audio_check": False,
            }

        length = len(audio) / sample_rate
        data["name"] = percorso

        if data["cycles"] >= 3:
            raise Exception("Maximum number of cycles exceeded. File may be corrupted.")

        if data.get("total_audio_check") is True:
            raise Exception("File is valid. No verification needed.")

        vector_issue = detect_issue(audio, sample_rate)
        vector_issue_extra = detect_extra_issue(audio, sample_rate)

        vector_pop, vector_click, vector_crackle = [[]], [[]], [[]]
        for issue in vector_issue:
            if issue["type"] == "pop":
                vector_pop[0].append(issue)
            elif issue["type"] == "click":
                vector_click[0].append(issue)
            else:
                vector_crackle[0].append(issue)

        vector_pop_extra, vector_click_extra, vector_crackle_extra = [[]], [[]], [[]]
        for issue in vector_issue_extra:
            if issue["type"] == "pop":
                vector_pop_extra[0].append(issue)
            elif issue["type"] == "click":
                vector_click_extra[0].append(issue)
            else:
                vector_crackle_extra[0].append(issue)

        check_artefact = (
            len(vector_pop[0]) + len(vector_click[0]) + len(vector_crackle[0]) < (length / 4)
            and len(vector_pop_extra[0]) + len(vector_click_extra[0]) + len(vector_crackle_extra[0]) < ((length / 4) * 1.1)
        )

        intervals_1 = detect_frequency_exit(
            audio, sample_rate, tol_pct=0.01, hop_length=2048, voiced_prob_thresh=0.9, median_kernel=7
        )
        intervals_2 = detect_frequency_exit_extra(
            audio, sample_rate, tol_pct=0.01, hop_length=1024, voiced_prob_thresh=0.9, median_kernel=7
        )

        check_frequency = len(intervals_1) < (length / 12) and len(intervals_2) < (length / 12)

        data.update({
            "frequency_exit_1": intervals_1,
            "frequency_exit_count_1": len(intervals_1),
            "frequency_exit_2": intervals_2,
            "frequency_exit_count_2": len(intervals_2),
            "pop_count": len(vector_pop[0]),
            "pop_info": vector_pop,
            "pop_count_extra": len(vector_pop_extra[0]),
            "pop_info_extra": vector_pop_extra,
            "click_count": len(vector_click[0]),
            "click_info": vector_click,
            "click_count_extra": len(vector_click_extra[0]),
            "click_info_extra": vector_click_extra,
            "crackle_count": len(vector_crackle[0]),
            "crackle_info": vector_crackle,
            "crackle_count_extra": len(vector_crackle_extra[0]),
            "crackle_info_extra": vector_crackle_extra,
            "artefact_valide_check": check_artefact,
            "frequency_exit_check": check_frequency,
            "total_audio_check": check_frequency and check_artefact,
        })

        data["cycles"] += 1

        with open("info.json", "w") as file:
            json.dump(
                data,
                file,
                indent=4,
                default=lambda x: float(x) if isinstance(x, np.floating) else x,
            )

        print("JSON file created/updated successfully")
