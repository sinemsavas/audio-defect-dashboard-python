# this code is for listening to the detected crackles in the dataset_results.json file for validation and analysis purposes. It allows the user to hear the audio segments around the detected events (pop, click, crackle) and provides a simple interface to navigate through them.
import librosa
import sounddevice as sd
import json

with open("dataset_results.json", "r") as f:
    data = json.load(f)

for item in data:
    file_path = item["path"]

    if item["crackle_count"] > 0:
        audio, sr = librosa.load(file_path, sr=None)

        for t in item["crackle_times"]:
            print("\nFile:", file_path)
            print("Time:", t)

            start = int((t - 0.3) * sr)
            end = int((t + 0.3) * sr)

            start = max(0, start)
            end = min(len(audio), end)

            segment = audio[start:end] * 3

            print("Playing event ...")
            sd.play(segment, sr)
            sd.wait()

            input("Press Enter for next event...")