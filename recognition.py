import os
import time
import wave
import pickle
import numpy as np
import cv2
import pyaudio
from scipy.io.wavfile import read
from sklearn.mixture import GaussianMixture
from feature_extraction import extract_features
from fr_utils import img_to_encoding

def recognize():
    # Voice Authentication Setup
    FORMAT = pyaudio.paInt16
    CHANNELS = 2
    RATE = 44100
    CHUNK = 1024
    RECORD_SECONDS = 3
    FILENAME = "./test.wav"

    audio = pyaudio.PyAudio()

    print("Recording...")
    stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                        input=True, frames_per_buffer=CHUNK)
    frames = []

    for _ in range(int(RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK)
        frames.append(data)

    print("Finished recording")
    stream.stop_stream()
    stream.close()
    audio.terminate()

    waveFile = wave.open(FILENAME, 'wb')
    waveFile.setnchannels(CHANNELS)
    waveFile.setsampwidth(audio.get_sample_size(FORMAT))
    waveFile.setframerate(RATE)
    waveFile.writeframes(b''.join(frames))
    waveFile.close()

    # Load GMM Models
    modelpath = "./gmm_models/"
    gmm_files = [os.path.join(modelpath, f) for f in os.listdir(modelpath) if f.endswith('.gmm')]

    models = []
    speakers = []

    for fname in gmm_files:
        try:
            with open(fname, 'rb') as f:
                model = pickle.load(f)
            models.append(model)
            speakers.append(os.path.basename(fname).split(".gmm")[0])
        except ModuleNotFoundError as e:
            print(f"⚠️ Skipping corrupted model '{fname}': {e}")
        except Exception as e:
            print(f"❌ Failed to load model '{fname}': {e}")

    if not models:
        print("❌ No valid user models found in ./gmm_models/")
        return

    # Voice Prediction
    sr, audio_data = read(FILENAME)
    vector = extract_features(audio_data, sr)

    log_likelihood = np.zeros(len(models))
    for i, gmm in enumerate(models):
        log_likelihood[i] = gmm.score(vector).sum()

    pred = np.argmax(log_likelihood)
    identity = speakers[pred]

    print("Voice recognized as:", identity)

    # Face Recognition
    print("Keep your face in front of the camera...")
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)

    face_cascade = cv2.CascadeClassifier('./haarcascades/haarcascade_frontalface_default.xml')
    with open('face_database/embeddings.pickle', 'rb') as f:
        database = pickle.load(f)

    time.sleep(1.0)
    start_time = time.time()
    recognized = False
    name = 'unknown'
    min_dist = 100
    faces = []

    while True:
        curr_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 1:
            (x, y, w, h) = faces[0]
            roi = frame[y-10:y+h+10, x-10:x+w+10]
            if roi.shape[0] < 20 or roi.shape[1] < 20:
                continue

            img = cv2.resize(roi, (96, 96))
            encoding = img_to_encoding(img)

            for known_name in database:
                dist = np.linalg.norm(database[known_name] - encoding)
                if dist < min_dist:
                    min_dist = dist
                    name = known_name

            if min_dist < 0.4 and name == identity:
                print("✅ Face recognized. Door Unlocked! Welcome", name)
                recognized = True
                break

        if curr_time - start_time >= 3:
            break

        cv2.imshow('Face Authentication', frame)
        cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()

    # Final decision messages
    if not recognized:
        if len(faces) == 0:
            print("❌ No face detected. Try again.")
        elif len(faces) > 1:
            print("❌ More than one face detected. Try again.")
        elif min_dist > 0.5 or name != identity:
            print("❌ Face mismatch or did not match voice identity.")

if __name__ == '__main__':
    recognize()
