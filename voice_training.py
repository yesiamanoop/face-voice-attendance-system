import os
import pickle
import numpy as np
from sklearn.mixture import GaussianMixture
from scipy.io.wavfile import read
from feature_extraction import extract_features  # your MFCC extractor
# In both voice_training.py and recognition.py
import sklearn
print(f"Scikit-learn version: {sklearn.__version__}")
def train_voice_models():
    source = "./voice_samples/"         # Path to training audio files (e.g., one folder per user)
    dest = "./gmm_models/"              # Folder to save the models

    # Create directories if they don't exist
    os.makedirs(source, exist_ok=True)
    os.makedirs(dest, exist_ok=True)

    # Check if there are any users to process
    users = os.listdir(source)
    if not users:
        print(f"No user directories found in {source}")
        print("Please create user directories with .wav files in the voice_samples folder")
        return

    for user in users:
        user_path = os.path.join(source, user)

        # Skip if not a directory
        if not os.path.isdir(user_path):
            continue

        print(f"Training model for: {user}")
        features = np.asarray(())

        # Get all WAV files
        files = [f for f in os.listdir(user_path) if f.endswith(".wav")]

        if not files:
            print(f"No .wav files found for user {user}, skipping")
            continue

        print(f"Processing {len(files)} audio files...")

        # Process each file
        for file in files:
            try:
                file_path = os.path.join(user_path, file)
                sr, audio = read(file_path)
                vector = extract_features(audio, sr)

                if features.size == 0:
                    features = vector
                else:
                    features = np.vstack((features, vector))

                print(f"  Processed: {file}")

            except Exception as e:
                print(f"  Error processing {file}: {str(e)}")

        if features.size == 0:
            print(f"No features extracted for {user}, skipping model creation")
            continue

        try:
            # Train new GaussianMixture model
            gmm = GaussianMixture(n_components=16, covariance_type='diag', n_init=3)
            gmm.fit(features)

            # Save model
            model_filename = os.path.join(dest, user + ".gmm")
            with open(model_filename, 'wb') as f:
                pickle.dump(gmm, f)
            print(f"Model saved for {user} at {model_filename}")

        except Exception as e:
            print(f"Error training model for {user}: {str(e)}")

if __name__ == "__main__":
    print("Starting voice model training...")
    train_voice_models()
    print("Training completed.")