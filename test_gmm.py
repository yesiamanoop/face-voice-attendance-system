# test_gmm.py
import pickle
from sklearn.mixture import GaussianMixture
import numpy as np

# Training
X = np.random.rand(100, 10)
gmm = GaussianMixture(n_components=2, random_state=42)
gmm.fit(X)

with open("test.gmm", "wb") as f:
    pickle.dump(gmm, f)
print("GMM model saved.")

# Loading
with open("test.gmm", "rb") as f:
    loaded_gmm = pickle.load(f)
print("GMM model loaded successfully.")