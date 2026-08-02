import cv2
import numpy as np

def img_to_encoding(img):
    """
    Function to convert an image to a face encoding using OpenCV's Local Binary Patterns
    This is a simpler alternative that doesn't require downloading an external model
    
    Arguments:
    img -- face image (3D numpy array) with shape (height, width, channels)
    
    Returns:
    embedding -- encoding vector
    """
    # Convert to grayscale
    if len(img.shape) == 3 and img.shape[2] > 1:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
        
    # Ensure consistent size
    gray = cv2.resize(gray, (100, 100))
    
    # Use HOG (Histogram of Oriented Gradients) for face features
    win_size = (64, 64)
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size = (8, 8)
    nbins = 9
    
    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    features = hog.compute(gray)
    
    # Normalize the features
    features = features.flatten()
    features = features / (np.linalg.norm(features) + 1e-10)
    
    return features

def compare_faces(encoding1, encoding2, tolerance=0.6):
    """
    Compare two face encodings
    Returns True if the faces are likely the same person, False otherwise
    
    Arguments:
    encoding1 -- first face encoding
    encoding2 -- second face encoding
    tolerance -- threshold for considering faces as matching (lower = stricter)
    
    Returns:
    match -- boolean indicating if the faces match
    """
    distance = np.linalg.norm(encoding1 - encoding2)
    return distance < tolerance