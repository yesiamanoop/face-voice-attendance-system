from sklearn import preprocessing
import numpy as np
from scipy.fftpack import dct
import python_speech_features as sf

def calculate_delta(array):
    """Calculate and returns the delta of given feature vector matrix"""
    rows, cols = array.shape
    deltas = np.zeros((rows, cols))
    N = 2
    for i in range(rows):
        index = []
        j = 1
        while j <= N:
            if i-j < 0:
                first = 0
            else:
                first = i-j
            if i+j > rows-1:
                second = rows-1
            else:
                second = i+j
            index.append((second, first))
            j += 1
        deltas[i] = (array[index[0][0]] - array[index[0][1]] + (2 * (array[index[1][0]] - array[index[1][1]]))) / 10
    return deltas

def extract_features(audio, rate):
    mfcc_feat = sf.mfcc(audio, rate, numcep=13, nfft=1200)
    mfcc_feat = preprocessing.scale(mfcc_feat)
    delta = sf.delta(mfcc_feat, 2)
    delta_delta = sf.delta(delta, 2)
    combined = np.hstack((mfcc_feat, delta, delta_delta))
    return combined
