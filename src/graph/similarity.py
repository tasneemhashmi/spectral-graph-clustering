#we are implementing rbf (radial basis function) similarity
import numpy as np

def calculate_similarity(X, sigma):

    #validate input
    if (X.ndim != 2):
        raise ValueError("X must be a 2D array")

    if sigma <= 0:
        raise ValueError("sigma must be greater than or equal to zero")

    #calculate pairwise differences between points
    differences = X[:, np.newaxis, :] - X[np.newaxis, :, :]

    #calculate squared euclidean distances
    squared_distances = np.sum(differences ** 2, axis=2)

    #convert distances into similarity scores using rbf
    W = np.exp(-squared_distances / (2 * sigma ** 2))

    return W

