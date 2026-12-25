import numpy as np
from sklearn.datasets import make_moons

def generate_moons(n_samples=300, noise=0.08, random_state=42):
    X, y = make_moons(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state
    )

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    return X, y
