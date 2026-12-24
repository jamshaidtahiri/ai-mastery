def cosine_matrix(E):
    U = E / np.linalg.norm(E, axis=1, keepdims=True)
    return U @ U.T
