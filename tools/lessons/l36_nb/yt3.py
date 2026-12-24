def cosine_matrix(E):
    """Cosine similarity (Lesson 1) between every pair of rows of E."""
    U = ...                                   # divide each row by its length
    return U @ U.T

pos = A("pos").reshape(17, cfg["d"])[1:]      # the 16 patch positions, without the class token
