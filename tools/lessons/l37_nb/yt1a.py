def my_prefix_mask(n_pic, n_text):
    L = n_pic + n_text
    m = np.zeros((L, L))
    m[:n_pic, n_pic:] = -np.inf                                  # the picture never sees the text
    m[n_pic:, n_pic:] = np.triu(np.full((n_text, n_text), -np.inf), 1)   # text sees only itself and earlier text
    return m
