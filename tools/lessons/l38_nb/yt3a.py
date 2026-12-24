def nearest_distance(a, B):
    return np.sqrt(((a[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
