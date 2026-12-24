def merge(W0, A, B, scale, strength=1.0):
    """The weight the adapted model runs with: the frozen W0 plus the scaled low-rank change B A."""
    return ...                                # W0 + strength * scale * (B @ A)

print(merge(np.eye(3), np.array([[1., 0., 0.]]), np.array([[0.], [1.], [0.]]), scale=2.0))
