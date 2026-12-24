def merge(W0, A, B, scale, strength=1.0):
    return W0 + strength * scale * (B @ A)
