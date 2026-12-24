def noisy_at(x0, t, eps):
    ab = abar[t - 1]
    return np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
