def guess_clean(x_t, t, eps_hat):
    return (x_t - np.sqrt(1 - abar[t]) * eps_hat) / np.sqrt(abar[t])
