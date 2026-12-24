def guess_clean(x_t, t, eps_hat):
    """Undo the closed form: from a noisy digit and the model's guess of its noise, the model's guess of the clean digit.
    t is the step index 0 to 999 (abar[t])."""
    return ...

rng = np.random.default_rng(2); e = rng.normal(size=(1, 64)); x_t = np.sqrt(abar[600]) * Xte[:1] + np.sqrt(1 - abar[600]) * e
r = guess_clean(x_t, 600, eps_model(x_t, 600, yte[:1])); print("first pixels:", r if r is ... else r[0, :4])
