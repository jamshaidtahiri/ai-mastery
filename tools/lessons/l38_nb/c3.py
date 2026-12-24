def silu(v): return v / (1 + np.exp(-v))
def eps_model(x, t, c):
    """The course's denoiser: given noisy digits x (B, 64), the step t (0 to 999) and the digit wanted c, guess the noise."""
    f = np.exp(-np.log(10000) * np.arange(32) / 32); a = np.atleast_1d(t)[:, None] * f          # the step as 64 sines and cosines
    te = np.broadcast_to(np.concatenate([np.sin(a), np.cos(a)], 1), (len(x), 64))
    h = np.concatenate([x, te, W["lab"][c]], 1)
    for i in range(3): h = silu(h @ W[f"w{i}"].T + W[f"b{i}"])
    return h @ W["w3"].T + W["b3"]
def sample(c, rng, keep=()):
    """Algorithm 2 of the paper: start from pure noise, remove the guessed noise one step at a time, add a little fresh noise."""
    x = rng.normal(size=(len(c), 64)); snaps = {}
    for t in range(T - 1, -1, -1):
        e = eps_model(x, t, c)
        x = (x - beta[t] / np.sqrt(1 - abar[t]) * e) / np.sqrt(alpha[t])
        if t > 0: x = x + np.sqrt(beta[t]) * rng.normal(size=x.shape)
        if t in keep: snaps[t] = x.copy()
    return np.clip(x, -1, 1), snaps
t0 = time.time(); xs, snaps = sample(np.arange(10), np.random.default_rng(1), keep=(999, 750, 500, 250, 100, 0))
print(f"10 digits, 1,000 steps each: {time.time() - t0:.1f} s")
show(xs, [str(k) for k in range(10)])
show([snaps[t][3] for t in (999, 750, 500, 250, 100, 0)], [f"t = {t}" for t in (999, 750, 500, 250, 100, 0)])
