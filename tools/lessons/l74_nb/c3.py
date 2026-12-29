CAL = [VAL[s:s + 128] for s in np.linspace(10200, 20000 - 130, 12).astype(int)]   # calibration text: the other half
def gptq(w, X, bits, gs=32, damp=0.01):
    """GPTQ: quantise one input column at a time, and spread each column's rounding error over the columns not yet done,
    weighted by the inverse of H = X^T X, so the layer's output on real inputs changes as little as possible."""
    W = w.astype(np.float64).copy(); H = X.T.astype(np.float64) @ X / len(X)
    H += damp * np.mean(np.diag(H)) * np.eye(len(H))
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T                # upper triangle of the inverse Hessian
    Q = np.zeros_like(W); n = 2 ** bits - 1
    for i in range(W.shape[1]):
        if i % gs == 0:
            x = W[:, i:i + gs]; lo, hi = x.min(1), x.max(1); s = np.maximum(hi - lo, 1e-8) / n; z = np.round(-lo / s)
        q = (np.clip(np.round(W[:, i] / s) + z, 0, n) - z) * s
        Q[:, i] = q; err = (W[:, i] - q) / Hinv[i, i]
        W[:, i + 1:] -= np.outer(err, Hinv[i, i + 1:])
    return Q.astype(np.float32)
def quantise_gptq(bits):
    W = dict(W0)
    for l in range(cfg["layers"]):                                 # block by block: each block sees the quantised ones before it
        store = {}
        for ids in CAL: forward(ids, W, grab=(l, store))
        for n in LIN:
            k = f"blocks.{l}.{n}.weight"; W[k] = gptq(W[k], np.concatenate(store[n]), bits)
    return W
for bits in (3, 2):
    t = time.perf_counter(); Wg = quantise_gptq(bits)
    print(f"GPTQ, {bits} bits, groups of 32: loss {loss(Wg):.4f}  ({time.perf_counter() - t:.1f} s to quantise)")
