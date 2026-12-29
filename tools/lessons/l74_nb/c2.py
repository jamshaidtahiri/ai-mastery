def rtn(w, bits, gs=32):
    """Round to nearest, asymmetric: each group of gs inputs in a row gets its own scale and zero point."""
    out = np.empty_like(w); n = 2 ** bits - 1
    for a in range(0, w.shape[1], gs):
        x = w[:, a:a + gs]; lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
        s = np.maximum(hi - lo, 1e-8) / n; z = np.round(-lo / s)
        out[:, a:a + gs] = (np.clip(np.round(x / s) + z, 0, n) - z) * s
    return out
def with_layers(fn):
    W = dict(W0)
    for l in range(cfg["layers"]):
        for n in LIN: k = f"blocks.{l}.{n}.weight"; W[k] = fn(W[k])
    return W
for bits in (4, 3, 2):
    print(f"round to nearest, {bits} bits, groups of 32: loss {loss(with_layers(lambda w: rtn(w, bits))):.4f}")
