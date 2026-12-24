def quant4(w, group=32):
    o, i = w.shape; pad = (-i) % group
    g = np.pad(w, ((0, 0), (0, pad))).reshape(o, -1, group)
    scale = np.abs(g).max(-1, keepdims=True) / 7; scale[scale == 0] = 1
    q = np.clip(np.round(g / scale), -8, 7)
    return (q * scale).reshape(o, -1)[:, :i]
