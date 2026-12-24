def quant4(w, group=32):
    """4-bit: each run of 32 numbers in a row shares one scale; values become whole numbers from -8 to 7."""
    o, i = w.shape; pad = (-i) % group
    g = np.pad(w, ((0, 0), (0, pad))).reshape(o, -1, group)
    scale = np.abs(g).max(-1, keepdims=True) / 7; scale[scale == 0] = 1
    q = ...                                   # divide by the scale, round, and keep within -8 to 7
    return (q * scale).reshape(o, -1)[:, :i]
