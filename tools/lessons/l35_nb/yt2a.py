def decode_q4_0(raw):
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:]
    low = qs & 15
    high = qs >> 4
    return (d * (np.concatenate([low, high], 1).astype(np.float32) - 8)).reshape(-1)
