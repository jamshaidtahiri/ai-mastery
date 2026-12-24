def decode_q4_0(raw):
    """Q4_0: each 18-byte block is a 16-bit scale d, then 16 bytes holding 32 four-bit numbers.
    The low half of byte i is number i, the high half is number i + 16. The weight is d * (number - 8)."""
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:]
    low = ...                                 # the low four bits of each byte, as 0 to 15
    high = ...                                # the high four bits of each byte
    return (d * (np.concatenate([low, high], 1).astype(np.float32) - 8)).reshape(-1)
