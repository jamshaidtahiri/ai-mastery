def tensor_bytes(G, name):
    """The raw bytes of one tensor, found from the tensor table."""
    i = [t[0] for t in G["tensors"]].index(name); _, dims, t, off = G["tensors"][i]
    n = int(np.prod(dims)); _, per, nb = TTYPES[t]
    start = G["data_start"] + off
    return G["raw"][start:start + n // per * nb], dims, TTYPES[t][0]

def decode_q8_0(raw):
    """Q8_0: each 34-byte block is one 16-bit scale d, then 32 signed bytes q; the weight is d * q."""
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)

G8 = read_gguf("data/charlm-q8_0.gguf")
raw, dims, kind = tensor_bytes(G8, "blk.0.attn_q.weight")
w8 = decode_q8_0(raw)
print(kind, dims, len(raw), "bytes ->", w8.size, "weights | first block's scale:", np.frombuffer(raw[:2], np.float16)[0])
print("first 6 weights:", np.round(w8[:6], 4))
