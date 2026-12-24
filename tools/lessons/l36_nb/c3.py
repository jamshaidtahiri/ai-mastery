A = lambda k: np.array(M[k], dtype=np.float64)
def layer_norm(x, w, b): m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / np.sqrt(v + 1e-5) * w + b
def gelu(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))
def vit(img):
    """The course's ViT: returns 10 class probabilities and the class token's attention to the 16 patches in the last layer."""
    d, h, hd = cfg["d"], cfg["heads"], cfg["d"] // cfg["heads"]
    t = img.reshape(4, 2, 4, 2).transpose(0, 2, 1, 3).reshape(16, 4) @ A("proj_w").reshape(d, 4).T + A("proj_b")
    t = np.vstack([A("cls").reshape(1, d), t]) + A("pos").reshape(17, d)          # class token first, then add positions
    for L in M["L"]:
        g = {k: np.array(v) for k, v in L.items()}
        a = layer_norm(t, g["n1w"], g["n1b"]); qkv = a @ g["inw"].reshape(3 * d, d).T + g["inb"]
        q, k, v = (qkv[:, i * d:(i + 1) * d].reshape(17, h, hd).transpose(1, 0, 2) for i in range(3))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        attn = s[:, 0, 1:].mean(0)                                               # class token -> patches, heads averaged
        t = t + (s @ v).transpose(1, 0, 2).reshape(17, d) @ g["outw"].reshape(d, d).T + g["outb"]
        b = layer_norm(t, g["n2w"], g["n2b"])
        t = t + gelu(b @ g["l1w"].reshape(-1, d).T + g["l1b"]) @ g["l2w"].reshape(d, -1).T + g["l2b"]
    z = layer_norm(t[0], A("nw"), A("nb")) @ A("head_w").reshape(10, d).T + A("head_b")
    p = np.exp(z - z.max()); return p / p.sum(), attn
t0 = time.perf_counter(); preds = np.array([vit(x)[0].argmax() for x in Xte])
print(f"test accuracy {np.mean(preds == yte):.1%} on {len(yte)} digits | {1000 * (time.perf_counter() - t0) / len(yte):.1f} ms a digit in NumPy")
