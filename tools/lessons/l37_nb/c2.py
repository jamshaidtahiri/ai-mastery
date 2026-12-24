def conv3(x, w, b):                       # same-size 3 x 3 convolution, then ReLU (Lesson 24)
    C, Hh, Ww = x.shape; p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.stack([p[:, dy:dy + Hh, dx:dx + Ww] for dy in range(3) for dx in range(3)], 1)
    return np.maximum(np.einsum("ock,ckhw->ohw", w.reshape(w.shape[0], C, 9), cols) + b[:, None, None], 0)
def pool2(x): C, Hh, Ww = x.shape; return x.reshape(C, Hh // 2, 2, Ww // 2, 2).max((2, 4))
def ln(x, w, b): m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True); return (x - m) / np.sqrt(v + 1e-5) * w + b
def erf(x):                               # Abramowitz and Stegun 7.1.26: within 1.5e-7 of the true erf
    s = np.sign(x); x = np.abs(x); t = 1 / (1 + 0.3275911 * x)
    return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x))
def gelu(x): return 0.5 * x * (1 + erf(x / np.sqrt(2)))
def see(W, pic):
    """Vision side: a 32 x 128 picture -> 64 picture tokens (4 rows x 16 columns) of 96 numbers."""
    f = pool2(conv3(pic[None], W["c1.weight"], W["c1.bias"])); f = pool2(conv3(f, W["c2.weight"], W["c2.bias"]))   # 32 maps of 8 x 32
    f = f.reshape(32, 4, 2, 16, 2).transpose(1, 3, 0, 2, 4).reshape(64, 128)       # each token: a 2 x 2 cell of 32 maps
    return f @ W["col.weight"].T + W["col.bias"] + W["ppos"][0]
def prefix_mask(n_pic, n_text):
    """0 where a token may look, -inf where it may not: everyone sees the whole picture, text sees only earlier text."""
    L = n_pic + n_text; m = np.triu(np.full((L, L), -np.inf), 1); m[:, :n_pic] = 0; m[:n_pic, n_pic:] = -np.inf; return m
def blocks(W, cfg, x, n_pic):
    d, h = cfg["d"], cfg["h"]; hd = d // h; L = len(x); mask = prefix_mask(n_pic, L - n_pic)
    for l in range(cfg["layers"]):
        P = f"blocks.{l}."; qkv = ln(x, W[P + "n1.weight"], W[P + "n1.bias"]) @ W[P + "qkv.weight"].T + W[P + "qkv.bias"]
        q, k, v = (qkv[:, i * d:(i + 1) * d].reshape(L, h, hd).transpose(1, 0, 2) for i in range(3))
        a = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask; a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(1, 0, 2).reshape(L, d) @ W[P + "o.weight"].T + W[P + "o.bias"]
        x = x + gelu(ln(x, W[P + "n2.weight"], W[P + "n2.bias"]) @ W[P + "f1.weight"].T + W[P + "f1.bias"]) @ W[P + "f2.weight"].T + W[P + "f2.bias"]
    return x, a.mean(0)
def read(reader, pic, maxlen=12):
    """Greedy reading. Returns the text, each character's probability, and each character's attention to the 64 picture tokens."""
    W, cfg, chars = reader; pt = see(W, pic); BOS = len(chars); toks = [BOS]; text, probs, attn = "", [], []
    for _ in range(maxlen + 1):
        y, a = blocks(W, cfg, np.concatenate([pt, W["emb.weight"][toks] + W["tpos"][0, :len(toks)]]), 64)
        z = ln(y[-1], W["norm.weight"], W["norm.bias"]) @ W["head.weight"].T + W["head.bias"]
        p = np.exp(z - z.max()); p /= p.sum(); b = int(p.argmax())
        if b >= len(chars): break                    # the end-of-text token
        text += chars[b]; probs.append(float(p[b])); attn.append(a[-1, :64]); toks.append(b)
    return text, probs, attn
for i in range(6):
    t, p, _ = read(CLEAN, PICS[i]); print(f"{TEXTS[i]:>10} -> {t:<10} lowest character confidence {min(p):.3f}")
