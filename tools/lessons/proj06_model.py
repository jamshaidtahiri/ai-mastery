import os, urllib.request
FILE = "data/charlm-shakespeare-int8.npz"
if not os.path.exists(FILE):                       # Colab or a copy without the data folder: fetch it once
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/" + FILE, FILE)
Z = np.load(FILE)
cfg = json.loads(str(Z["cfg"])); CH = str(Z["chars"]); STOI = {c: i for i, c in enumerate(CH)}
W = {k[:-2]: Z[k].astype(np.float32) * Z[k[:-2] + ".s"][:, None] for k in Z.files if k.endswith(".q")}
W.update({k: Z[k] for k in Z.files if k.endswith(".w")})
def rmsn(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w
def rope_t(x, hd):
    T = x.shape[1]; inv = 10000.0 ** (-np.arange(0, hd, 2) / hd); a = np.arange(T)[:, None] * inv
    c, s = np.cos(a), np.sin(a); x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x); out[..., 0::2] = x1 * c - x2 * s; out[..., 1::2] = x1 * s + x2 * c; return out
def last_logits(ids):
    """Lesson 32's model: logits for the character after a list of IDs."""
    d, h = cfg["d"], cfg["h"]; hd = d // h; T = len(ids); x = W["emb.weight"][ids]; mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(cfg["layers"]):
        P = f"blocks.{l}."; a = rmsn(x, W[P + "n1.w"])
        q, k, v = ((a @ W[P + n + ".weight"].T).reshape(T, h, hd).transpose(1, 0, 2) for n in ("q", "k", "v"))
        s = rope_t(q, hd) @ rope_t(k, hd).transpose(0, 2, 1) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        x = x + (s @ v).transpose(1, 0, 2).reshape(T, d) @ W[P + "o.weight"].T
        b = rmsn(x, W[P + "n2.w"]); g = b @ W[P + "gate.weight"].T
        x = x + ((g / (1 + np.exp(-g))) * (b @ W[P + "up.weight"].T)) @ W[P + "down.weight"].T
    return rmsn(x[-1:], W["norm.w"])[0] @ W["emb.weight"].T
