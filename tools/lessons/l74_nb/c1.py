import os, json, time, urllib.request, numpy as np
FILE = "data/charlm-shakespeare-int8.npz"
if not os.path.exists(FILE):                       # Colab or a copy without the data folder: fetch it once
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/" + FILE, FILE)
Z = np.load(FILE)
cfg = json.loads(str(Z["cfg"])); CH = str(Z["chars"]); STOI = {c: i for i, c in enumerate(CH)}
VAL = np.array([STOI[c] for c in bytes(Z["val"]).decode()])   # 20,000 characters the model never trained on
W0 = {}
for k in Z.files:
    if k.endswith(".q"): W0[k[:-2]] = Z[k].astype(np.float32) * Z[k[:-2] + ".s"][:, None]   # Lesson 32's 8-bit copy, back to numbers
    elif k not in ("cfg", "chars", "val") and not k.endswith(".s"): W0[k] = Z[k]
LIN = ["q", "k", "v", "o", "gate", "up", "down"]
def rmsn(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w
def rope_t(x, hd):
    T = x.shape[1]; inv = 10000.0 ** (-np.arange(0, hd, 2) / hd); a = np.arange(T)[:, None] * inv
    c, s = np.cos(a), np.sin(a); x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x); out[..., 0::2] = x1 * c - x2 * s; out[..., 1::2] = x1 * s + x2 * c; return out
def forward(ids, W, grab=None):
    """Logits for a list of character IDs. If grab=(block, store) is given, store the input each linear layer of that block sees."""
    d, h = cfg["d"], cfg["h"]; hd = d // h; T = len(ids); x = W["emb.weight"][ids]
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(cfg["layers"]):
        P = f"blocks.{l}."; a = rmsn(x, W[P + "n1.w"])
        if grab and grab[0] == l:
            for n in ("q", "k", "v"): grab[1].setdefault(n, []).append(a)
        q, k, v = ((a @ W[P + n + ".weight"].T).reshape(T, h, hd).transpose(1, 0, 2) for n in ("q", "k", "v"))
        q, k = rope_t(q, hd), rope_t(k, hd)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        y = (s @ v).transpose(1, 0, 2).reshape(T, d)
        if grab and grab[0] == l: grab[1].setdefault("o", []).append(y)
        x = x + y @ W[P + "o.weight"].T
        b = rmsn(x, W[P + "n2.w"]); g = b @ W[P + "gate.weight"].T
        if grab and grab[0] == l:
            for n in ("gate", "up"): grab[1].setdefault(n, []).append(b)
        m = (g / (1 + np.exp(-g))) * (b @ W[P + "up.weight"].T)
        if grab and grab[0] == l: grab[1].setdefault("down", []).append(m)
        x = x + m @ W[P + "down.weight"].T
    return rmsn(x, W["norm.w"]) @ W["emb.weight"].T
STARTS = np.linspace(0, 10000 - 130, 24).astype(int)          # the first half of the validation text, for scoring
def loss(W):
    L = []
    for s in STARTS:
        z = forward(VAL[s:s + 128], W); z = z - z.max(-1, keepdims=True); lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
        L.append(-lp[np.arange(127), VAL[s + 1:s + 128]].mean())
    return float(np.mean(L))
t = time.perf_counter(); print(f"8-bit copy of Lesson 32's model: loss {loss(W0):.4f} on {len(STARTS)} windows ({time.perf_counter() - t:.1f} s)")
