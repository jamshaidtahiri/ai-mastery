import numpy as np, json, os, urllib.request
RAW = "https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/"
for f in ("data/charlm-shakespeare-int8.npz", "data/lora-drone-r4.npz", "data/drone-maintenance-val.txt"):
    if not os.path.exists(f):                         # Colab or a copy without the data folder: fetch once
        os.makedirs("data", exist_ok=True); urllib.request.urlretrieve(RAW + f, f)
Z = np.load("data/charlm-shakespeare-int8.npz")
cfg = json.loads(str(Z["cfg"])); CH = str(Z["chars"]); STOI = {c: i for i, c in enumerate(CH)}
BASE = {k[:-2]: Z[k].astype(np.float32) * Z[k[:-2] + ".s"][:, None] for k in Z.files if k.endswith(".q")}
BASE.update({k: Z[k] for k in Z.files if k.endswith(".w")})
W = {k: v.copy() for k, v in BASE.items()}          # the weights the model runs with; BASE stays untouched

def rmsn(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w
def rope_t(x, hd):
    T = x.shape[1]; inv = 10000.0 ** (-np.arange(0, hd, 2) / hd); a = np.arange(T)[:, None] * inv
    c, s = np.cos(a), np.sin(a); x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x); out[..., 0::2] = x1 * c - x2 * s; out[..., 1::2] = x1 * s + x2 * c; return out
def logits(ids):
    """Lesson 32's model on a list of character IDs: next-character logits at every position."""
    d, h = cfg["d"], cfg["h"]; hd = d // h; T = len(ids); x = W["emb.weight"][ids]; mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(cfg["layers"]):
        P = f"blocks.{l}."; a = rmsn(x, W[P + "n1.w"])
        q, k, v = ((a @ W[P + n + ".weight"].T).reshape(T, h, hd).transpose(1, 0, 2) for n in ("q", "k", "v"))
        s = rope_t(q, hd) @ rope_t(k, hd).transpose(0, 2, 1) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        x = x + (s @ v).transpose(1, 0, 2).reshape(T, d) @ W[P + "o.weight"].T
        b = rmsn(x, W[P + "n2.w"]); g = b @ W[P + "gate.weight"].T
        x = x + ((g / (1 + np.exp(-g))) * (b @ W[P + "up.weight"].T)) @ W[P + "down.weight"].T
    return rmsn(x, W["norm.w"]) @ W["emb.weight"].T
def loss(text, windows=8, T=128):
    """Average cross-entropy (Lesson 32) on evenly spaced 128-character windows of a text."""
    ids = np.array([STOI[c] for c in text]); L = []
    for s in np.linspace(0, len(ids) - T - 1, windows).astype(int):
        lg = logits(ids[s:s + T]); lg = lg - lg.max(-1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True)); L.append(-lp[np.arange(T), ids[s + 1:s + T + 1]].mean())
    return float(np.mean(L))
def greedy(prompt, n=70):
    ids = [STOI[c] for c in prompt]; out = ""
    for _ in range(n):
        i = int(logits(ids[-cfg["ctx"]:])[-1].argmax()); ids.append(i); out += CH[i]
    return out
DRONE = open("data/drone-maintenance-val.txt").read(); SHAKE = bytes(Z["val"]).decode()
print("base model on drone dialogue:", round(loss(DRONE), 3), "| on unseen Shakespeare:", round(loss(SHAKE), 3))
print(repr(greedy("PILOT:\nIs motor two safe to fly?\n\nMECHANIC:\n")))
