"""Lesson 37: a tiny vision-language model that reads text from a picture.
Vision encoder: 8 x 8 patches -> linear projection (+ positions) -> 64 picture tokens.
Language model: a small causal transformer that sees the picture tokens first (prefix) and writes the text one character at a time."""
import sys, json, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from data import make, CHARS, NEW_FONT, H, W
torch.set_num_threads(4)
V = len(CHARS) + 2; BOS, EOS = len(CHARS), len(CHARS) + 1; MAXT = 12
NP = (H // 8) * (W // 8)                                  # 4 x 16 = 64 picture tokens
class Block(nn.Module):
    def __init__(s, d, h, ff):
        super().__init__(); s.h = h; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.f1 = nn.Linear(d, ff); s.f2 = nn.Linear(ff, d)
    def forward(s, x, mask):
        B, T, D = x.shape; hd = D // s.h
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, hd).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(hd) + mask
        x = x + s.o((a.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D))
        return x + s.f2(F.gelu(s.f1(s.n2(x))))
class VLM(nn.Module):
    def __init__(s, d=96, h=4, ff=192, layers=3, enc="patch"):
        super().__init__(); s.enc = enc
        if enc == "patch": s.patch = nn.Linear(64, d)
        else:                                              # small CNN front end: 32 x 128 -> 8 x 32 grid of 32 features
            s.c1 = nn.Conv2d(1, 16, 3, padding=1); s.c2 = nn.Conv2d(16, 32, 3, padding=1); s.col = nn.Linear(4 * 32, d)
        s.ppos = nn.Parameter(torch.randn(1, NP, d) * 0.02)       # vision side
        s.emb = nn.Embedding(V, d); s.tpos = nn.Parameter(torch.randn(1, MAXT + 2, d) * 0.02)  # language side
        s.blocks = nn.ModuleList(Block(d, h, ff) for _ in range(layers)); s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, V)
        L = NP + MAXT + 2; m = torch.full((L, L), float("-inf")).triu(1); m[:, :NP] = 0      # prefix mask: everyone sees the whole picture
        m[:NP, NP:] = float("-inf"); s.register_buffer("mask", m)
    def patches(s, img):                                   # (B, 32, 128) -> (B, 64, 64), row by row
        B = img.shape[0]; return img.unfold(1, 8, 8).unfold(2, 8, 8).reshape(B, NP, 64)
    def vision(s, img):
        if s.enc == "patch": return s.patch(s.patches(img))
        f = F.max_pool2d(F.relu(s.c1(img[:, None])), 2)                    # 16 x 16 x 64
        f = F.max_pool2d(F.relu(s.c2(f)), 2)                               # 32 x 8 x 32
        B = f.shape[0]                                                      # tokens: 4 rows x 16 columns, each 2 x 2 cells of 32 features
        f = f.reshape(B, 32, 4, 2, 16, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, NP, 32 * 4)
        return s.col(f)
    def forward(s, img, toks):
        x = torch.cat([s.vision(img) + s.ppos, s.emb(toks) + s.tpos[:, :toks.shape[1]]], 1)
        L = x.shape[1]
        for b in s.blocks: x = b(x, s.mask[:L, :L])
        return s.head(s.norm(x[:, NP:]))
def encode(texts):
    T = torch.full((len(texts), MAXT + 2), EOS, dtype=torch.long); T[:, 0] = BOS
    for i, t in enumerate(texts):
        for j, c in enumerate(t[:MAXT]): T[i, j + 1] = CHARS.index(c)
    return T
@torch.no_grad()
def read(m, img):
    m.eval(); toks = torch.full((len(img), 1), BOS, dtype=torch.long); done = torch.zeros(len(img), dtype=torch.bool)
    for _ in range(MAXT + 1):
        nxt = m(img, toks)[:, -1].argmax(-1); nxt[done] = EOS; done |= nxt == EOS; toks = torch.cat([toks, nxt[:, None]], 1)
        if done.all(): break
    return ["".join(CHARS[i] for i in row[1:] if i < len(CHARS)) for row in toks.tolist()]
def cer(pred, gold):
    def ed(a, b):
        d = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            p, d[0] = d[0], i
            for j, cb in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
        return d[-1]
    return sum(ed(p, g) for p, g in zip(pred, gold)) / sum(len(g) for g in gold)
def evaluate(m, X, T):
    P = []
    for i in range(0, len(X), 256): P += read(m, torch.tensor(X[i:i + 256]))
    return dict(cer=round(cer(P, T), 4), exact=round(float(np.mean([p == t for p, t in zip(P, T)])), 4)), P
if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; enc = sys.argv[2] if len(sys.argv) > 2 else "patch"
    Xtr, Ttr = make(40000, 1); Xte, Tte = make(1000, 2)
    torch.manual_seed(0); m = VLM(enc=enc); print("weights", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01); Ytr = encode(Ttr); g = torch.Generator().manual_seed(0); t0 = time.time(); log = []
    for step in range(1, steps + 1):
        for pg in opt.param_groups: pg["lr"] = 1e-3 * min(1, step / 200) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.9 + 0.1)
        i = torch.randint(len(Xtr), (64,), generator=g); x, y = torch.tensor(Xtr[i.numpy()]), Ytr[i]
        logits = m(x, y[:, :-1]); loss = F.cross_entropy(logits.reshape(-1, V), y[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            r, _ = evaluate(m, Xte[:300], Tte[:300]); log.append((step, round(loss.item(), 4), r, round(time.time() - t0))); print(log[-1], flush=True)
    torch.save({"state": m.state_dict(), "log": log, "enc": enc}, f"vlm_{enc}.pt")
