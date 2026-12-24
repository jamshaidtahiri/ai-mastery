try:
    import torch, torch.nn as nn, torch.nn.functional as F
except ImportError:
    raise SystemExit("This section needs PyTorch. Open the notebook in Colab, or install PyTorch on your computer.")
import random, math
from PIL import Image, ImageDraw, ImageFont
torch.manual_seed(0); random.seed(0); torch.set_num_threads(2)
CH = NOISY[2]; NP, MAXT = 64, 12; BOS, EOS = len(CH), len(CH) + 1
class Block(nn.Module):
    def __init__(s, d=96, h=4, ff=192):
        super().__init__(); s.h = h; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.f1 = nn.Linear(d, ff); s.f2 = nn.Linear(ff, d)
    def forward(s, x, mask):
        B, T, D = x.shape; hd = D // s.h; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, hd).permute(2, 0, 3, 1, 4)
        x = x + s.o((((q @ k.transpose(-1, -2)) / math.sqrt(hd) + mask).softmax(-1) @ v).transpose(1, 2).reshape(B, T, D))
        return x + s.f2(F.gelu(s.f1(s.n2(x))))
class Reader(nn.Module):           # the same model as the NumPy code above
    def __init__(s, d=96):
        super().__init__(); s.c1 = nn.Conv2d(1, 16, 3, padding=1); s.c2 = nn.Conv2d(16, 32, 3, padding=1); s.col = nn.Linear(128, d)
        s.ppos = nn.Parameter(torch.zeros(1, NP, d)); s.emb = nn.Embedding(len(CH) + 2, d); s.tpos = nn.Parameter(torch.zeros(1, MAXT + 2, d))
        s.blocks = nn.ModuleList(Block() for _ in range(3)); s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, len(CH) + 2)
        s.register_buffer("mask", torch.tensor(prefix_mask(NP, MAXT + 2), dtype=torch.float32))
    def forward(s, img, toks):
        f = F.max_pool2d(F.relu(s.c2(F.max_pool2d(F.relu(s.c1(img[:, None])), 2))), 2)
        f = f.reshape(len(img), 32, 4, 2, 16, 2).permute(0, 2, 4, 1, 3, 5).reshape(len(img), NP, 128)
        x = torch.cat([s.col(f) + s.ppos, s.emb(toks) + s.tpos[:, :toks.shape[1]]], 1); L = x.shape[1]
        for b in s.blocks: x = b(x, s.mask[:L, :L])
        return s.head(s.norm(x[:, NP:]))
@torch.no_grad()
def read_all(m, X):
    toks = torch.full((len(X), 1), BOS); done = torch.zeros(len(X), dtype=torch.bool)
    for _ in range(MAXT + 1):
        n = m(X, toks)[:, -1].argmax(-1); n[done] = EOS; done |= n >= len(CH); toks = torch.cat([toks, n[:, None]], 1)
    return ["".join(CH[i] for i in r[1:] if i < len(CH)) for r in toks.tolist()]
m = Reader(); m.load_state_dict({k: torch.tensor(v) for k, v in NOISY[0].items()}, strict=False); m.eval()
# A font the reader has never seen: the one built into Pillow. The labels are made the same way as the course's.
WORDS = ["MOTOR", "PROP", "BATT", "ESC", "ARM", "GPS", "CAM", "FRAME", "RX", "VTX"]
def label(r):
    if r.random() < 0.5: w = r.choice(WORDS); n = "".join(r.choice("0123456789") for _ in range(r.randint(2, 4))); return f"{w} {n}" if r.random() < 0.7 else f"{w}-{n}"
    return "".join(r.choice(CH[4:]) for _ in range(r.randint(4, 9)))
def draw(text, r):
    f = ImageFont.load_default(size=r.randint(15, 20)); img = Image.new("L", (128, 32), 0); d = ImageDraw.Draw(img); w = d.textlength(text, font=f)
    if w > 124: f = ImageFont.load_default(size=max(10, int(f.size * 124 / w))); w = d.textlength(text, font=f)
    d.text((r.uniform(1, max(1, 127 - w)), r.uniform(2, 9)), text, fill=int(r.uniform(180, 255)), font=f); return np.asarray(img, np.float32) / 255
def make(n, seed): r = random.Random(seed); T = [label(r) for _ in range(n)]; return torch.tensor(np.stack([draw(t, r) for t in T])), T
Xn, Tn = make(300, 2); Xt, Tt = make(3000, 1)
def exact(m, X, T): return np.mean([p == t for p, t in zip(read_all(m, X), T)])
print(f"before: new font {exact(m, Xn, Tn):.0%} exact, the 40 practice pictures {exact(m, torch.tensor(PICS), TEXTS):.0%}")
Y = torch.full((len(Tt), MAXT + 2), EOS); Y[:, 0] = BOS
for i, t in enumerate(Tt): Y[i, 1:len(t) + 1] = torch.tensor([CH.index(c) for c in t])
opt = torch.optim.AdamW(m.parameters(), lr=3e-4); m.train(); t0 = time.time()
for step in range(1, 301):                        # fine-tune on 3,000 pictures in the new font
    i = torch.randint(len(Xt), (64,)); loss = F.cross_entropy(m(Xt[i], Y[i, :-1]).reshape(-1, len(CH) + 2), Y[i, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
m.eval(); print(f"after 300 steps ({time.time() - t0:.0f} s): new font {exact(m, Xn, Tn):.0%} exact, the 40 practice pictures {exact(m, torch.tensor(PICS), TEXTS):.0%}")
