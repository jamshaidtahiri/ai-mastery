import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
S = 32
NAMES = ["background", "disc", "square", "triangle"]

def scene(rng):
    img = rng.normal(0.35, 0.12, (S, S)).astype(np.float32)          # noisy background
    mask = np.zeros((S, S), np.int64)
    yy, xx = np.mgrid[0:S, 0:S]
    for _ in range(rng.integers(2, 5)):
        kind = int(rng.integers(1, 4)); r = int(rng.integers(4, 9))
        cx, cy = int(rng.integers(r, S - r)), int(rng.integers(r, S - r))
        if kind == 1: m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        elif kind == 2: m = (abs(xx - cx) <= r) & (abs(yy - cy) <= r)
        else: m = (yy - cy <= r) & (yy - cy >= -r) & (abs(xx - cx) <= (yy - cy + r) / 2)
        img[m] = rng.uniform(0.55, 1.0) + rng.normal(0, 0.05, m.sum())  # each shape its own brightness
        mask[m] = kind
    return np.clip(img, 0, 1), mask

def make_set(n, seed):
    rng = np.random.default_rng(seed); X, M = [], []
    for _ in range(n):
        x, m = scene(rng); X.append(x); M.append(m)
    return torch.tensor(np.array(X)).unsqueeze(1), torch.tensor(np.array(M))

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())

class Local(nn.Module):            # each pixel sees only its 5 x 5 neighbourhood
    def __init__(s): super().__init__(); s.net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 4, 1))
    def forward(s, x): return s.net(x)

class EncDec(nn.Module):           # shrink to 8 x 8, grow back, no skips
    def __init__(s, skips=False):
        super().__init__(); s.skips = skips
        s.d1, s.d2, s.mid = block(1, 16), block(16, 32), block(32, 64)
        s.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2); s.c2 = block(64 if skips else 32, 32)
        s.u1 = nn.ConvTranspose2d(32, 16, 2, stride=2); s.c1 = block(32 if skips else 16, 16)
        s.out = nn.Conv2d(16, 4, 1)
    def forward(s, x):
        a = s.d1(x); b = s.d2(F.max_pool2d(a, 2)); m = s.mid(F.max_pool2d(b, 2))
        u = s.u2(m); u = s.c2(torch.cat([u, b], 1) if s.skips else u)
        u = s.u1(u); u = s.c1(torch.cat([u, a], 1) if s.skips else u)
        return s.out(u)

def class_iou(pred, mask):
    out = []
    for c in range(4):
        inter = ((pred == c) & (mask == c)).sum().item(); union = ((pred == c) | (mask == c)).sum().item()
        out.append(inter / union if union else float("nan"))
    return out

def evaluate(model, X, M):
    model.eval()
    with torch.no_grad(): pred = model(X).argmax(1)
    ious = class_iou(pred, M)
    return (pred == M).float().mean().item(), ious, float(np.mean(ious))

def train_seg(model, Xtr, Mtr, epochs=15, seed=0):
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, Mtr), batch_size=32, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    for epoch in range(epochs):
        model.train()
        for xb, mb in loader:
            loss = F.cross_entropy(model(xb), mb); opt.zero_grad(); loss.backward(); opt.step()
    return model
