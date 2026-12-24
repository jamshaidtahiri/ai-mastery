# Optional, needs PyTorch (Colab or your own computer): the data-size experiment, one seed, 10% and 100% of the training digits.
try:
    import torch
except ImportError:
    torch = None
    print("Skipped: PyTorch is not available here (the browser lab has no PyTorch). Open the notebook in Colab to run it.")
if torch is not None:
    import torch.nn as nn, torch.nn.functional as Fn
    torch.set_num_threads(4)
    T = lambda a: torch.tensor(a).unsqueeze(1)
    Xt, Xv, Xs = T(Xtr), T(Xva), T(Xte); Yt, Yv, Ys = map(torch.tensor, (ytr, yva, yte))
    class TinyViT(nn.Module):
        def __init__(s, p=2, d=32, heads=4, layers=2, mlp=64):
            super().__init__(); s.p = p; n = (8 // p) ** 2
            s.proj = nn.Linear(p * p, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
            s.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, mlp, dropout=0.0, activation="gelu", batch_first=True, norm_first=True) for _ in range(layers))
            s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, 10)
        def forward(s, x):
            t = s.proj(x.unfold(2, s.p, s.p).unfold(3, s.p, s.p).reshape(len(x), -1, s.p * s.p))
            t = torch.cat([s.cls.expand(len(t), -1, -1), t], 1) + s.pos
            for b in s.blocks: t = b(t)
            return s.head(s.norm(t[:, 0]))
    def cnn(): return nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 10))
    def run(make, frac, epochs=300):
        torch.manual_seed(0); n = int(len(Xt) * frac); idx = torch.randperm(len(Xt))[:n]; X, Y = Xt[idx], Yt[idx]
        m = make(); opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01); best, keep = -1, None
        for ep in range(epochs):
            m.train(); perm = torch.randperm(n)
            for i in range(0, n, 64):
                b = perm[i:i + 64]; loss = Fn.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
            if ep % 10 == 9:
                m.eval()
                with torch.no_grad(): v = (m(Xv).argmax(1) == Yv).float().mean().item()
                if v > best: best, keep = v, {k: t.clone() for k, t in m.state_dict().items()}
        m.load_state_dict(keep); m.eval()
        with torch.no_grad(): return (m(Xs).argmax(1) == Ys).float().mean().item()
    for frac in (0.1, 1.0):
        t = time.time(); a, b = run(cnn, frac), run(TinyViT, frac)
        print(f"{int(len(Xt) * frac):5d} training digits: CNN {a:.1%}, ViT {b:.1%}  ({time.time() - t:.0f} s)")
