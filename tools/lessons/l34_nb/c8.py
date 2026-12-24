# Optional, needs PyTorch (Colab or your own computer): train your own rank-4 adapter on the base above.
try:
    import torch
except ImportError:
    torch = None
    print("Skipped: PyTorch is not available here (the browser lab has no PyTorch). Open the notebook in Colab to run it.")
if torch is not None:
    import torch.nn.functional as F
    torch.manual_seed(0)
    if not os.path.exists("data/drone-maintenance-train.txt"): urllib.request.urlretrieve(RAW + "data/drone-maintenance-train.txt", "data/drone-maintenance-train.txt")
    TR = torch.tensor([STOI[c] for c in open("data/drone-maintenance-train.txt").read()])
    Wt = {k: torch.tensor(v) for k, v in BASE.items()}                       # frozen base, as tensors
    r, scale = 4, 2.0
    LA = {f"{l}.{m}": (torch.nn.Parameter(torch.randn(r, Wt[f"blocks.{l}.{m}.weight"].shape[1]) / Wt[f"blocks.{l}.{m}.weight"].shape[1] ** 0.5),
                       torch.nn.Parameter(torch.zeros(Wt[f"blocks.{l}.{m}.weight"].shape[0], r)))
          for l in range(cfg["layers"]) for m in ("q", "k", "v", "o", "gate", "up", "down")}
    def lin(x, l, m):                                                        # W0 x + scale * B (A x)
        A, B = LA[f"{l}.{m}"]; return x @ Wt[f"blocks.{l}.{m}.weight"].T + scale * (x @ A.T) @ B.T
    def rms_t(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
    def rope_tt(x):
        T, hd = x.shape[2], x.shape[3]; inv = 10000.0 ** (-torch.arange(0, hd, 2).float() / hd); a = torch.arange(T).float()[:, None] * inv
        c, s = a.cos(), a.sin(); x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)
    def forward_t(idx):
        Bn, T = idx.shape; d, h = cfg["d"], cfg["h"]; x = Wt["emb.weight"][idx]
        for l in range(cfg["layers"]):
            a = rms_t(x, Wt[f"blocks.{l}.n1.w"])
            q, k, v = (lin(a, l, m).view(Bn, T, h, d // h).transpose(1, 2) for m in ("q", "k", "v"))
            y = F.scaled_dot_product_attention(rope_tt(q), rope_tt(k), v, is_causal=True)
            x = x + lin(y.transpose(1, 2).reshape(Bn, T, d), l, "o")
            b = rms_t(x, Wt[f"blocks.{l}.n2.w"]); x = x + lin(F.silu(lin(b, l, "gate")) * lin(b, l, "up"), l, "down")
        return rms_t(x, Wt["norm.w"]) @ Wt["emb.weight"].T
    params = [p for ab in LA.values() for p in ab]
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    for step in range(1, 151):
        i = torch.randint(len(TR) - 129, (32,)); x = torch.stack([TR[j:j + 128] for j in i]); y = torch.stack([TR[j + 1:j + 129] for j in i])
        l_ = F.cross_entropy(forward_t(x).flatten(0, 1), y.flatten()); opt.zero_grad(); l_.backward(); opt.step()
        if step % 50 == 0: print(f"step {step}: training loss {l_.item():.3f}")
    print("trained", sum(p.numel() for p in params), "numbers; the base tensors never changed:", all(not t.requires_grad for t in Wt.values()))
