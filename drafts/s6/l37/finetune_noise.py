"""Lesson 37: the reader trained on clean pictures fails on noisy ones. 2,000 more steps with noise added to half of
each batch (strength 0 to 0.3), then the same tests."""
import sys, math, time, json, torch, numpy as np, torch.nn.functional as F
sys.argv = ["x"]; from vlm import VLM, evaluate, encode, V
from data import make, NEW_FONT
ck = torch.load("vlm_cnn.pt"); m = VLM(enc="cnn"); m.load_state_dict(ck["state"])
Xtr, Ttr = make(40000, 1); Ytr = encode(Ttr); g = torch.Generator().manual_seed(5); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
steps = 2000; t0 = time.time()
for step in range(1, steps + 1):
    for pg in opt.param_groups: pg["lr"] = 3e-4 * 0.5 * (1 + math.cos(math.pi * step / steps))
    i = torch.randint(len(Xtr), (64,), generator=g); x, y = torch.tensor(Xtr[i.numpy()]), Ytr[i]
    s = torch.rand(64, 1, 1, generator=g) * 0.3 * (torch.rand(64, 1, 1, generator=g) < 0.5)
    x = (x + s * torch.randn(x.shape, generator=g)).clamp(0, 1)
    loss = F.cross_entropy(m(x, y[:, :-1]).reshape(-1, V), y[:, 1:].reshape(-1)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 500 == 0: print(step, round(loss.item(), 4), round(time.time() - t0), flush=True)
m.eval(); res = {"seconds": round(time.time() - t0)}
X, T = make(1000, 2); res["same_fonts"], _ = evaluate(m, X, T)
for s in (0.1, 0.2, 0.3): X, T = make(1000, 2, noise=s); res[f"noise_{s}"], _ = evaluate(m, X, T)
X, T = make(1000, 3, fonts=[NEW_FONT]); res["new_font"], _ = evaluate(m, X, T)
from vlm import read
res["noise_only_outputs"] = read(m, torch.tensor(np.clip(np.random.default_rng(0).normal(0.2, 0.25, (50, 32, 128)), 0, 1), dtype=torch.float32))[:10]
print(json.dumps(res, indent=1)); json.dump(res, open("eval_noise_ft.json", "w"), indent=1)
torch.save({"state": m.state_dict(), "enc": "cnn", "log": []}, "vlm_cnn_noise.pt")
