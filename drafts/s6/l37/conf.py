"""Lowest character confidence of each reading: clean test labels against pure-noise pictures, both readers."""
import sys, json, torch, numpy as np, torch.nn.functional as F
sys.argv = ["x"]; from vlm import VLM, MAXT, BOS, EOS; from data import make, CHARS
@torch.no_grad()
def read_p(m, img):
    toks = torch.full((len(img), 1), BOS); done = torch.zeros(len(img), dtype=torch.bool); low = torch.ones(len(img)); out = [""] * len(img)
    for _ in range(MAXT + 1):
        p = F.softmax(m(img, toks)[:, -1], -1); c, nxt = p.max(-1)
        for i in range(len(img)):
            if not done[i] and nxt[i] < len(CHARS): out[i] += CHARS[nxt[i]]; low[i] = min(low[i], c[i])
        nxt[done] = EOS; done |= nxt >= len(CHARS); toks = torch.cat([toks, nxt[:, None]], 1)
        if done.all(): break
    return out, low.numpy()
X, T = make(1000, 2); N = torch.tensor(np.clip(np.random.default_rng(0).normal(0.2, 0.25, (200, 32, 128)), 0, 1), dtype=torch.float32)
Xn, Tn = make(1000, 2, noise=0.2); res = {}
for name, path in (("clean", "vlm_cnn.pt"), ("noise", "vlm_cnn_noise.pt")):
    m = VLM(enc="cnn"); m.load_state_dict(torch.load(path)["state"]); m.eval()
    P, lc = read_p(m, torch.tensor(X)); Q, ln = read_p(m, N); R2, l2 = read_p(m, torch.tensor(Xn))
    right = np.array([p == t for p, t in zip(P, T)]); r2 = np.array([p == t for p, t in zip(R2, Tn)])
    r = {}
    for th in (0.5, 0.7, 0.9):
        r[str(th)] = dict(clean_flagged=float((lc < th).mean()), clean_wrong_flagged=float((lc[~right] < th).mean()) if (~right).any() else None,
                          clean_right_flagged=float((lc[right] < th).mean()), noise_pic_flagged=float((ln < th).mean()), noisy02_wrong_flagged=float((l2[~r2] < th).mean()), noisy02_right_flagged=float((l2[r2] < th).mean()))
    r["median_low_clean"] = float(np.median(lc)); r["median_low_noisepic"] = float(np.median(ln)); res[name] = r
print(json.dumps(res, indent=1)); json.dump(res, open("conf.json", "w"), indent=1)
