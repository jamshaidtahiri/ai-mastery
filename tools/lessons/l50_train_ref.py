from env import *
import json, time, sys
def ars(randomise, seed=0, iters=200, N=16, top=8, step=0.02, sigma=0.03, log=None):
    rng = np.random.default_rng(seed); th = np.zeros(NP); hist = []
    for it in range(iters):
        d = rng.standard_normal((N, NP)); P = np.concatenate([th + sigma * d, th - sigma * d]); B = 2 * N
        if randomise:
            kw = dict(mass=rng.uniform(0.9, 1.5, B), lag=rng.uniform(0.03, 0.12, B), noise=rng.uniform(0, 0.05, B), delay=rng.integers(0, 3, B))
            kw = {k: np.concatenate([v[:N], v[:N]]) for k, v in kw.items()}       # same conditions for + and - of each direction
        else: kw = {}
        costs = np.zeros(B); r2 = np.random.default_rng(seed * 1000 + it)
        # evaluate each perturbed policy on its own drone
        out = rollout(mlp_batch, P, B, r2, **kw)
        r = -out["cost"]; rp, rm = r[:N], r[N:]
        best = np.argsort(-np.maximum(rp, rm))[:top]; s = np.concatenate([rp[best], rm[best]]).std() + 1e-8
        th = th + step / (top * s) * ((rp[best] - rm[best])[:, None] * d[best]).sum(0)
        if it % 20 == 0 or it == iters - 1:
            c = rollout(mlp, th, 1, np.random.default_rng(1))["cost"][0]; hist.append((it, round(float(c), 3)))
            if log: print(it, c, flush=True)
    return th, hist
if __name__ == "__main__":
    rand = sys.argv[1] == "rand"; t0 = time.time()
    th, hist = ars(rand, log=True); el = time.time() - t0
    np.save(f"policy_{sys.argv[1]}.npy", th); json.dump(dict(hist=hist, seconds=round(el, 1)), open(f"hist_{sys.argv[1]}.json", "w"))
    print("done", el)
