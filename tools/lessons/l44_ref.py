import numpy as np, json
def independent(payoff, episodes=3000, alpha=0.1, eps_start=1.0, eps_end=0.02, seed=0):
    """Two learners each keep Q over their own actions; both get the shared reward payoff[a1, a2]."""
    rng = np.random.default_rng(seed); n = payoff.shape[0]; Q1, Q2 = np.zeros(n), np.zeros(n)
    for e in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * e / (0.7 * episodes))
        a1 = rng.integers(n) if rng.random() < eps else rng.choice(np.flatnonzero(Q1 == Q1.max()))
        a2 = rng.integers(n) if rng.random() < eps else rng.choice(np.flatnonzero(Q2 == Q2.max()))
        r = payoff[a1, a2]; Q1[a1] += alpha * (r - Q1[a1]); Q2[a2] += alpha * (r - Q2[a2])
    return int(Q1.argmax()), int(Q2.argmax()), Q1, Q2
def joint(payoff, episodes=3000, alpha=0.1, eps_start=1.0, eps_end=0.02, seed=0):
    rng = np.random.default_rng(seed); n = payoff.shape[0]; Q = np.zeros((n, n))
    for e in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * e / (0.7 * episodes))
        if rng.random() < eps: a = (rng.integers(n), rng.integers(n))
        else: a = np.unravel_index(rng.choice(np.flatnonzero(Q == Q.max())), Q.shape)
        Q[a] += alpha * (payoff[a] - Q[a])
    a = np.unravel_index(Q.argmax(), Q.shape); return int(a[0]), int(a[1]), Q
CORRIDOR = np.array([[1, -1], [-1, 1]])                       # both keep left or both keep right: pass; else bump
TRAP = np.array([[10, -20, 0], [-20, 6, 4], [0, 4, 5]])       # best pair (A, A) guarded by heavy penalties
if __name__ == "__main__":
    out = {}
    c = [independent(CORRIDOR, seed=s)[:2] for s in range(100)]
    out["corridor"] = dict(both_left=sum(x == (0, 0) for x in c), both_right=sum(x == (1, 1) for x in c), mismatch=sum(x[0] != x[1] for x in c))
    for name, fn in (("independent", independent), ("joint", joint)):
        res = [fn(TRAP, seed=s)[:2] for s in range(100)]
        cnt = {}
        for x in res: cnt[str(x)] = cnt.get(str(x), 0) + 1
        out["trap_" + name] = cnt
    _, _, Q1, Q2 = independent(TRAP, seed=0); out["trap_q_example"] = [Q1.round(2).tolist(), Q2.round(2).tolist()]
    print(json.dumps(out, indent=1)); json.dump(out, open("games.json", "w"), indent=1)
import numpy as np, json, time
H, W = 3, 5
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]            # up, down, left, right, stay
STARTS = [(1, 0), (1, 4)]; GOALS = [(1, 4), (1, 0)]            # two drones swap ends of a 3 x 5 field
WALLS = {(0, 0), (0, 1), (0, 3), (0, 4), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)}   # a corridor with one passing bay above the middle
def cells(): return [(r, c) for r in range(H) for c in range(W) if (r, c) not in WALLS]
CELLS = cells(); CI = {p: i for i, p in enumerate(CELLS)}; NC = len(CELLS)
def move(p, a):
    q = (p[0] + MOVES[a][0], p[1] + MOVES[a][1])
    return q if q in CI else p
def step(pos, acts, done):
    new = [pos[i] if done[i] else move(pos[i], acts[i]) for i in range(2)]
    crash = new[0] == new[1] or (new[0] == pos[1] and new[1] == pos[0])
    r = -10.0 if crash else -float(sum(1 for i in range(2) if not done[i]))
    nd = [done[i] or new[i] == GOALS[i] for i in range(2)]
    return new, r, nd, crash
def sidx(pos, done): return (CI[pos[0]] * NC + CI[pos[1]]) * 4 + done[0] * 2 + done[1]
NS = NC * NC * 4
def run(kind, episodes=20000, alpha=0.2, gamma=0.95, seed=0, T=30, curve_every=1000):
    rng = np.random.default_rng(seed)
    Q = np.zeros((NS, 25)) if kind == "joint" else [np.zeros((NS, 5)), np.zeros((NS, 5))]
    curve = []
    for e in range(episodes):
        eps = max(0.05, 1 - e / (0.6 * episodes)); pos, done = list(STARTS), [False, False]
        for t in range(T):
            s = sidx(pos, done)
            if kind == "joint":
                ja = rng.integers(25) if rng.random() < eps else rng.choice(np.flatnonzero(Q[s] == Q[s].max())); acts = [ja // 5, ja % 5]
            else:
                acts = [rng.integers(5) if rng.random() < eps else rng.choice(np.flatnonzero(Q[i][s] == Q[i][s].max())) for i in range(2)]
            pos, r, done, crash = step(pos, acts, done); s2 = sidx(pos, done); end = crash or all(done)
            if kind == "joint":
                Q[s, ja] += alpha * (r + (0 if end else gamma * Q[s2].max()) - Q[s, ja])
            else:
                for i in range(2): Q[i][s, acts[i]] += alpha * (r + (0 if end else gamma * Q[i][s2].max()) - Q[i][s, acts[i]])
            if end: break
        if (e + 1) % curve_every == 0: curve.append((e + 1, evaluate(kind, Q)))
    return Q, curve
def evaluate(kind, Q, T=30):
    pos, done = list(STARTS), [False, False]; path = [tuple(pos)]
    for t in range(T):
        s = sidx(pos, done)
        if kind == "joint": ja = int(Q[s].argmax()); acts = [ja // 5, ja % 5]
        else: acts = [int(Q[i][s].argmax()) for i in range(2)]
        pos, r, done, crash = step(pos, acts, done); path.append(tuple(pos))
        if crash: return dict(ok=False, crash=True, steps=t + 1, path=path)
        if all(done): return dict(ok=True, crash=False, steps=t + 1, path=path)
    return dict(ok=False, crash=False, steps=T, path=path)
if __name__ == "__main__":
    print(NC, "cells", NS, "states"); out = {}
    for kind in ("independent", "joint"):
        rs = []
        for seed in range(10):
            t = time.time(); Q, curve = run(kind, seed=seed); ev = evaluate(kind, Q)
            first = next((c[0] for c in curve if c[1]["ok"]), None)
            rs.append(dict(ok=ev["ok"], crash=ev["crash"], steps=ev["steps"], first_ok=first, secs=time.time() - t, path=[list(map(list, p)) for p in ev["path"]], curve=[(c[0], c[1]["ok"]) for c in curve]))
            print(kind, seed, ev["ok"], ev["crash"], ev["steps"], first, round(time.time() - t, 1), flush=True)
        out[kind] = rs
    json.dump(out, open("grid.json", "w"), indent=1)
