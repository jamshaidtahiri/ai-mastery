"""Lesson 69 experiment: who does which task, by contract net or by the best assignment; first-price and second-price (Vickrey) auctions;
majority voting with independent and with shared mistakes; fake voters (a Sybil attack)."""
import json, math, random, itertools, time, statistics as stt
import numpy as np
R = {}
# ---------- 1. six drones, six survey fields: cost = flight to the field and back, plus a charge for a worn battery
def instance(rng, n=6):
    drones = [(rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0, 1)) for _ in range(n)]     # x, y, battery wear 0..1
    fields = [(rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(1, 4)) for _ in range(n)]     # x, y, survey time
    return [[2 * math.dist(d[:2], f[:2]) + f[2] * (1 + d[2]) for f in fields] for d in drones]   # cost[drone][field]
def contract_net(C, order=None):
    """The manager announces each field in turn; every free drone bids its cost; the lowest bid wins the contract."""
    n = len(C); free = set(range(n)); total = 0; msgs = 0; who = {}
    for f in (order or range(n)):
        bids = {d: C[d][f] for d in free}; msgs += 1 + len(bids) + 1        # announce, bids, award
        d = min(bids, key=bids.get); who[f] = d; total += C[d][f]; free.remove(d)
    return total, msgs, who
def best(C):
    n = len(C); return min(sum(C[p[f]][f] for f in range(n)) for p in itertools.permutations(range(n)))
rng = random.Random(69); gaps = []; gaps_hard = []; opt_hits = 0; msgs = []
for i in range(1000):
    C = instance(rng); b = best(C); t, m, _ = contract_net(C); msgs.append(m)
    gaps.append(t / b - 1); opt_hits += abs(t - b) < 1e-9
    hard = sorted(range(6), key=lambda f: -(sorted(C[d][f] for d in range(6))[1] - min(C[d][f] for d in range(6))))   # the field with most to lose first
    gaps_hard.append(contract_net(C, hard)[0] / b - 1)
R["alloc"] = dict(runs=1000, gap_mean=round(stt.mean(gaps), 4), gap_p90=round(sorted(gaps)[900], 4), gap_max=round(max(gaps), 4), optimal=opt_hits / 1000,
                  gap_hard_mean=round(stt.mean(gaps_hard), 4), msgs=msgs[0])
# one worked example for the page
C = instance(random.Random(3)); t, m, who = contract_net(C); b = best(C)
R["example"] = dict(cost=[[round(x, 1) for x in row] for row in C], cn_total=round(t, 1), best=round(b, 1), cn_who={str(k): v for k, v in who.items()})
# ---------- 2. a reverse auction for one task: the lowest cost should win. Five rivals bid their true costs.
def profit(markup, rule, trials=20000, seed=1):
    rng = random.Random(seed); s = 0.0
    for _ in range(trials):
        mine = rng.uniform(10, 20); rivals = [rng.uniform(10, 20) for _ in range(5)]
        bid = mine * (1 + markup); low = min(rivals)
        if bid < low: s += (bid if rule == "first" else low) - mine      # paid my bid, or the second-lowest bid
    return s / trials
R["auction"] = {rule: {f"{m:.2f}": round(profit(m, rule), 4) for m in (-0.05, 0.0, 0.02, 0.05, 0.08, 0.12, 0.2)} for rule in ("first", "second")}
# efficiency when everyone shades in a first-price auction by a private, different amount: does the cheapest drone still win?
rng = random.Random(2); eff = {"first": 0, "second": 0}; extra = {"first": [], "second": []}
for _ in range(20000):
    costs = [rng.uniform(10, 20) for _ in range(6)]; shade = [rng.uniform(0.0, 0.15) for _ in range(6)]
    fb = [c * (1 + s) for c, s in zip(costs, shade)]; w = min(range(6), key=lambda i: fb[i])
    eff["first"] += w == costs.index(min(costs)); extra["first"].append(costs[w] - min(costs))
    eff["second"] += 1; extra["second"].append(0.0)                        # truthful bids: the cheapest always wins
R["efficiency"] = {k: dict(cheapest_won=round(eff[k] / 20000, 4), extra_cost=round(stt.mean(extra[k]), 3)) for k in eff}
# ---------- 3. voting: k agents, each right with probability p; with probability rho they all copy one shared answer
def vote(k, p=0.7, rho=0.0, fakes=0, trials=20000, seed=5, opts=4):
    rng = random.Random(seed); right = 0
    for _ in range(trials):
        shared = 0 if rng.random() < p else rng.randrange(1, opts)          # option 0 is the right one
        votes = [shared if rng.random() < rho else (0 if rng.random() < p else rng.randrange(1, opts)) for _ in range(k)] + [1] * fakes
        cnt = [votes.count(o) for o in range(opts)]; top = max(cnt)
        right += rng.choice([o for o in range(opts) if cnt[o] == top]) == 0   # a tie is broken at random
    return right / trials
R["vote"] = {f"{rho}": {str(k): round(vote(k, rho=rho), 4) for k in (1, 3, 5, 9, 15, 31)} for rho in (0.0, 0.3, 0.6)}
R["sybil"] = {str(k): {str(f): round(vote(k, fakes=f), 4) for f in (0, 1, 2, 4, 8)} for k in (5, 9, 15)}
# ---------- edge: how long the best assignment takes as the fleet grows
from scipy.optimize import linear_sum_assignment
R["timing"] = {}
for n in (6, 50, 200, 1000):
    Cn = np.random.default_rng(n).uniform(0, 30, (n, n)); ts = []
    for _ in range(5): t0 = time.perf_counter(); linear_sum_assignment(Cn); ts.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); contract_net(Cn.tolist()); tc = time.perf_counter() - t0
    R["timing"][str(n)] = dict(hungarian_ms=round(sorted(ts)[2] * 1000, 3), contract_net_ms=round(tc * 1000, 3), messages=n * (n + 3) // 2 + n)
t0 = time.perf_counter(); best(instance(random.Random(9))); R["timing"]["brute6_ms"] = round((time.perf_counter() - t0) * 1000, 2)
json.dump(R, open("l69/r.json", "w"), indent=1); print(json.dumps(R, indent=1))
