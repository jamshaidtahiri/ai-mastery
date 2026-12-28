import sys, json, time, statistics as st; sys.path.insert(0, "/home/user/s9"); sys.path.insert(0, "/home/user/s10")
from rk import load, build_chunks, chunk_fixed, BM25
import world
D, Q = load(); C = build_chunks(D, chunk_fixed, size=200); bm = BM25([c["text"] for c in C]); world.use_search(C, bm)
T = world.make_tasks(Q); R = {"tasks": len(T), "kinds": dict(__import__("collections").Counter(t["kind"] for t in T))}
REPS = 200
# 1. success by number of calls, with clear error messages, bare ones, and the no-recovery prediction (1 - p)^(n+1)
by = {}
for clear in (True, False):
    m = world.StandIn(p_slip=0.10, seed=60)
    for t in T:
        if t["kind"] == "search": continue
        n = len(t["plan"])
        for _ in range(REPS):
            r = world.run(t, m, clear_errors=clear); by.setdefault((clear, n), []).append(r)
R["by_calls"] = {str(n): dict(clear=round(st.mean(r["ok"] for r in by[(True, n)]), 3), bare=round(st.mean(r["ok"] for r in by[(False, n)]), 3),
                 no_recovery=round(0.9 ** (n + 1), 3), steps=round(st.mean(r["steps"] for r in by[(True, n)]), 2), runs=len(by[(True, n)]))
                 for n in sorted({k[1] for k in by})}
# 2. overall at four slip rates
R["by_slip"] = {}
for p in (0.0, 0.05, 0.10, 0.20):
    m = world.StandIn(p_slip=p, seed=61); rs = [world.run(t, m) for t in T for _ in range(50)]
    R["by_slip"][str(p)] = dict(ok=round(st.mean(r["ok"] for r in rs), 3), steps=round(st.mean(r["steps"] for r in rs), 2), read=round(st.mean(r["read"] for r in rs)))
# search tasks alone with a perfect model: retrieval is the limit
m = world.StandIn(p_slip=0.0, seed=1); rs = [world.run(t, m) for t in T if t["kind"] == "search"]
R["search_perfect"] = f"{sum(r['ok'] for r in rs)} of {len(rs)}"
# 3. a model that gets stuck repeating itself: what the step budget does
stuck = dict(repeat=1.0)
for cap in (6, 12, 50):
    m = world.StandIn(p_slip=0.10, slips=stuck, sticky=0.9, seed=62); rs = [world.run(t, m, max_steps=cap) for t in T for _ in range(50)]
    R.setdefault("stuck", {})[str(cap)] = dict(ok=round(st.mean(r["ok"] for r in rs), 3), budget=round(st.mean(r["stopped"] == "budget" for r in rs), 3),
                                               steps=round(st.mean(r["steps"] for r in rs), 2), read=round(st.mean(r["read"] for r in rs)), read_max=max(r["read"] for r in rs))
# 4. words read: the whole conversation every step, against reading only what is new (a cache)
m = world.StandIn(p_slip=0.0, seed=1); rows = []
for t in T:
    if t["kind"] == "aggregate" and t["id"].endswith("-0"):
        r = world.run(t, m)
        rows.append(dict(calls=len(t["plan"]), steps=r["steps"], read=r["read"], context=r["context"]))
R["growth"] = rows
# loop overhead per step, measured
m = world.StandIn(p_slip=0.10, seed=63); t0 = time.perf_counter(); n = 0
for t in T:
    if t["kind"] != "search":
        for _ in range(100): n += world.run(t, m)["steps"]
R["loop_us_per_step"] = round((time.perf_counter() - t0) / n * 1e6, 1)
# an example trace
m = world.StandIn(p_slip=0.35, seed=7)
for t in T:
    if t["id"] == "left-d3":
        for s in range(30):
            r = world.run(t, m)
            if any(k in ("not JSON", "bad args", "tool error") for k, _ in r["trace"]) and r["ok"]: R["example"] = dict(task=t["text"], trace=[[k, v] for k, v in r["trace"]], ok=r["ok"]); break
json.dump(R, open("/home/user/s10/l60/r.json", "w"), indent=1, default=str); print(json.dumps(R, indent=0, default=str)[:3000])
