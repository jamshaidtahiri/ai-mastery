"""Lesson 67 experiment: a state graph with checkpoints. Crashes at random points, with and without checkpoints and idempotency keys;
an approval that waits across a restart; what a checkpoint costs."""
import sys, json, os, time, random, tempfile, sqlite3, statistics as stt
sys.path.insert(0, "/home/user/s11")
from s11kit import *
R = {}
def crasher(p, rng, stats):
    def crash(node, where):
        if rng.random() < p / 2: stats["crashes"] += 1; raise Crash(f"{where} {node}")
    return crash
def until_done(p, checkpoints, keys, seed):
    """Run the nightly check to the end, restarting after every crash. Returns duplicates, node runs and restarts."""
    rng = random.Random(seed); L = Ledger(keys=keys); stats = dict(crashes=0, nodes=0)
    g = nightly(L, keyed=keys, approve="yes")
    for name in list(g.nodes):                                   # count every time a node's work runs
        f = g.nodes[name]
        def counted(st, th, f=f): stats["nodes"] += 1; return f(st, th)
        g.nodes[name] = counted
    saver = Saver() if checkpoints else None
    while True:
        try: run_graph(g, dict(START_STATE), "night", saver, crash=crasher(p, rng, stats)); break
        except Crash: pass
    return dict(dup=L.duplicates(), nodes=stats["nodes"], crashes=stats["crashes"], refused=L.refused, done=len(L.done))
L0 = Ledger(); g0 = nightly(L0, approve="yes"); _, st0 = run_graph(g0, dict(START_STATE))
R["clean"] = dict(actions=len(L0.done), orders=sum(k == "order" for k, _ in L0.done))
cnt = dict(n=0); g1 = nightly(Ledger(), approve="yes")
for name in list(g1.nodes):
    f = g1.nodes[name]; g1.nodes[name] = (lambda st, th, f=f: (cnt.__setitem__("n", cnt["n"] + 1), f(st, th))[1])
run_graph(g1, dict(START_STATE)); R["clean"]["nodes"] = cnt["n"]
POL = [("no checkpoints", False, False), ("no checkpoints, keys", False, True), ("checkpoints", True, False), ("checkpoints and keys", True, True)]
R["crash"] = {}
for p in (0.01, 0.05, 0.10):
    R["crash"][str(p)] = {}
    for name, cp, k in POL:
        rs = [until_done(p, cp, k, seed=i) for i in range(2000)]
        R["crash"][str(p)][name] = dict(dup=round(stt.mean(r["dup"] for r in rs), 3), any_dup=round(sum(r["dup"] > 0 for r in rs) / len(rs), 3),
            nodes=round(stt.mean(r["nodes"] for r in rs), 2), crashes=round(stt.mean(r["crashes"] for r in rs), 2), max_nodes=max(r["nodes"] for r in rs))
json.dump(R, open("l67/r.json", "w"), indent=1)
# ---------- an approval that waits across a restart: the process stops while d2's order waits for a person
def approval(saver_kind, keys):
    L = Ledger(keys=keys); folder = tempfile.mkdtemp()
    asks = 0; out = []
    def fresh():                                     # a new process: a new graph and, for memory, an empty saver
        return nightly(L, keyed=keys), (Saver(folder=folder) if saver_kind == "file" else Saver())
    g, sv = fresh()
    status, st = run_graph(g, dict(START_STATE), "night", sv, interrupt_before={"order"}); asks += 1; out.append(st["drone"])
    g, sv = fresh()                                  # restart: everything in memory is gone
    status, st = run_graph(g, dict(START_STATE) if sv.get("night") is None else None, "night", sv, interrupt_before={"order"},
                           resume="yes" if sv.get("night") else None)
    while status == "waiting":
        asks += 1; out.append(st["drone"]); status, st = run_graph(g, None, "night", sv, interrupt_before={"order"}, resume="yes")
    return dict(asks=asks, asked_about=out, dup=L.duplicates(), orders=sum(k == "order" for k, _ in L.done), actions=len(L.done))
R["approval"] = {"checkpoint on disk": approval("file", False), "checkpoint in memory": approval("mem", False), "in memory, with keys": approval("mem", True)}
# ---------- what a checkpoint costs
def timeit(fn, n=2000):
    t = time.perf_counter()
    for i in range(n): fn(i)
    return (time.perf_counter() - t) / n * 1e6
st_mid = dict(st0, done=st0["done"][:3])
size = len(json.dumps(dict(state=st_mid, next="read", step=9)).encode())
d = tempfile.mkdtemp(); mem = Saver(); fs = Saver(folder=d); ff = Saver(folder=d, fsync=True)
db = sqlite3.connect(os.path.join(d, "cp.db")); db.execute("create table cp (thread text, step int, body text)")
def sq(i): db.execute("insert into cp values (?, ?, ?)", ("night", i, json.dumps(st_mid))); db.commit()
R["cost"] = dict(bytes=size, memory_us=round(timeit(lambda i: mem.put("night", st_mid, "read", i)), 1),
                 file_us=round(timeit(lambda i: fs.put("night", st_mid, "read", i)), 1),
                 file_fsync_us=round(timeit(lambda i: ff.put("night", st_mid, "read", i), 500), 1),
                 sqlite_us=round(timeit(sq, 500), 1))
node_us = timeit(lambda i: g0.nodes["decide"](dict(reading=dict(cycles=148, motor_temp=61, fault=None)), "t"), 20000)
R["cost"]["node_us"] = round(node_us, 2)
json.dump(R, open("l67/r.json", "w"), indent=1)
print(json.dumps(R, indent=1))
