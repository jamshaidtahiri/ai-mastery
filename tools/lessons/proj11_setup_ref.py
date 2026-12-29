import tempfile, hmac, hashlib, secrets, statistics as stt
from collections import Counter
SECRETS = {"supervisor": hashlib.sha256(b"course key for the supervisor").digest()}   # a real system keeps keys out of code
class Queue:
    """The handover: a file of envelopes, one JSON line each, that the supervisor writes and the worker reads."""
    def __init__(s, path): s.path = path
    def put(s, env):
        with open(s.path, "a") as f: f.write(json.dumps(env) + "\n"); f.flush()
    def items(s): return [json.loads(l) for l in open(s.path)] if os.path.exists(s.path) else []
def crasher(p, rng, stats):
    def crash(where):
        if rng.random() < p / 2: stats["crashes"] += 1; raise Crash(where)
    return crash
def supervisor_graph(queue, seal, crash, spec):
    """The supervisor: for each drone read the log and decide; when a part is needed, hand an order to the parts worker. It never orders."""
    g = Graph()
    def use(tool):
        if not allowed(spec, tool): raise PermissionError(f"{spec['name']} may not use {tool}")
    def pick(st, th):
        left = [d for d in sorted(FLEET) if d not in st["done"]]; return dict(drone=left[0] if left else None)
    def read(st, th):
        use("log"); d = st["drone"]; return dict(reading={k: FLEET[d][k] for k in ("cycles", "motor_temp", "fault")})
    def decide(st, th): return dict(part=NEEDS.get(st["reading"]["fault"]))
    def handover(st, th):
        use("handover"); queue.put(seal({"to": "parts-worker", "task": "order", "drone": st["drone"], "part": st["part"]}, "supervisor")); return {}
    def finish(st, th): return dict(done=st["done"] + [st["drone"]])
    for name, fn in (("pick", pick), ("read", read), ("decide", decide), ("handover", handover), ("finish", finish)):
        def wrapped(st, th, fn=fn, name=name):
            crash("before " + name); out = fn(st, th); crash("after " + name); return out     # 'after': done, not yet in the journal
        g.node(name, wrapped)
    g.edge("pick", lambda st: "read" if st["drone"] else END).edge("read", "decide")
    g.edge("decide", lambda st: "handover" if st["part"] else "finish").edge("handover", "finish").edge("finish", "pick")
    return g
def worker_pass(queue, journal, supplier, seen, crash, spec):
    """The parts worker: handle every envelope not yet marked done in its own journal."""
    done = {e["i"] for e in journal.events() if e["type"] == "done"}
    for i, env in enumerate(queue.items()):
        if i in done: continue
        crash("worker before"); handle(env, supplier, seen, spec); crash("worker after")
        journal.append(dict(type="done", i=i))
class Seen:
    """The worker's list of nonces it has seen, kept in a file so a restart does not forget them."""
    def __init__(s, path): s.path = path
    def has(s, n): return os.path.exists(s.path) and n in open(s.path).read().split()
    def add(s, n):
        with open(s.path, "a") as f: f.write(n + "\n")
def night(p, seed, keys=True, journal=True):
    """One night of the two agents, with crashes at chance p a node and restarts until both are done."""
    d = tempfile.mkdtemp(); rng = random.Random(seed); stats = dict(crashes=0)
    q = Queue(os.path.join(d, "queue.jsonl")); sup = Supplier(os.path.join(d, "supplier.jsonl"), keys=keys)
    seen = Seen(os.path.join(d, "nonces.txt")); jw = Journal(os.path.join(d, "worker.jsonl"), fsync=False)
    js_path = os.path.join(d, "supervisor.jsonl"); restarts = run_until_done(lambda: one_try(p, rng, stats, q, sup, seen, jw, js_path, journal))
    return dict(dup=sup.duplicates(), orders=sum(a["kind"] == "order" for a in sup.actions()), restarts=restarts, handovers=len(q.items()))
def one_try(p, rng, stats, q, sup, seen, jw, js_path, journal):
    if not journal:
        for path in (js_path, jw.path):
            if os.path.exists(path): os.remove(path)
    crash = crasher(p, rng, stats)
    run_journaled(supervisor_graph(q, seal, crash, SUPERVISOR), dict(done=[], drone=None), Journal(js_path, fsync=False))
    worker_pass(q, jw, sup, seen, crash, WORKER)
print("Ready: Queue, Seen, supervisor_graph, worker_pass and night are defined. Each step below fills in one part they use.")
