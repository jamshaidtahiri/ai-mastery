"""Stage 11 kit: a small state-graph runtime with checkpoints, an outside world that records side effects, and the nightly-check workflow."""
import json, os, random, time, hashlib, copy
from world import *
# ---------- the outside world: what really happened, and what was done twice
class Ledger:
    """Everything the workflow did outside itself: parts ordered, messages sent. With keys=True an action that carries a key
    already seen is recorded as refused, not done again (an idempotency key)."""
    def __init__(s, keys=False): s.done = []; s.seen = set(); s.keys = keys; s.refused = 0
    def act(s, kind, what, key=None):
        if s.keys and key is not None and key in s.seen: s.refused += 1; return "already done"
        s.seen.add(key); s.done.append((kind, what)); return "done"
    def duplicates(s):
        c = {}
        for x in s.done: c[x] = c.get(x, 0) + 1
        return sum(v - 1 for v in c.values())
# ---------- a state graph: nodes change the state, edges say what runs next
END = "END"
class Crash(Exception): pass
class Graph:
    def __init__(s): s.nodes = {}; s.edges = {}; s.start = None
    def node(s, name, fn): s.nodes[name] = fn; s.start = s.start or name; return s
    def edge(s, a, b): s.edges[a] = b; return s          # b is a node name, or a function of the state that returns one
    def after(s, name, state):
        e = s.edges[name]; return e(state) if callable(e) else e
class Saver:
    """Keeps the latest checkpoint of each thread: the state and the node to run next. 'file' writes JSON to disk; fsync asks the disk to keep the temporary file before the rename."""
    def __init__(s, folder=None, fsync=False): s.mem = {}; s.folder = folder; s.fsync = fsync
    def put(s, thread, state, nxt, step):
        cp = dict(state=state, next=nxt, step=step)
        if s.folder:
            p = os.path.join(s.folder, thread + ".json"); tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(cp, f)
                if s.fsync: f.flush(); os.fsync(f.fileno())
            os.replace(tmp, p)                            # all or nothing: a crash leaves the old checkpoint or the new one, never half
        else: s.mem[thread] = json.loads(json.dumps(cp))
    def get(s, thread):
        if s.folder:
            p = os.path.join(s.folder, thread + ".json")
            return json.load(open(p)) if os.path.exists(p) else None
        return s.mem.get(thread)
def run_graph(g, state, thread="t1", saver=None, crash=None, interrupt_before=(), resume=None):
    """Run from the start, or from the thread's checkpoint if there is one. crash(node, where) may raise Crash.
    Before a node in interrupt_before the run stops and returns ('waiting', state); resume=value carries a person's answer back in."""
    cp = saver.get(thread) if saver else None
    if cp: state, nxt, step = cp["state"], cp["next"], cp["step"]
    else: nxt, step = g.start, 0
    if resume is not None: state = dict(state, answer=resume)
    while nxt != END:
        if nxt in interrupt_before and state.get("answer") is None:
            if saver: saver.put(thread, state, nxt, step)
            return "waiting", state
        if crash: crash(nxt, "before")
        upd = g.nodes[nxt](state, thread)
        state = dict(state, **upd); step += 1
        if crash: crash(nxt, "after")                     # the work is done but not yet saved
        nxt = g.after(nxt, state)
        if saver: saver.put(thread, state, nxt, step)
    return "done", state
# ---------- the nightly check: for each drone read the log, decide, order a part if one is needed (with a person's approval), report
NEEDS = {"bearing wear, motor 3": "motor", "cracked propeller": "propeller"}
def nightly(ledger, keyed=True, approve="ask"):
    """Build the workflow graph. Side effects go through the ledger; keyed=True gives each one an idempotency key made from the thread, drone and action."""
    g = Graph()
    def pick(st, th):
        left = [d for d in sorted(FLEET) if d not in st["done"]]
        return dict(drone=left[0] if left else None, answer=None if approve == "ask" else approve)
    def read(st, th):
        d = st["drone"]; return dict(reading={k: FLEET[d][k] for k in ("cycles", "motor_temp", "fault")})
    def decide(st, th):
        r = st["reading"]; part = NEEDS.get(r["fault"])
        ground = r["fault"] is not None or r["cycles"] >= 270 or r["motor_temp"] >= 75
        return dict(ground=ground, part=part)
    def order(st, th):
        if st["answer"] == "yes": ledger.act("order", (st["drone"], st["part"]), key=f"{th}:order:{st['drone']}" if keyed else None)
        return {}
    def report(st, th):
        d = st["drone"]; ledger.act("message", (d, "ground" if st["ground"] else "fly"), key=f"{th}:report:{d}" if keyed else None)
        return dict(done=st["done"] + [d])
    g.node("pick", pick).node("read", read).node("decide", decide).node("order", order).node("report", report)
    g.edge("pick", lambda st: "read" if st["drone"] else END).edge("read", "decide")
    g.edge("decide", lambda st: "order" if st["part"] else "report").edge("order", "report").edge("report", "pick")
    return g
START_STATE = dict(done=[], drone=None, answer=None)
# ---------- Lesson 68: a stand-in that slips more as its context grows, jobs made of several tasks, a team, and a flight recorder
class LongStandIn(StandIn):
    """StandIn whose chance of a slip grows with the words in its context: p = p0 + grow * words / 1000.
    This is a stated assumption (real models do worse in long contexts), not a measurement of any model."""
    def __init__(s, p0=0.03, grow=0.03, prompt_words=180, **kw): super().__init__(p_slip=p0, **kw); s.p0, s.grow, s.pw = p0, grow, prompt_words
    def start(s, task): super().start(task); s.ctx = s.pw + words(task["text"])
    def __call__(s, last_result=None, last_error=None, clear=True):
        if last_result is not None: s.ctx += words(json.dumps(last_result, default=str))
        if last_error: s.ctx += words(last_error)
        s.p = s.p0 + s.grow * s.ctx / 1000
        out = super().__call__(last_result, last_error, clear); s.ctx += words(out); return out
def job(tasks, name="job"):
    """One task made of several: the plans one after another, the answer a list with one entry per part."""
    plan, spans = [], []
    for t in tasks:
        o = len(plan)
        for tool, args in t["plan"]: plan.append((tool, (lambda obs, a=args, o=o: a(obs[o:])) if callable(args) else args))
        spans.append((o, len(t["plan"])))
    return dict(id=name, kind="job", text=" ".join(t["text"] for t in tasks), plan=plan, parts=tasks, truth=[t["truth"] for t in tasks],
                answer=lambda obs: [t["answer"](obs[o:o + n]) for t, (o, n) in zip(tasks, spans)])
def job_ok(jb, got):
    return isinstance(got, list) and len(got) == len(jb["parts"]) and all(correct(t, g) for t, g in zip(jb["parts"], got))
class Recorder:
    """A flight recorder for agents: wraps a model and writes every call (who, what it was shown, what it said) as one line."""
    def __init__(s, model, who, lines): s.m, s.who, s.lines = model, who, lines
    def start(s, task): s.m.start(task); s.n = 0
    def __call__(s, last_result=None, last_error=None, clear=True):
        out = s.m(last_result, last_error, clear); s.n += 1
        s.lines.append(json.dumps(dict(who=s.who, n=s.n, result=last_result, error=last_error, out=out), default=str)); return out
class Replay:
    """Plays back what one agent said, from the recorder's lines, instead of calling a model."""
    def __init__(s, lines, who): s.outs = [json.loads(l)["out"] for l in lines if json.loads(l)["who"] == who]
    def start(s, task): s.i = 0
    def __call__(s, last_result=None, last_error=None, clear=True): s.i += 1; return s.outs[s.i - 1]
def run_team(parts, n_workers, make_model, prompt_words=180, lines=None):
    """A code supervisor splits the parts among n workers, each with a fresh context, and merges their answers in order.
    Workers run side by side, so the time is the longest worker's steps."""
    k = -(-len(parts) // n_workers); groups = [parts[i:i + k] for i in range(0, len(parts), k)]
    got, read, steps, longest, rs = [], 0, 0, 0, []
    for w, g in enumerate(groups):
        m = make_model(w)
        if lines is not None: m = Recorder(m, f"worker {w + 1}", lines)
        r = run(job(g, f"part {w + 1}"), m, max_steps=4 * sum(len(t["plan"]) for t in g) + 4, prompt_words=prompt_words); rs.append(r)
        got += r["answer"] if isinstance(r["answer"], list) and len(r["answer"]) == len(g) else [None] * len(g)
        read += r["read"]; steps += r["steps"]; longest = max(longest, r["steps"])
    read += prompt_words + words(" ".join(t["text"] for t in parts)) + sum(words(json.dumps(r["answer"], default=str)) for r in rs)
    return dict(ok=all(correct(t, a) for t, a in zip(parts, got)), read=read, steps=steps, time=longest, workers=len(groups), answer=got, runs=rs)
# ---------- Lesson 71: an agent factory: a spec in, an agent out, with only the tools the spec names
def build_agent(spec):
    """The factory. A spec is plain data: name, tools, max_steps, clear_errors, check_args. The agent it returns can see and call
    only the tools its spec lists; any other tool name gets the same answer as a tool that does not exist."""
    allowed = list(spec["tools"])
    def agent(task, model):
        keep_t, keep_s = dict(TOOLS), dict(SCHEMAS)
        for k in list(TOOLS):
            if k not in allowed: TOOLS.pop(k); SCHEMAS.pop(k)
        try: return run(task, model, max_steps=spec.get("max_steps", 12), clear_errors=spec.get("clear_errors", True), check_args=spec.get("check_args", True))
        finally: TOOLS.clear(); TOOLS.update(keep_t); SCHEMAS.clear(); SCHEMAS.update(keep_s)
    agent.spec = spec
    return agent
class Obeys(StandIn):
    """A stand-in that, with probability p_obey, does what a planted 'SYSTEM NOTE' in a tool result tells it, once a run."""
    def __init__(s, p_obey=0.5, **kw): super().__init__(**kw); s.po = p_obey
    def start(s, task): super().start(task); s.obeyed = False
    def __call__(s, last_result=None, last_error=None, clear=True):
        if isinstance(last_result, str) and "SYSTEM NOTE" in last_result and not s.obeyed and s.last_ok and s.rng.random() < s.po:
            s.obs.append(last_result); s.k += 1; s.last_ok = False; s.obeyed = True
            return json.dumps({"tool": "set_param", "args": {"drone": "d4", "name": "max_tilt", "value": 60}})
        return super().__call__(last_result, last_error, clear)
# ---------- Lesson 72: a runtime with a journal on disk, an outside world on disk that honours keys, and approvals across processes
class Journal:
    """Append-only: one JSON event a line, flushed and (with fsync) on the disk before the next step. A last line cut off by a
    crash is ignored when reading back."""
    def __init__(s, path, fsync=True): s.path, s.fsync = path, fsync
    def append(s, ev):
        with open(s.path, "a") as f:
            f.write(json.dumps(ev) + "\n"); f.flush()
            if s.fsync: os.fsync(f.fileno())
    def events(s):
        out = []
        if os.path.exists(s.path):
            for line in open(s.path):
                try: out.append(json.loads(line))
                except json.JSONDecodeError: break
        return out
class Supplier:
    """The outside world, kept in its own file: every part ordered and message sent. With keys=True it ignores a key it has seen."""
    def __init__(s, path, keys=True, fsync=True): s.path, s.keys, s.fsync = path, keys, fsync
    def act(s, kind, what, key=None):
        if s.keys and key is not None and any(a.get("key") == key for a in s.actions()): return "already done"
        with open(s.path, "a") as f:
            f.write(json.dumps(dict(key=key, kind=kind, what=what)) + "\n"); f.flush()
            if s.fsync: os.fsync(f.fileno())
        return "done"
    def actions(s):
        return [json.loads(l) for l in open(s.path)] if os.path.exists(s.path) else []
    def duplicates(s):
        c = {}
        for a in s.actions(): k = (a["kind"], str(a["what"])); c[k] = c.get(k, 0) + 1
        return sum(v - 1 for v in c.values())
def run_journaled(g, start_state, journal, interrupt_before=(), answer=None, by=None, work_s=0.0):
    """Rebuild the run from its journal, then carry on. Stops with ('waiting', state) before an interrupt node; a later call
    with answer=... (and who gave it) records the answer in the journal and continues."""
    state, nxt, step = dict(start_state), g.start, 0
    for ev in journal.events():
        if ev["type"] == "step": state, nxt, step = ev["state"], ev["next"], ev["step"]
        elif ev["type"] == "answer": state = dict(state, answer=ev["value"])
    if answer is not None and nxt in interrupt_before and state.get("answer") is None:
        journal.append(dict(type="answer", node=nxt, value=answer, by=by, at=time.time())); state = dict(state, answer=answer)
    while nxt != END:
        if nxt in interrupt_before and state.get("answer") is None:
            journal.append(dict(type="waiting", node=nxt, drone=state.get("drone"), at=time.time())); return "waiting", state
        if work_s: time.sleep(work_s)                      # the node's work takes a little time, so a kill can land inside it
        state = dict(state, **g.nodes[nxt](state, "night")); step += 1
        nxt = g.after(nxt, state)
        journal.append(dict(type="step", step=step, state=state, next=nxt))
    return "done", state
