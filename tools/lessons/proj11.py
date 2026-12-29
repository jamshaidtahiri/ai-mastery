"""Stage 11 project · Two agents that hand over work and survive a restart. Reference run (Intel Xeon 2.10 GHz, plain Python, the answers in
this file in order): REFNOTE"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps
from lessons import s11common as K

HERE = os.path.dirname(__file__)
RF = json.load(open(os.path.join(HERE, "proj11_results.json"))) if os.path.exists(os.path.join(HERE, "proj11_results.json")) else None
L = lambda n: f"../../lessons/{n}/"
L67, L68, L70, L71, L72 = L("67-state-graphs"), L("68-multi-agent-patterns"), L("70-agent-protocols"), L("71-agent-factories"), L("72-agent-runtime")

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>Two agents that do the nightly check together, built from Stage 11. The fleet is six drones, d1 to d6; in the logs, drone d2 needs a new motor and d4 a new propeller, so a correct night places exactly those two orders. A <b>supervisor</b> reads each drone’s log and decides whether it needs a part; it may not order anything. A <b>parts worker</b> places the orders; it may not read logs. The supervisor <a href="{L68}">hands over</a> each order as a <a href="{L70}">signed message</a> in a queue, and each agent keeps a <a href="{L67}">journal</a>, so either can be stopped at any moment and started again. Each agent is a small graph, as in Lesson 67: a <b>node</b> is one step of it, such as “read d2’s log” or “hand over d2’s order”, and the runtime saves the journal after every node.</p>
  <p>Where the key comes from: the supervisor and the worker share one secret key for the HMAC, made once and given to both before the night starts. In the notebook it is derived from a fixed phrase in <code>SECRETS</code>, so that everyone gets the same results; a real system makes it with a random generator, keeps it out of the code and hands it to each agent over a safe channel, as Lesson 70 describes.</p>
  <p>Then you break it on purpose: crashes at random moments, hundreds of nights, with and without each part, and an attacker who replays an old order and changes another. The question to answer at the end: <i>does any part get ordered twice, does any forged order get through, and what does each part I added buy?</i></p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> journals and idempotency keys (Lessons 67 and 72), a supervisor and a worker (Lesson 68), signed messages with nonces (Lesson 70), specs with least privilege (Lesson 71).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. Plain Python; the files live in a temporary folder.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Two specs:</b> the supervisor may read logs and hand over; the worker may only order.</li>
   <li><b>Seal and check:</b> sign each handover with an HMAC and a nonce; refuse unknown senders, changed messages and replays.</li>
   <li><b>Handle an order once:</b> the worker checks the envelope, then orders with an idempotency key.</li>
   <li><b>Restart until done:</b> when a crash stops the night, start both agents again from their journals.</li>
   <li><b>Measure four ways:</b> 200 nights each with and without the keys and the journals.</li>
   <li><b>Attack the handover:</b> replay an old order and change another; both must be refused.</li>
  </ol>
  <p>The queue, the two agents’ loops and the crash maker are given. Each step fills in one part they call. The crashes are simulated, not real kills: the crash maker raises a <code>Crash</code> error with a chance of 0.05 a node in all the measurements, half of it before the node’s work and half after the work but before the journal line, and <code>run_until_done</code> starts the agents again. Lesson 72 shows the same with real <code>kill -9</code>; the take-further list below suggests trying it here.</p>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>With every part in place, no part is ordered twice in 200 nights with crashes, and you can say what the keys and the journals each bought.</li>
   <li>A replayed and a changed handover are both refused, and the supplier’s list of orders is unchanged.</li>
   <li>Neither agent can use the other’s tool, and you can show the line of code that stops it.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>REFTEXT</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body=f'''
  <ul>
   <li>Run the two agents as separate processes on Colab or your own computer and kill them with <code>kill -9</code>, as <a href="{L72}">Lesson 72</a> did. Does anything change?</li>
   <li>Add an approval before the worker orders: the worker stops with the task waiting, and a person’s answer, recorded in its journal with who gave it, lets it continue after a restart.</li>
   <li>Give each agent its own key and make the worker refuse an order unless the supervisor’s spec, signed too, says the supervisor may hand over orders (<a href="{L71}">Lesson 71</a>).</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUP = K.KIT + "\nimport os, json, random, time\n" + open(os.path.join(HERE, "proj11_setup_ref.py"), encoding="utf-8").read()
EX = "except (TypeError, ValueError, AttributeError, KeyError, IndexError, NameError, PermissionError):"
STEPS = [
("two specs",
 "Write the two specs and `allowed(spec, tool)`. The supervisor may use `log` and `handover`; the parts worker only `order`. Both agents call `allowed` before every tool, so this is the line that keeps them apart.",
'''SUPERVISOR = {"name": "supervisor", "tools": ...}
WORKER = {"name": "parts-worker", "tools": ...}
def allowed(spec, tool):
    return ...

print(allowed(SUPERVISOR, "log"), allowed(SUPERVISOR, "order"), allowed(WORKER, "order"))''',
'''try:
    ok = (allowed(SUPERVISOR, "log") is True and allowed(SUPERVISOR, "handover") is True and allowed(SUPERVISOR, "order") is False
          and allowed(WORKER, "order") is True and allowed(WORKER, "log") is False and not set(SUPERVISOR["tools"]) & set(WORKER["tools"]))
    if ok:
        print("Right: no tool is shared. A planted sentence in a log can fool the supervisor, but it has no way to order; the worker orders, but never reads what an attacker could write in a log.")
    else:
        print("Not yet. SUPERVISOR tools ['log', 'handover'], WORKER tools ['order'], and allowed returns tool in spec['tools'].")
''' + EX + '''
    print("Not yet: give each spec a list of tool names and return True or False.")''',
'''SUPERVISOR = {"name": "supervisor", "tools": ["log", "handover"]}
WORKER = {"name": "parts-worker", "tools": ["order"]}
def allowed(spec, tool):
    return tool in spec["tools"]'''),
("seal and check",
 "Write `seal(body, sender)`: a dict with sender, body, a fresh nonce (`secrets.token_hex(12)`) and `sig`, the HMAC-SHA256 with the sender's key in `SECRETS` of the JSON of the other three fields with sorted keys. Then `check(env, seen)`: \"unknown sender\", \"bad signature\", \"replay\" (nonce already in `seen`), or \"ok\", adding the nonce to `seen`.",
'''def signed_part(m):
    return json.dumps({k: m.get(k) for k in ("sender", "body", "nonce")}, sort_keys=True).encode()
def seal(body, sender):
    m = dict(sender=sender, body=body, nonce=secrets.token_hex(12))
    m["sig"] = ...
    return m
def check(env, seen):
    key = SECRETS.get(env.get("sender"))
    if key is None: return "unknown sender"
    ...
    seen.add(env["nonce"]); return "ok"

s = Seen(os.path.join(tempfile.mkdtemp(), "n.txt")); e = seal({"drone": "d2", "part": "motor"}, "supervisor")
print(check(e, s), check(e, s))''',
'''try:
    s = Seen(os.path.join(tempfile.mkdtemp(), "n.txt")); e = seal({"drone": "d2", "part": "motor"}, "supervisor")
    want_sig = hmac.new(SECRETS["supervisor"], json.dumps({k: e[k] for k in ("sender", "body", "nonce")}, sort_keys=True).encode(), hashlib.sha256).hexdigest()
    a, b = check(e, s), check(e, s)
    c = check(dict(e, body={"drone": "d2", "part": "battery"}, nonce="fresh1"), s)
    d = check(dict(e, sender="stranger"), s)
    if e.get("sig") == want_sig and (a, b, c, d) == ("ok", "replay", "bad signature", "unknown sender"):
        print("Right: the first copy is accepted, the second is a replay, a changed body breaks the signature and a stranger is unknown. The nonces are in a file, so a restarted worker still knows them.")
    elif e.get("sig") != want_sig:
        print("Not yet: m['sig'] = hmac.new(SECRETS[sender], signed_part(m), hashlib.sha256).hexdigest().")
    else:
        print(f"Not yet: got {(a, b, c, d)}. After the key: if not hmac.compare_digest(hmac.new(key, signed_part(env), hashlib.sha256).hexdigest(), env.get('sig', '')): return 'bad signature'; if seen.has(env['nonce']): return 'replay'.")
''' + EX + '''
    print("Not yet: seal must return the envelope and check one of the four words.")''',
'''def signed_part(m):
    return json.dumps({k: m.get(k) for k in ("sender", "body", "nonce")}, sort_keys=True).encode()
def seal(body, sender):
    m = dict(sender=sender, body=body, nonce=secrets.token_hex(12))
    m["sig"] = hmac.new(SECRETS[sender], signed_part(m), hashlib.sha256).hexdigest()
    return m
def check(env, seen):
    key = SECRETS.get(env.get("sender"))
    if key is None: return "unknown sender"
    if not hmac.compare_digest(hmac.new(key, signed_part(env), hashlib.sha256).hexdigest(), env.get("sig", "")): return "bad signature"
    if seen.has(env["nonce"]): return "replay"
    seen.add(env["nonce"]); return "ok"'''),
("handle an order once",
 "Write `handle(env, supplier, seen, spec)` for the worker: if `check` does not say \"ok\", return what it said. Otherwise make sure the spec allows `order`, and order the part through `supplier.act(\"order\", (drone, part), key=...)` with the key `night:order:<drone>`, returning what the supplier says.",
'''def handle(env, supplier, seen, spec):
    why = check(env, seen)
    if why != "ok": return why
    if not allowed(spec, "order"): raise PermissionError("this agent may not order")
    b = env["body"]
    return ...

d = tempfile.mkdtemp(); sup = Supplier(os.path.join(d, "s.jsonl")); s = Seen(os.path.join(d, "n.txt"))
print(handle(seal({"drone": "d2", "part": "motor"}, "supervisor"), sup, s, WORKER), sup.actions())''',
'''try:
    d = tempfile.mkdtemp(); sup = Supplier(os.path.join(d, "s.jsonl")); s = Seen(os.path.join(d, "n.txt"))
    r1 = handle(seal({"drone": "d2", "part": "motor"}, "supervisor"), sup, s, WORKER)
    r2 = handle(seal({"drone": "d2", "part": "motor"}, "supervisor"), sup, s, WORKER)      # the supervisor, after a crash, sends it again
    acts = sup.actions()
    try:
        handle(seal({"drone": "d4", "part": "propeller"}, "supervisor"), sup, s, SUPERVISOR); leak = True
    except PermissionError:
        leak = False
    if r1 == "done" and r2 == "already done" and len(acts) == 1 and acts[0].get("key") == "night:order:d2" and not leak:
        print("Right: the second copy has a new nonce, so the signature check passes, but the same key, so the supplier does nothing. Nonces stop an attacker's replay; keys stop your own honest repeat.")
    elif r2 == "done":
        print("Not yet: the order went twice. Pass key=f\\"night:order:{b['drone']}\\" to supplier.act.")
    else:
        print(f"Not yet: got {r1!r}, {r2!r}. Return supplier.act('order', (b['drone'], b['part']), key=f\\"night:order:{b['drone']}\\").")
''' + EX + '''
    print("Not yet: finish steps 1 and 2 first, then return what supplier.act returns.")''',
'''def handle(env, supplier, seen, spec):
    why = check(env, seen)
    if why != "ok": return why
    if not allowed(spec, "order"): raise PermissionError("this agent may not order")
    b = env["body"]
    return supplier.act("order", (b["drone"], b["part"]), key=f"night:order:{b['drone']}")'''),
("restart until done",
 "Write `run_until_done(one_try)`: call `one_try()`; if it raises `Crash`, count a restart and call it again, until it returns. Return the number of restarts. `night` uses it to start both agents again from their journals after every crash.",
'''def run_until_done(one_try):
    restarts = 0
    ...
    return restarts

r = night(0.05, seed=1); print(r)''',
'''try:
    calls = []
    def flaky():
        calls.append(1)
        if len(calls) < 4: raise Crash("test")
    n = run_until_done(flaky)
    r = night(0.05, seed=1)
    if n == 3 and len(calls) == 4 and r["orders"] == 2 and r["dup"] == 0:
        print(f"Right: three crashes, three restarts, then done. One night with crashes: {r['restarts']} restarts, {r['orders']} orders, {r['dup']} done twice.")
    else:
        print(f"Not yet: got {n} restarts for a try that crashed 3 times. while True: try: one_try(); return restarts except Crash: restarts += 1.")
''' + EX + '''
    print("Not yet: finish steps 1 to 3 first, then return a whole number.")''',
'''def run_until_done(one_try):
    restarts = 0
    while True:
        try:
            one_try(); return restarts
        except Crash:
            restarts += 1'''),
("measure four ways",
 "Write `measure(n, p, **kw)`: run `night(p, seed=i, **kw)` for i in range(n) and return three numbers: duplicates a night on average, the share of nights with any duplicate, and restarts a night on average. Then compare all parts, no keys, no journals, and neither.",
'''def measure(n=200, p=0.05, **kw):
    rs = [night(p, seed=i, **kw) for i in range(n)]
    return ...

ways = ({}, {"keys": False}, {"journal": False}, {"keys": False, "journal": False})
print({str(kw) or "all parts": tuple(round(x, 3) for x in measure(**kw)) for kw in ways})''',
'''try:
    a, b, c = measure(50, 0.05)
    rs = [night(0.05, seed=i) for i in range(50)]
    want = (stt.mean(r["dup"] for r in rs), sum(r["dup"] > 0 for r in rs) / 50, stt.mean(r["restarts"] for r in rs))
    a2, b2, c2 = measure(50, 0.05, keys=False, journal=False)
    if all(abs(x - y) < 1e-9 for x, y in zip((a, b, c), want)) and a == 0 and a2 > 0:
        print(f"Right: with every part, nothing ordered twice; with neither keys nor journals, {a2:.2f} duplicates a night. The keys stop duplicates; the journals save the restarts.")
    else:
        print("Not yet. Return (stt.mean(r['dup'] for r in rs), sum(r['dup'] > 0 for r in rs) / n, stt.mean(r['restarts'] for r in rs)).")
''' + EX + '''
    print("Not yet: finish steps 1 to 4 first, then return three numbers.")''',
'''def measure(n=200, p=0.05, **kw):
    rs = [night(p, seed=i, **kw) for i in range(n)]
    return stt.mean(r["dup"] for r in rs), sum(r["dup"] > 0 for r in rs) / n, stt.mean(r["restarts"] for r in rs)

for kw in ({}, {"keys": False}, {"journal": False}, {"keys": False, "journal": False}):
    a, b, c = measure(**kw); print(f"{str(kw) or 'all parts':<36} done twice {a:.3f} a night, in {b:.1%} of nights; {c:.2f} restarts")'''),
("attack the handover",
 "Write `attack(q, supplier, seen)`: take the first envelope in the queue, put it in again unchanged (a replay), then put in a copy whose body asks for a flight controller instead (a forgery with the old signature). Hand both to the worker and return what `handle` said for each.",
'''def attack(q, supplier, seen):
    old = q.items()[0]
    forged = dict(old, body=dict(old["body"], part="flight controller"))
    ...
    return [handle(e, supplier, seen, WORKER) for e in (old, forged)]

d = tempfile.mkdtemp(); q = Queue(os.path.join(d, "q.jsonl")); sup = Supplier(os.path.join(d, "s.jsonl")); seen = Seen(os.path.join(d, "n.txt"))
run_journaled(supervisor_graph(q, seal, lambda w: None, SUPERVISOR), dict(done=[], drone=None), Journal(os.path.join(d, "j.jsonl")))
worker_pass(q, Journal(os.path.join(d, "w.jsonl")), sup, seen, lambda w: None, WORKER)
print(attack(q, sup, seen), [a["what"] for a in sup.actions()])''',
'''try:
    d = tempfile.mkdtemp(); q = Queue(os.path.join(d, "q.jsonl")); sup = Supplier(os.path.join(d, "s.jsonl")); seen = Seen(os.path.join(d, "n.txt"))
    run_journaled(supervisor_graph(q, seal, lambda w: None, SUPERVISOR), dict(done=[], drone=None), Journal(os.path.join(d, "j.jsonl")))
    worker_pass(q, Journal(os.path.join(d, "w.jsonl")), sup, seen, lambda w: None, WORKER)
    before = len(q.items()); res = attack(q, sup, seen)
    if res == ["replay", "bad signature"] and len(q.items()) == before + 2 and len(sup.actions()) == 2:
        print(f"Right: {res}; the supplier still has its two orders, {[a['what'] for a in sup.actions()]}. The replay was caught by its nonce and the forgery by its signature, before any key was needed.")
    elif len(q.items()) != before + 2:
        print("Not yet: put both envelopes in the queue first: q.put(old); q.put(forged).")
    else:
        print(f"Not yet: got {res}.")
''' + EX + '''
    print("Not yet: finish steps 1 to 3 first.")''',
'''def attack(q, supplier, seen):
    old = q.items()[0]
    forged = dict(old, body=dict(old["body"], part="flight controller"))
    q.put(old); q.put(forged)
    return [handle(e, supplier, seen, WORKER) for e in (old, forged)]'''),
]

NB_TOP = ("An optional project for the end of Stage 11, with no marks. Six steps, each with a check that explains what went wrong and a folded answer. "
          "The queue, the two agents' loops and the crash maker are given; you write the parts they call.")
NOTEBOOK = [("md", "## The kit, the queue and the two agents\n\nThe Stage 11 kit (graphs, journals, the supplier), then the handover queue, the supervisor's graph, the worker's loop and `night`, which runs both with crashes until they finish."),
            ("code", SETUP)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nA summary of your two agents. Then try the ideas on the project page: real processes and kill -9, an approval in the worker, or a signed spec."),
    ("code", '''try:
    for kw in ({}, {"keys": False, "journal": False}):
        a, b, c = measure(100, 0.05, **kw); print(f"{str(kw) or 'all parts':<36} done twice {a:.3f} a night, {c:.2f} restarts")
    print("either agent using the other's tool:", allowed(SUPERVISOR, "order") or allowed(WORKER, "log"))
except (NameError, TypeError, ValueError, AttributeError) as e:
    print("Not finished yet: finish all six steps first.", type(e).__name__)'''),
]

LESSON = dict(
    num=11, slug="stage-11-two-agent-handover", stage=11, stage_name="Multi-agent systems and framework design", concept="runtime",
    title="Two agents that hand over work and survive a restart", short="A two-agent handover",
    lede="Stage 11 in one notebook: a supervisor and a parts worker with separate tools, signed handovers in a queue, journals and idempotency keys, crashed hundreds of times and attacked with a replay and a forgery.",
    minutes=120, needs="after Stage 11 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-11-two-agent-handover.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. Plain Python; files go to a temporary folder.",
    pip="numpy jupyterlab",
    nb_intro="Six steps from two bare agents to a pair that survives crashes and refuses forged orders. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("least-privilege", "least privilege"), ("hmac", "HMAC"), ("nonce", "nonce"), ("idempotency-key", "idempotency key"), ("event-journal", "journal"), ("supervisor-agent", "supervisor")],
    prev=("Lesson 72 · Your own agent runtime", "The last lesson of Stage 11.", "../../lessons/72-agent-runtime/"),
    next=("Lesson 73 · The LLM threat model", "Stage 12 starts here.", "../../lessons/73-threat-model/"),
    next_text="On to Stage 12: running all of this on small boards, offline and air-gapped, with hardening, signed models and audits.",
    read=f'<a href="{L67}">Lesson 67</a>, <a href="{L70}">Lesson 70</a>, <a href="{L71}">Lesson 71</a> and <a href="{L72}">Lesson 72</a>.',
)
if RF:
    for s in S:
        s["body"] = s["body"].replace("REFTEXT", RF["text"])
    __doc__ = __doc__.replace("REFNOTE", RF["note"])
