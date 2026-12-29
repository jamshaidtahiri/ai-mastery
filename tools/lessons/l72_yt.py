YT = [
(3, "where to resume",
 "Write `resume_point(events)`: read a journal's events in order and return the state, the node to run next and the step number from the last \"step\" event, as a tuple. With no step events, return (None, \"pick\", 0). This is the first thing `run_journaled` does after a restart.",
'''def resume_point(events):
    state, nxt, step = None, "pick", 0
    for ev in events:
        ...
    return state, nxt, step

print(resume_point(j.events())[1:], resume_point(j.events()[:7])[1:], resume_point([]))''',
'''try:
    evs = j.events()
    a = resume_point(evs); b = resume_point(evs[:7]); c = resume_point([])
    w = [e for e in evs[:7] if e["type"] == "step"][-1]
    if a[1:] == ("END", len(evs)) and b == (w["state"], w["next"], w["step"]) and c == (None, "pick", 0):
        print(f"Right: after 7 lines the run resumes at '{b[1]}', step {b[2]}; after the whole journal there is nothing left to do. Only the last complete line matters for where; every line matters for the record.")
    else:
        print(f"Not yet: got {b[1:]} for the first 7 lines. Inside the loop: if ev['type'] == 'step': state, nxt, step = ev['state'], ev['next'], ev['step'].")
except (TypeError, KeyError, IndexError):
    print("Not yet: return a tuple of three.")''',
'''def resume_point(events):
    state, nxt, step = None, "pick", 0
    for ev in events:
        if ev["type"] == "step":
            state, nxt, step = ev["state"], ev["next"], ev["step"]
    return state, nxt, step'''),
(5, "what was done twice",
 "Write `twice(actions)`: from the supplier's list of actions (dicts with `kind` and `what`), a dict mapping each action done more than once, written as `kind what`, to how many times it was done. Then look at one night with neither journal nor keys.",
'''def twice(actions):
    count = {}
    for a in actions:
        k = a["kind"] + " " + " ".join(map(str, a["what"]))
        ...
    return {k: n for k, n in count.items() if n > 1}

d = tempfile.mkdtemp(); s = Supplier(os.path.join(d, "s.jsonl"), keys=False)
for a in [("order", ("d2", "motor")), ("message", ("d1", "fly")), ("order", ("d2", "motor"))]: s.act(*a)
print(twice(s.actions()))''',
'''try:
    acts = [dict(kind="order", what=["d2", "motor"]), dict(kind="message", what=["d1", "fly"]), dict(kind="order", what=["d2", "motor"]), dict(kind="order", what=["d2", "motor"]), dict(kind="message", what=["d3", "fly"])]
    if twice(acts) == {"order d2 motor": 3} and twice([]) == {}:
        print("Right: d2's motor three times, everything else once. The supplier's own file is the only honest witness: the agent's journal shows what it meant to do, the supplier's what happened.")
    else:
        print(f"Not yet: got {twice(acts)!r}; want {{'order d2 motor': 3}}. Inside the loop: count[k] = count.get(k, 0) + 1.")
except (TypeError, KeyError):
    print("Not yet: return a dict.")''',
'''def twice(actions):
    count = {}
    for a in actions:
        k = a["kind"] + " " + " ".join(map(str, a["what"]))
        count[k] = count.get(k, 0) + 1
    return {k: n for k, n in count.items() if n > 1}'''),
(7, "a journal nobody can rewrite",
 "Write `sign_line(ev, key)`, the HMAC-SHA256 hex digest of `json.dumps(ev, sort_keys=True)`, and `first_bad(lines, key)`: for a list of (event, signature) pairs, the index of the first whose signature does not match, or None. The check forges an \"answer: yes\" line and expects you to find it.",
'''import hmac, hashlib
def sign_line(ev, key):
    return ...
def first_bad(lines, key):
    for i, (ev, sig) in enumerate(lines):
        ...
    return None

KEY = b"kept-by-the-runtime-only"
signed = [(e, sign_line(e, KEY)) for e in Journal(jp).events()]
print(len(signed), "lines signed; first bad:", first_bad(signed, KEY))''',
'''import hmac, hashlib
try:
    KEY = b"kept-by-the-runtime-only"
    evs = Journal(jp).events(); signed = [(e, sign_line(e, KEY)) for e in evs]
    want = hmac.new(KEY, json.dumps(evs[0], sort_keys=True).encode(), hashlib.sha256).hexdigest()
    forged = signed[:3] + [(dict(type="answer", node="order", value="yes", by="nobody"), "0" * 64)] + signed[3:]
    changed = list(signed); changed[5] = (dict(changed[5][0], step=99), changed[5][1])
    if signed[0][1] == want and first_bad(signed, KEY) is None and first_bad(forged, KEY) == 3 and first_bad(changed, KEY) == 5:
        print("Right: the forged answer is line 3 and the changed step line 5; the runtime stops there and asks a person instead of resuming. Fail closed: never fall back to starting over.")
    else:
        print("Not yet. sign_line returns hmac.new(key, json.dumps(ev, sort_keys=True).encode(), hashlib.sha256).hexdigest(); first_bad returns i when not hmac.compare_digest(sign_line(ev, key), sig).")
except (TypeError, AttributeError):
    print("Not yet: sign_line must return a hex string.")''',
'''def sign_line(ev, key):
    return hmac.new(key, json.dumps(ev, sort_keys=True).encode(), hashlib.sha256).hexdigest()
def first_bad(lines, key):
    for i, (ev, sig) in enumerate(lines):
        if not hmac.compare_digest(sign_line(ev, key), sig):
            return i
    return None'''),
]
