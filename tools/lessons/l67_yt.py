YT = [
(3, "send it once",
 "Write `send_once(seen, key)`: if `key` is already in the set `seen`, return \"already done\"; otherwise add it and return \"done\". This is what the supplier does with an idempotency key. The demo sends d2's order, crashes, and sends it again.",
'''def send_once(seen, key):
    ...

seen = set()
print(send_once(seen, "night:order:d2"))   # the order goes
print(send_once(seen, "night:order:d2"))   # the same order again after a crash''',
'''try:
    s = set(); a = [send_once(s, k) for k in ["night:order:d2", "night:order:d2", "night:order:d4", "night:report:d2", "night:order:d4"]]
    if a == ["done", "already done", "done", "done", "already done"] and s == {"night:order:d2", "night:order:d4", "night:report:d2"}:
        print("Right: a repeat with the same key does nothing, and a different key still goes. The key names the action, so it must be the same on every retry: thread, step and drone, never the time.")
    elif a[0] == "done" and a[1] == "done":
        print("Not yet: the second call went through too. Check `if key in seen:` first, and add the key only when you act.")
    else:
        print(f"Not yet: got {a}. Return \\"already done\\" for a key in seen; otherwise seen.add(key) and return \\"done\\".")
except (TypeError, AttributeError):
    print("Not yet: return one of the two strings.")''',
'''def send_once(seen, key):
    if key in seen:
        return "already done"
    seen.add(key)
    return "done"'''),
(7, "write all or nothing",
 "Write `atomic_write(path, obj)`: dump `obj` as JSON to `path + \".tmp\"`, then `os.replace` it over `path`. The check writes a good checkpoint, then tries to save one that fails halfway through (a set cannot be turned into JSON) and looks at what is left on disk.",
'''import os, json, tempfile
def atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    ...

p = os.path.join(tempfile.mkdtemp(), "night.json")
atomic_write(p, {"next": "order", "step": 11})
print(open(p).read() if os.path.exists(p) else "night.json is not there yet")''',
'''import os, json, tempfile
try:
    p = os.path.join(tempfile.mkdtemp(), "night.json")
    atomic_write(p, {"next": "order", "step": 11})
    first = json.load(open(p)) if os.path.exists(p) else None
    try:
        atomic_write(p, {"next": "report", "step": 12, "bad": {1, 2}})   # json.dump writes part of it, then fails
    except TypeError:
        pass
    after = open(p).read() if os.path.exists(p) else ""
    try:
        ok = first == {"next": "order", "step": 11} and json.loads(after) == first
    except ValueError:
        ok = False
    if ok:
        print("Right: the failed save left the old checkpoint whole. Only the .tmp file is half written, and the next save replaces it. Writing straight to night.json would have left half a file that no restart can read.")
    elif first is None:
        print("Not yet: night.json was never written. After the with-block, call os.replace(tmp, path).")
    else:
        print(f"Not yet: after the failed save night.json holds {after[:40]!r}. Write to tmp first and replace only after json.dump has finished.")
except (TypeError, ValueError):
    print("Not yet: write the JSON to tmp, then os.replace(tmp, path).")''',
'''def atomic_write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)'''),
(9, "sign a checkpoint",
 "Write `sign(cp, secret)` and `verify(cp, sig, secret)` with Python's `hmac`: the signature is `hmac.new(secret, text, hashlib.sha256).hexdigest()` of `json.dumps(cp, sort_keys=True)`. Then change the saved answer from None to \"yes\", as an attacker would, and see that verify refuses it.",
'''import hmac, hashlib, json
def sign(cp, secret):
    text = json.dumps(cp, sort_keys=True).encode()
    return ...

def verify(cp, sig, secret):
    return hmac.compare_digest(sign(cp, secret), sig)

key = b"kept-only-by-the-runtime"
cp = {"state": {"drone": "d2", "part": "motor", "answer": None}, "next": "order", "step": 11}
sig = sign(cp, key)
print(verify(cp, sig, key))
cp["state"]["answer"] = "yes"     # someone edits the file
print(verify(cp, sig, key))''',
'''import hmac, hashlib, json, copy
try:
    k = b"kept-only-by-the-runtime"; c = {"state": {"drone": "d2", "part": "motor", "answer": None}, "next": "order", "step": 11}
    s = sign(c, k); t = copy.deepcopy(c); t["state"]["answer"] = "yes"
    same = sign({"step": 11, "next": "order", "state": {"answer": None, "part": "motor", "drone": "d2"}}, k) == s
    want = hmac.new(k, json.dumps(c, sort_keys=True).encode(), hashlib.sha256).hexdigest()
    if s == want and verify(c, s, k) and not verify(t, s, k) and not verify(c, s, b"a guessed key") and same:
        print("Right: a changed answer, or the wrong secret, gives a different signature, so the runtime refuses to resume. sort_keys makes the same checkpoint sign the same way whatever order its fields are in. Keep the secret out of the checkpoint folder and out of the state.")
    elif isinstance(s, str) and s == want:
        print("Not yet: sign is right, but verify should compare with hmac.compare_digest(sign(cp, secret), sig).")
    else:
        print("Not yet. Return hmac.new(secret, text, hashlib.sha256).hexdigest().")
except (TypeError, AttributeError):
    print("Not yet: sign must return the hex digest, a string.")''',
'''def sign(cp, secret):
    text = json.dumps(cp, sort_keys=True).encode()
    return hmac.new(secret, text, hashlib.sha256).hexdigest()'''),
]
