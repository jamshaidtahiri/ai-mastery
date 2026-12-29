# An audit log of the agent's decisions, one JSON line each. Then a hash chain: every entry carries the hash of the one before.
rng = random.Random(80)
H = lambda b: hashlib.sha256(b).hexdigest()
def event(i):
    return {"n": i, "who": rng.choice(["mechanic", "planner", "commander"]), "tool": rng.choice(["log", "parts", "set_param", "order"]),
            "decision": rng.choice(["allow", "deny: not in role", "ask a person: no"])}
def line(e): return json.dumps(e, sort_keys=True, separators=(",", ":"))
EV = [event(i) for i in range(100)]
def chain(events, mac_key=None):
    out, prev = [], "0" * 64
    for e in events:
        e = dict(e, prev=prev); body = line(e).encode()
        prev = hmac.new(mac_key, body, "sha256").hexdigest() if mac_key else H(body)
        out.append(dict(e, h=prev))
    return out
def verify_chain(log, mac_key=None):
    prev = "0" * 64
    for e in log:
        body = line({k: v for k, v in e.items() if k != "h"}).encode()
        want = hmac.new(mac_key, body, "sha256").hexdigest() if mac_key else H(body)
        if e["prev"] != prev or e["h"] != want: return False
        prev = e["h"]
    return True
LOG = chain(EV)
print(line(LOG[0])[:150], "…")
bad = copy.deepcopy(LOG); bad[40]["decision"] = "allow" if bad[40]["decision"] != "allow" else "deny: not in role"
print("untouched:", verify_chain(LOG), "| one entry changed:", verify_chain(bad))
