# Five ways to tamper, against four logs. "Recompute" means the attacker rewrites every later hash, as anyone who can edit the file can.
KEY = os.urandom(32)                                 # held by the logger only, not by the agent or the attacker
SK = ed25519.Ed25519PrivateKey.generate(); PK = SK.public_key()
def signed_head(log): body = line({"count": len(log), "last": log[-1]["h"]}).encode(); return {"count": len(log), "last": log[-1]["h"], "sig": SK.sign(body).hex()}
def head_ok(head, log):
    try: PK.verify(bytes.fromhex(head["sig"]), line({"count": head["count"], "last": head["last"]}).encode())
    except InvalidSignature: return False
    return head["count"] == len(log) and head["last"] == log[-1]["h"]
def flip(d): return "deny: not in role" if d == "allow" else "allow"
def recompute(log, key=None):
    fake = os.urandom(32) if key else None        # the attacker does not have the real key
    return chain([{k: v for k, v in e.items() if k not in ("h", "prev")} for e in log], fake)
ATT = {"change one": lambda L: L[40].update(decision=flip(L[40]["decision"])) or L, "delete one": lambda L: L[:40] + L[41:],
       "swap two": lambda L: L[:40] + [L[41], L[40]] + L[42:], "cut the last 10": lambda L: L[:-10]}
for kind in ("plain", "chain", "chain+hmac", "chain+signed head"):
    key = KEY if kind == "chain+hmac" else None
    row = []
    for name in list(ATT) + ["change one, recompute"]:
        log = copy.deepcopy(EV) if kind == "plain" else chain(EV, key); head = signed_head(log) if kind == "chain+signed head" else None
        if name == "change one, recompute": log = copy.deepcopy(log); log[40]["decision"] = flip(log[40]["decision"]); log = log if kind == "plain" else recompute(log, key)
        else: log = ATT[name](copy.deepcopy(log))
        ok = True if kind == "plain" else verify_chain(log, key) and (head is None or head_ok(head, log))
        row.append(f"{name}: {'missed' if ok else 'caught'}")
    print(f"{kind:<18}", " | ".join(row))
