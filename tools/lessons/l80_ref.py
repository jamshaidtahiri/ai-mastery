"""Lesson 80 experiment: four kinds of log against five kinds of tampering; costs of appending and checking; Merkle inclusion proofs (RFC 6962)."""
import json, hashlib, hmac, time, os, random, statistics as st, copy, math
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.exceptions import InvalidSignature
rng = random.Random(80)
H = lambda b: hashlib.sha256(b).hexdigest()
def event(i):
    return {"n": i, "t": f"2026-12-29T10:{i // 60 % 60:02d}:{i % 60:02d}Z", "who": rng.choice(["mechanic", "planner", "commander"]),
            "tool": rng.choice(["log", "parts", "set_param", "order"]), "decision": rng.choice(["allow", "deny: not in role", "ask a person: no"]),
            "args_sha256": H(str(rng.random()).encode())[:16]}
def line(e): return json.dumps(e, sort_keys=True, separators=(",", ":"))
KEY = os.urandom(32); SK = ed25519.Ed25519PrivateKey.generate(); PK = SK.public_key()
def build(kind, events):
    out, prev = [], "0" * 64
    for e in events:
        e = dict(e)
        if kind in ("chain", "chain+hmac", "chain+signed head"):
            e["prev"] = prev
            body = line(e)
            prev = hmac.new(KEY, body.encode(), "sha256").hexdigest() if kind == "chain+hmac" else H(body.encode())
            e["h"] = prev
        out.append(e)
    head = None
    if kind == "chain+signed head": head = {"count": len(out), "last": prev}; head["sig"] = SK.sign(line({"count": len(out), "last": prev}).encode()).hex()
    return out, head
def verify(kind, log, head):
    if kind == "plain": return True
    prev = "0" * 64
    for e in log:
        if e.get("prev") != prev: return False
        body = line({k: v for k, v in e.items() if k != "h"})
        want = hmac.new(KEY, body.encode(), "sha256").hexdigest() if kind == "chain+hmac" else H(body.encode())
        if e.get("h") != want: return False
        prev = e["h"]
    if kind == "chain+signed head":
        try: PK.verify(bytes.fromhex(head["sig"]), line({"count": head["count"], "last": head["last"]}).encode())
        except InvalidSignature: return False
        if head["count"] != len(log) or head["last"] != prev: return False
    return True
def rechain(kind, log):
    """What an attacker who can write the file does after an edit: recompute every later hash. They do not have KEY or SK."""
    prev = "0" * 64
    for e in log:
        e["prev"] = prev
        body = line({k: v for k, v in e.items() if k != "h"})
        e["h"] = prev = (hmac.new(os.urandom(32), body.encode(), "sha256").hexdigest() if kind == "chain+hmac" else H(body.encode()))
    return log
def flip(d): return "deny: not in role" if d == "allow" else "allow"
ATT = {
 "change one entry": lambda L: L.__setitem__(40, {**L[40], "decision": flip(L[40]["decision"])}),
 "delete one entry": lambda L: L.pop(40),
 "swap two entries": lambda L: L.__setitem__(slice(40, 42), [L[41], L[40]]),
 "change one, recompute hashes": "rechain",
 "cut off the last 10": lambda L: L.__delitem__(slice(-10, None)),
}
EV = [event(i) for i in range(100)]
R = {"tamper": {}}
for kind in ("plain", "chain", "chain+hmac", "chain+signed head"):
    row = {}
    for name, f in ATT.items():
        log, head = build(kind, EV); log = copy.deepcopy(log)
        if f == "rechain":
            log[40]["decision"] = flip(log[40]["decision"])
            if kind != "plain": rechain(kind, log)
        else: f(log)
        row[name] = "caught" if not verify(kind, log, head) else "missed"
    R["tamper"][kind] = row; print(kind, row)
# ---------- costs: appending, with and without forcing to disk; verifying the whole chain
N = 100_000; EVN = [event(i) for i in range(N)]
for kind in ("plain", "chain", "chain+hmac"):
    t = time.perf_counter(); log, _ = build(kind, EVN); dt = time.perf_counter() - t
    t = time.perf_counter(); ok = verify(kind, log, None); dv = time.perf_counter() - t
    R.setdefault("cost", {})[kind] = dict(append_us=round(dt / N * 1e6, 2), verify_all_s=round(dv, 3), ok=ok)
t = time.perf_counter()
for _ in range(1000): s = SK.sign(b"x" * 80)
R["cost"]["sign_head_us"] = round((time.perf_counter() - t) / 1000 * 1e6, 1)
def disk(every):
    p = "/home/user/s12/l80/audit.log"; f = open(p, "w"); t = time.perf_counter(); n = 2000
    for i in range(n):
        f.write(line(EVN[i]) + "\n")
        if (i + 1) % every == 0: f.flush(); os.fsync(f.fileno())
    f.flush(); os.fsync(f.fileno()); f.close(); return round((time.perf_counter() - t) / n * 1e6, 1)
R["disk_us_per_entry"] = {f"fsync every {e}": disk(e) for e in (1, 10, 100)}
print(R["cost"], R["disk_us_per_entry"])
# ---------- Merkle tree, RFC 6962 hashing
def lh(d): return hashlib.sha256(b"\x00" + d).digest()
def nh(a, b): return hashlib.sha256(b"\x01" + a + b).digest()
def mth(leaves):
    if len(leaves) == 1: return lh(leaves[0])
    k = 1 << (len(leaves) - 1).bit_length() - 1
    return nh(mth(leaves[:k]), mth(leaves[k:]))
def path(m, leaves):
    if len(leaves) == 1: return []
    k = 1 << (len(leaves) - 1).bit_length() - 1
    return path(m, leaves[:k]) + [("R", mth(leaves[k:]))] if m < k else path(m - k, leaves[k:]) + [("L", mth(leaves[:k]))]
def check(leaf, proof, root):
    h = lh(leaf)
    for side, s in proof: h = nh(h, s) if side == "R" else nh(s, h)
    return h == root
mk = {}
for n in (8, 1000, 100_000):
    leaves = [line(e).encode() for e in EVN[:n]]
    t = time.perf_counter(); root = mth(leaves); tb = time.perf_counter() - t
    m = n // 3; pr = path(m, leaves)
    t = time.perf_counter()
    for _ in range(1000): ok = check(leaves[m], pr, root)
    tv = (time.perf_counter() - t) / 1000
    bad = check(leaves[m].replace(b"allow", b"deny!"), pr, root) if b"allow" in leaves[m] else check(leaves[m] + b" ", pr, root)
    mk[n] = dict(proof_hashes=len(pr), proof_bytes=len(pr) * 32, log2=round(math.log2(n), 1), verify_us=round(tv * 1e6, 1), build_s=round(tb, 3), ok=ok, changed_leaf=bad)
    print(n, mk[n])
R["merkle"] = mk
# worked example: 4 leaves
four = [b"A", b"B", b"C", b"D"]
R["four"] = dict(root=mth(four).hex()[:16], path_C=[(s, h.hex()[:8]) for s, h in path(2, four)], lh_C=lh(b"C").hex()[:8], lh_D=lh(b"D").hex()[:8])
json.dump(R, open("r.json", "w"), indent=1); print(R["four"])
