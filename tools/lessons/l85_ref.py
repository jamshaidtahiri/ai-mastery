"""Lesson 85 experiment: the service of app.py measured: password hashing cost, token checks, clearance filtering, status-code tests,
rate limiting, and a real local HTTP server's latency."""
import sys, json, time, threading, statistics as st, hashlib, secrets, urllib.request, urllib.error; sys.path.insert(0, "/home/user/s13")
from s13kit import *
import numpy as np
exec(open("app.py").read())
R = {"machine": "Intel Xeon 2.10 GHz, 4 cores"}
# ---------- password hashing: what one guess costs
def timeit(fn, n):
    ts = []
    for _ in range(n): t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    return round(st.median(ts), 2)
salt = secrets.token_bytes(16)
R["sha256_us"] = round(timeit(lambda: [hashlib.sha256(salt + b"hunter2").digest() for _ in range(1000)], 20), 2)   # ms for 1,000 = microseconds each
ph = {
      "PBKDF2-HMAC-SHA256, 600,000 rounds": timeit(lambda: hashlib.pbkdf2_hmac("sha256", b"hunter2", salt, 600_000), 5),
      "scrypt, N = 2^17, r = 8, p = 1 (128 MiB)": timeit(lambda: hashlib.scrypt(b"hunter2", salt=salt, **SCRYPT), 5)}
try:
    import argon2
    hasher = argon2.PasswordHasher(time_cost=2, memory_cost=19 * 1024, parallelism=1)
    ph["Argon2id, 19 MiB, 2 passes, 1 lane"] = timeit(lambda: hasher.hash("hunter2"), 5); R["argon2_cffi"] = __import__("importlib.metadata").metadata.version("argon2-cffi")
except ImportError: pass
R["hash_ms"] = ph
# ---------- tokens
DUMMY = hash_password("not-a-real-password")
USERS = {"amna": dict(pw=hash_password("correct horse"), role="reader"), "bilal": dict(pw=hash_password("battery staple"), role="analyst"),
         "sara": dict(pw=hash_password("admin pass phrase"), role="admin")}
t = make_token("amna", ttl=900, now=1000)
body, sig = t.split(".")
forged = b64(json.dumps(dict(u="sara", exp=99999)).encode()) + "." + sig
R["tokens"] = {"good": read_token(t, now=1500), "expired": read_token(t, now=2000), "tampered body": read_token(forged, now=1500),
               "bad signature": read_token(body + "." + sig[:-2] + "AA", now=1500), "garbage": read_token("x.y.z", now=1500)}
# ---------- clearance: where the filter goes
VOCAB = set(bm.idf); STEMS = {w[:5] for w in VOCAB}
def unknown(query): return [w for w in set(tokens(query)) if w[:5] not in STEMS]
def make_answer(mode):
    def fn(query, clearance):
        allow = (lambda c: doc_clearance(c["doc"]) <= clearance) if mode == "inside search" else None
        if unknown(query): return dict(refused=True, cites=[], text="")
        idx, sc = search(query, 5, allow=allow)
        if mode == "after search": idx = [i for i in idx if doc_clearance(C[i]["doc"]) <= clearance]
        if not idx or float(sc[idx[0]]) / max(1, len(set(tokens(query)))) < 1.5: return dict(refused=True, cites=[], text="")
        cands = [(sent_score(query, s) - 0.01 * r, s, C[i]["id"]) for r, i in enumerate(idx) for s in sentences(C[i]["text"])]
        cands.sort(key=lambda x: -x[0]); best = cands[0][0] if cands else 0
        keep = [c for c in cands[:3] if c[0] >= 0.5 * best]
        return dict(refused=False, text=" ".join(c[1] for c in keep), cites=list(dict.fromkeys(c[2] for c in keep)))
    return fn
cl = {}
for mode in ("no filter", "after search", "inside search"):
    fn = make_answer(mode); rows = {"open": [0, 0, 0], "restricted": [0, 0, 0]}; leaks = 0
    for q in Q:
        r = fn(q["question"], 0); kind = "restricted" if doc_clearance(q["doc"]) else "open"
        leaks += sum(doc_clearance(c.split("#")[0]) for c in r["cites"])
        rows[kind][0] += 1; rows[kind][1] += (not r["refused"]) and has(r["text"], q); rows[kind][2] += r["refused"]
    cl[mode] = dict(leaked_citations=leaks, open=rows["open"], restricted=rows["restricted"])
R["clearance"] = cl
# ---------- status codes: every case the service must get right
svc = Service(USERS, make_answer("inside search"))
def call(method, path, tok=None, body=b"", now=None):
    h = {"Authorization": "Bearer " + tok} if tok else {}
    return svc.handle(method, path, h, body, now=now)[0]
T0 = time.time()
good = svc.handle("POST", "/login", {}, json.dumps(dict(user="amna", password="correct horse")).encode())[1]["token"]
adm = svc.handle("POST", "/login", {}, json.dumps(dict(user="sara", password="admin pass phrase")).encode())[1]["token"]
ask = json.dumps(dict(question=Q[0]["question"])).encode()
cases = [("ask without signing in", lambda: call("POST", "/ask", None, ask), 401),
         ("wrong password", lambda: svc.handle("POST", "/login", {}, json.dumps(dict(user="amna", password="nope")).encode())[0], 401),
         ("unknown user", lambda: svc.handle("POST", "/login", {}, json.dumps(dict(user="zz", password="nope")).encode())[0], 401),
         ("forged token", lambda: call("POST", "/ask", forged, ask), 401),
         ("expired token", lambda: call("POST", "/ask", make_token("amna", ttl=-1), ask), 401),
         ("reader asks", lambda: call("POST", "/ask", good, ask), 200),
         ("reader opens the audit page", lambda: call("GET", "/audit", good), 403),
         ("admin opens the audit page", lambda: call("GET", "/audit", adm), 200),
         ("body of 5,000 bytes", lambda: call("POST", "/ask", good, b"x" * 5000), 413),
         ("broken JSON", lambda: call("POST", "/ask", adm, b"{not json"), 400),
         ("unknown page", lambda: call("GET", "/nothing", adm), 404)]
res = []
for name, fn, want in cases:
    got = fn(); res.append(dict(case=name, want=want, got=got, ok=got == want))
# rate limit: 20 requests in the same second from one user
svc2 = Service(USERS, make_answer("inside search")); tk = make_token("bilal")
codes = [svc2.handle("POST", "/ask", {"Authorization": "Bearer " + tk}, ask, now=5000.0)[0] for _ in range(20)]
later = svc2.handle("POST", "/ask", {"Authorization": "Bearer " + tk}, ask, now=5001.0)[0]
R["rate"] = dict(ok=codes.count(200), limited=codes.count(429), one_second_later=later)
res.append(dict(case="20 asks in one second (bucket of 5, 2 a second)", want="5 × 200, 15 × 429", got=f"{codes.count(200)} × 200, {codes.count(429)} × 429", ok=codes.count(200) == 5))
# escaping: a passage holding markup is shown as text, never run
R["page_uses_textContent"] = "a.textContent=" in PAGE and "innerHTML" not in PAGE
R["tests"] = res
# ---------- a real server on this machine
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
svc3 = Service(USERS, make_answer("inside search"))
for b in svc3.buckets.values(): pass
class H(BaseHTTPRequestHandler):
    def _go(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY: code, out = 413, {"error": "request too large"}
        else: code, out = svc3.handle(method, self.path, dict(self.headers), self.rfile.read(n))
        data = out.encode() if isinstance(out, str) else json.dumps(out).encode()
        self.send_response(code); self.send_header("Content-Type", "text/html; charset=utf-8" if isinstance(out, str) else "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self): self._go("GET")
    def do_POST(self): self._go("POST")
    def log_message(self, *a): pass
srv = ThreadingHTTPServer(("127.0.0.1", 0), H); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
def req(path, body=None, tok=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method="POST" if body is not None else "GET")
    if tok: r.add_header("Authorization", "Bearer " + tok)
    t0 = time.perf_counter()
    try: code = urllib.request.urlopen(r).status
    except urllib.error.HTTPError as e: code = e.code
    return code, (time.perf_counter() - t0) * 1000
login = [req("/login", json.dumps(dict(user="amna", password="correct horse")).encode())[1] for _ in range(5)]
toks = {u: make_token(u) for u in USERS}
for u in USERS: svc3.buckets[u] = Bucket(rate=1e9, size=1e9)       # no limit for the timing runs
seq = [req("/ask", json.dumps(dict(question=Q[i % 60]["question"])).encode(), toks["bilal"]) for i in range(300)]
par = []
def worker(w):
    for i in range(50): par.append(req("/ask", json.dumps(dict(question=Q[(w * 50 + i) % 60]["question"])).encode(), toks["bilal"]))
ths = [threading.Thread(target=worker, args=(w,)) for w in range(8)]; t0 = time.perf_counter(); [t.start() for t in ths]; [t.join() for t in ths]; wall = time.perf_counter() - t0
def pct(xs, p): xs = sorted(xs); return round(xs[int(p * (len(xs) - 1))], 2)
R["latency"] = dict(login_ms_median=round(st.median(login), 1), ask_1_client=dict(p50=pct([x[1] for x in seq], .5), p95=pct([x[1] for x in seq], .95)),
                    ask_8_clients=dict(p50=pct([x[1] for x in par], .5), p95=pct([x[1] for x in par], .95), per_second=round(len(par) / wall, 1)),
                    all_200=all(c == 200 for c, _ in seq + par))
srv.shutdown()
json.dump(R, open("r.json", "w"), indent=1); print(json.dumps(R, indent=1))
