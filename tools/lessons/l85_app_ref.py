# ---------- the service: passwords, sessions, roles, limits, and the ask handler (standard library only)
import hashlib, hmac, secrets, time, json, html, base64
SCRYPT = dict(n=2 ** 17, r=8, p=1, maxmem=256 * 1024 * 1024, dklen=32)      # OWASP Password Storage Cheat Sheet's scrypt setting
import sys
LAB = sys.platform == "emscripten"      # the browser lab: smaller settings so it stays quick; never use them on a server
def kdf(pw, salt):
    if not LAB: return hashlib.scrypt(pw.encode(), salt=salt, **SCRYPT)
    try: return hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 12, r=8, p=1, dklen=32)
    except (AttributeError, ValueError):
        h = salt + pw.encode()
        for _ in range(20000): h = hmac.new(salt, h, hashlib.sha256).digest()   # a slow stand-in for the lab only
        return h
def hash_password(pw, salt=None):
    salt = salt or secrets.token_bytes(16)
    return salt.hex() + "$" + kdf(pw, salt).hex()
def check_password(pw, stored):
    salt, h = stored.split("$")
    return hmac.compare_digest(kdf(pw, bytes.fromhex(salt)).hex(), h)
KEY = secrets.token_bytes(32)                      # the server's signing key; kept out of the code and out of logs
def b64(b): return base64.urlsafe_b64encode(b).decode().rstrip("=")
def unb64(s): return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
def make_token(user, ttl=900, now=None):
    body = b64(json.dumps(dict(u=user, exp=int((now or time.time()) + ttl))).encode())
    return body + "." + b64(hmac.new(KEY, body.encode(), hashlib.sha256).digest())
def read_token(tok, now=None):
    """The user name if the token is ours and not expired, else None."""
    try:
        body, sig = tok.split(".")
        if not hmac.compare_digest(sig, b64(hmac.new(KEY, body.encode(), hashlib.sha256).digest())): return None
        d = json.loads(unb64(body))
        return d["u"] if d["exp"] > (now or time.time()) else None
    except Exception:
        return None
ROLES = {"reader": dict(clearance=0, can=("ask",)), "analyst": dict(clearance=1, can=("ask",)), "admin": dict(clearance=1, can=("ask", "audit"))}
def doc_clearance(doc_id): return 1 if int(doc_id[1:3]) > 30 else 0        # Lessons 31 to 50 are "restricted" in this exercise, 1 to 30 "open"
class Bucket:
    """Token bucket (Lesson 78): `rate` requests a second on average, bursts up to `size`."""
    def __init__(self, rate=2.0, size=5): self.rate, self.size, self.t, self.left = rate, size, None, size
    def take(self, now):
        if self.t is not None: self.left = min(self.size, self.left + (now - self.t) * self.rate)
        self.t = now
        if self.left >= 1: self.left -= 1; return True
        return False
MAX_BODY = 2000
class Service:
    def __init__(self, users, answer_fn):
        self.users = users; self.answer_fn = answer_fn; self.buckets = {}; self.log = []
    def handle(self, method, path, headers, body=b"", now=None):
        """One HTTP request as plain values in, (status, json or html) out, so it can be tested without a network."""
        now = now or time.time()
        if len(body) > MAX_BODY: return 413, {"error": "request too large"}
        if method == "GET" and path == "/": return 200, PAGE
        if method == "POST" and path == "/login":
            try: d = json.loads(body); u, pw = d["user"], d["password"]
            except Exception: return 400, {"error": "send user and password"}
            rec = self.users.get(u)
            ok = check_password(pw, rec["pw"] if rec else DUMMY)           # same work for unknown users, so timing does not reveal names
            if not (rec and ok): return 401, {"error": "wrong user or password"}
            return 200, {"token": make_token(u, now=now)}
        auth = headers.get("Authorization", "")
        user = read_token(auth[7:], now) if auth.startswith("Bearer ") else None
        if user is None: return 401, {"error": "sign in first"}
        role = ROLES[self.users[user]["role"]]
        if not self.buckets.setdefault(user, Bucket()).take(now): return 429, {"error": "too many requests, slow down"}
        if method == "POST" and path == "/ask":
            try: q = json.loads(body)["question"]
            except Exception: return 400, {"error": "send a question"}
            res = self.answer_fn(q, role["clearance"])
            self.log.append(dict(t=now, user=user, q=q[:200], cites=res.get("cites", []), refused=res.get("refused", False)))
            return 200, res
        if method == "GET" and path == "/audit":
            if "audit" not in role["can"]: return 403, {"error": "not allowed"}
            return 200, {"entries": len(self.log)}
        return 404, {"error": "no such page"}
DUMMY = None
PAGE = """<!doctype html><meta charset="utf-8"><title>agentRAG</title>
<form id=l><input id=u placeholder="user"><input id=p type=password placeholder="password"><button>Sign in</button></form>
<form id=f><input id=q size=60 placeholder="Ask a question"><button>Ask</button></form><div id=a></div>
<script>let T='';l.onsubmit=async e=>{e.preventDefault();const r=await fetch('/login',{method:'POST',body:JSON.stringify({user:u.value,password:p.value})});const d=await r.json();T=d.token||'';a.textContent=r.ok?'Signed in.':d.error};
f.onsubmit=async e=>{e.preventDefault();
const r=await fetch('/ask',{method:'POST',headers:{'Authorization':'Bearer '+T},body:JSON.stringify({question:q.value})});
const d=await r.json();a.textContent=r.ok?(d.refused?'The sources I can show you do not cover that.':d.text+' '+d.cites.join(', ')):d.error}</script>"""
