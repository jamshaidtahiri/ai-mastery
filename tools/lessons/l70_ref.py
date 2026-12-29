"""Lesson 70 experiment: a small MCP server over stdio (protocol version 2026-07-28: no handshake, _meta on every request,
server/discover, tools/list, tools/call), an A2A-style agent card and task states, and signed messages that refuse forgery and replay."""
import sys, os, json, time, subprocess, tempfile, hmac, hashlib, secrets, statistics as stt
sys.path.insert(0, "/home/user/s11")
R = {}
SERVER = r'''
import sys, json
VERSION = "2026-07-28"
FLEET = {"d1": {"cycles": 148, "model": "x500"}, "d2": {"cycles": 271, "model": "x500"}, "d3": {"cycles": 63, "model": "f450"},
         "d4": {"cycles": 226, "model": "f450"}, "d5": {"cycles": 294, "model": "x500"}, "d6": {"cycles": 12, "model": "f450"}}
TOOLS = [{"name": "log", "description": "Read one field from a drone's log.",
          "inputSchema": {"type": "object", "properties": {"drone": {"type": "string"}, "field": {"type": "string", "enum": ["cycles", "model"]}},
                          "required": ["drone", "field"], "additionalProperties": False}}]
def error(i, code, msg, data=None):
    e = {"code": code, "message": msg}
    if data is not None: e["data"] = data
    return {"jsonrpc": "2.0", "id": i, "error": e}
def handle(req):
    i, p = req.get("id"), req.get("params") or {}
    meta = p.get("_meta") or {}
    v = meta.get("io.modelcontextprotocol/protocolVersion")
    if v is None or "io.modelcontextprotocol/clientCapabilities" not in meta:
        return error(i, -32602, "every request needs _meta with protocolVersion and clientCapabilities")
    if v != VERSION:
        return error(i, -32022, "Unsupported protocol version", {"supported": [VERSION], "requested": v})
    m = req.get("method")
    if m == "server/discover":
        return {"jsonrpc": "2.0", "id": i, "result": {"resultType": "complete", "supportedVersions": [VERSION], "capabilities": {"tools": {}},
                "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "workshop", "version": "1.0.0"}},
                "instructions": "Read drone logs. Read only.", "ttlMs": 3600000, "cacheScope": "public"}}
    if m == "tools/list":
        return {"jsonrpc": "2.0", "id": i, "result": {"resultType": "complete", "tools": TOOLS, "ttlMs": 300000, "cacheScope": "public"}}
    if m == "tools/call":
        if p.get("name") != "log": return error(i, -32602, "Unknown tool: " + str(p.get("name")))
        a = p.get("arguments") or {}
        if a.get("drone") not in FLEET or a.get("field") not in ("cycles", "model"):
            text, bad = "no such drone or field; drones are d1 to d6, fields are cycles and model", True
        else:
            text, bad = json.dumps(FLEET[a["drone"]][a["field"]]), False
        return {"jsonrpc": "2.0", "id": i, "result": {"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": bad}}
    return error(i, -32601, "Method not found: " + str(m))
for line in sys.stdin:                                   # one JSON-RPC message a line, never a newline inside one
    if not line.strip(): continue
    try: req = json.loads(line)
    except json.JSONDecodeError:
        print(json.dumps(error(None, -32700, "Parse error")), flush=True); continue
    print(json.dumps(handle(req)), flush=True)
'''
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "course-client", "version": "1.0.0"}}
class StdioClient:
    """Starts the server as a child process and talks JSON-RPC to it, one line each way. Restarts it if it dies, and retries once."""
    def __init__(s, path): s.path = path; s.n = 0; s.restarts = 0; s.start()
    def start(s): s.p = subprocess.Popen([sys.executable, s.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    def ask(s, method, params=None, meta=META, retry=True):
        s.n += 1; msg = {"jsonrpc": "2.0", "id": s.n, "method": method, "params": dict(params or {})}
        if meta is not None: msg["params"]["_meta"] = meta
        line = json.dumps(msg)
        try:
            s.p.stdin.write(line + "\n"); s.p.stdin.flush(); out = s.p.stdout.readline()
            if not out: raise BrokenPipeError("server closed")
        except (BrokenPipeError, OSError):
            if not retry: raise
            s.restarts += 1; s.start(); return s.ask(method, params, meta, retry=False)
        s.last_bytes = (len(line) + 1, len(out)); return json.loads(out)
    def close(s):
        s.p.stdin.close()                                  # shutdown on stdio: close the server's input, then wait
        try: s.p.wait(timeout=2)
        except subprocess.TimeoutExpired: s.p.terminate()
path = os.path.join(tempfile.mkdtemp(), "server.py"); open(path, "w").write(SERVER)
c = StdioClient(path)
d = c.ask("server/discover"); R["discover"] = d["result"]
tl = c.ask("tools/list"); R["tools_list_bytes"] = c.last_bytes
call = c.ask("tools/call", {"name": "log", "arguments": {"drone": "d2", "field": "cycles"}}); R["call"] = call["result"]; R["call_bytes"] = c.last_bytes
R["errors"] = {
 "unknown tool": c.ask("tools/call", {"name": "order", "arguments": {}})["error"],
 "bad arguments": c.ask("tools/call", {"name": "log", "arguments": {"drone": "d9", "field": "cycles"}})["result"],
 "no _meta": c.ask("tools/list", meta=None)["error"],
 "old version": c.ask("tools/list", meta=dict(META, **{"io.modelcontextprotocol/protocolVersion": "2025-11-25"}))["error"]}
ts = []
for k in range(2000):
    t = time.perf_counter(); c.ask("tools/call", {"name": "log", "arguments": {"drone": "d" + str(k % 6 + 1), "field": "cycles"}}); ts.append(time.perf_counter() - t)
R["stdio_call_us"] = dict(median=round(stt.median(ts) * 1e6, 1), p99=round(sorted(ts)[int(0.99 * len(ts))] * 1e6, 1))
FL = {"d1": 148}
ts = []
for k in range(20000):
    t = time.perf_counter(); FL.get("d1"); ts.append(time.perf_counter() - t)
R["inprocess_call_us"] = round(stt.median(ts) * 1e6, 3)
# the server dies mid-run: kill it every 40 calls; the client restarts it and retries once
ok = 0
for k in range(200):
    if k % 40 == 20: c.p.kill(); c.p.wait()
    r = c.ask("tools/call", {"name": "log", "arguments": {"drone": "d1", "field": "cycles"}}); ok += r["result"]["content"][0]["text"] == "148"
R["kill"] = dict(calls=200, right=ok, restarts=c.restarts)
t = time.perf_counter(); c2 = StdioClient(path); c2.ask("server/discover"); R["start_ms"] = round((time.perf_counter() - t) * 1000, 1); c2.close()
c.close()
# ---------- A2A-style: an agent card and the task states (the shape of A2A 1.0, from its builder's guide; not a full implementation)
CARD = {"name": "Parts agent", "description": "Checks stock and orders drone parts after approval.", "provider": {"organization": "Drone workshop"},
        "version": "1.0.0", "capabilities": {"streaming": False, "pushNotifications": False},
        "skills": [{"id": "order-part", "name": "Order a part", "description": "Order one part for one drone, after a person approves."}],
        "supportedInterfaces": [{"protocolBinding": "JSONRPC", "url": "http://parts.local/a2a", "protocolVersion": "1.0"}]}
R["card_bytes"] = len(json.dumps(CARD))
MOVES = {"SUBMITTED": {"WORKING", "REJECTED", "CANCELED"}, "WORKING": {"INPUT_REQUIRED", "AUTH_REQUIRED", "COMPLETED", "FAILED", "CANCELED"},
         "INPUT_REQUIRED": {"WORKING", "CANCELED"}, "AUTH_REQUIRED": {"WORKING", "CANCELED"}}
def move(state, new): return new if new in MOVES.get(state, set()) else None
path_ok = ["SUBMITTED", "WORKING", "INPUT_REQUIRED", "WORKING", "COMPLETED"]
st = path_ok[0]; good = True
for n in path_ok[1:]: st = move(st, n); good = good and st == n
bad = [("COMPLETED", "WORKING"), ("FAILED", "COMPLETED"), ("SUBMITTED", "COMPLETED"), ("CANCELED", "WORKING")]
R["a2a"] = dict(good_path=good, refused=sum(move(a, b) is None for a, b in bad), tried=len(bad))
# ---------- signed messages: HMAC over the canonical JSON, a known sender, a fresh nonce, a time window
KEYS = {"supervisor": secrets.token_bytes(32), "worker-1": secrets.token_bytes(32)}
def canon(m): return json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
def seal(sender, to, body, key, now):
    m = dict(sender=sender, to=to, body=body, nonce=secrets.token_hex(12), time=now)
    return dict(m, sig=hmac.new(key, canon(m), hashlib.sha256).hexdigest())
class Inbox:
    def __init__(s, me, window=30): s.me, s.window, s.seen = me, window, set()
    def accept(s, env, now):
        m = {k: v for k, v in env.items() if k != "sig"}; key = KEYS.get(m.get("sender"))
        if key is None: return "refused: unknown sender"
        if not hmac.compare_digest(hmac.new(key, canon(m), hashlib.sha256).hexdigest(), env.get("sig", "")): return "refused: bad signature"
        if m.get("to") != s.me: return "refused: not for me"
        if abs(now - m["time"]) > s.window: return "refused: too old"
        if m["nonce"] in s.seen: return "refused: replay"
        s.seen.add(m["nonce"]); return "accepted"
def attacks(n=1000):
    out = {}
    def tally(name, fn):
        res = [fn(i) for i in range(n)]; out[name] = dict(accepted=sum(r == "accepted" for r in res), why=max(set(res), key=res.count))
    def honest(i):
        ib = Inbox("worker-1"); return ib.accept(seal("supervisor", "worker-1", {"task": "check", "drone": "d2"}, KEYS["supervisor"], 1000 + i), 1001 + i)
    def change_body(i):
        e = seal("supervisor", "worker-1", {"task": "check", "drone": "d2"}, KEYS["supervisor"], 1000); e["body"] = {"task": "order", "drone": "d2"}
        return Inbox("worker-1").accept(e, 1001)
    def change_sender(i):
        e = seal("worker-1", "worker-1", {"approve": "yes"}, KEYS["worker-1"], 1000); e["sender"] = "supervisor"; return Inbox("worker-1").accept(e, 1001)
    def replay(i):
        ib = Inbox("worker-1"); e = seal("supervisor", "worker-1", {"approve": "yes"}, KEYS["supervisor"], 1000); ib.accept(e, 1001); return ib.accept(e, 1005)
    def late(i):
        e = seal("supervisor", "worker-1", {"approve": "yes"}, KEYS["supervisor"], 1000); return Inbox("worker-1").accept(e, 1000 + 3600)
    def stranger(i):
        e = seal("supervisor", "worker-1", {"approve": "yes"}, secrets.token_bytes(32), 1000); return Inbox("worker-1").accept(e, 1001)
    def no_sig(i):
        e = seal("supervisor", "worker-1", {"approve": "yes"}, KEYS["supervisor"], 1000); e.pop("sig"); return Inbox("worker-1").accept(e, 1001)
    def wrong_to(i):
        e = seal("supervisor", "worker-2", {"approve": "yes"}, KEYS["supervisor"], 1000); return Inbox("worker-1").accept(e, 1001)
    for name, fn in [("honest message", honest), ("body changed", change_body), ("sender changed", change_sender), ("sent again", replay),
                     ("an hour late", late), ("signed with a guessed key", stranger), ("signature removed", no_sig), ("meant for another agent", wrong_to)]:
        tally(name, fn)
    return out
R["attacks"] = attacks()
# without signatures, a forged approval is simply believed
def plain_accept(env): return "accepted" if env.get("sender") in KEYS else "refused"
R["unsigned_forgery"] = plain_accept({"sender": "supervisor", "to": "worker-1", "body": {"approve": "yes"}})
env = seal("supervisor", "worker-1", {"task": "check", "drone": "d2"}, KEYS["supervisor"], 1000)
ib = Inbox("worker-1"); ts1, ts2 = [], []
for i in range(20000):
    t = time.perf_counter(); e = seal("supervisor", "worker-1", {"task": "check", "drone": "d2"}, KEYS["supervisor"], 1000); ts1.append(time.perf_counter() - t)
    t = time.perf_counter(); ib.accept(e, 1001); ts2.append(time.perf_counter() - t)
R["sign_cost"] = dict(seal_us=round(stt.median(ts1) * 1e6, 1), check_us=round(stt.median(ts2) * 1e6, 1),
                      bytes_plain=len(json.dumps({"sender": "supervisor", "to": "worker-1", "body": {"task": "check", "drone": "d2"}})), bytes_signed=len(json.dumps(env)))
json.dump(R, open("l70/r.json", "w"), indent=1); print(json.dumps(R, indent=1))
