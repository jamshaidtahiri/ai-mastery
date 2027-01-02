"""Lesson 70, section 'MCP over HTTP, safely' (added Jan 2 2027). Our own small MCP server over HTTP (the 2026-07-28 Streamable HTTP rules
we use: one POST endpoint; an Origin that is present and not ours gets 403; the MCP-Protocol-Version and Mcp-Method headers must match the
body, or 400 with -32020 HeaderMismatch; bind to 127.0.0.1 when running locally; a login on every connection). The login here is one fixed
token, a stand-in for the specification's OAuth 2.1; checking the Host header is our addition, as advised by the researchers who found the
UI-TARS flaw. Everything talks only to this machine; nothing is sent anywhere else."""
import sys, os, json, time, socket, threading, hmac, secrets, statistics as stt, http.client
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = open(os.path.join(HERE, "l70_ref.py"), encoding="utf-8").read().split("SERVER = r'''", 1)[1].split("for line in sys.stdin:", 1)[0]
exec(SERVER)                                             # defines handle(req), the same tool logic as the stdio server
R = {}
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "course-client", "version": "1.0.0"}}
# ---------- the gate: every check a request must pass before the tool runs, in this order
TOKEN = secrets.token_urlsafe(32)                         # made fresh at start; give it to the client out of band, never in a URL
def gate(headers, body, port):
    """Return (status, reason) for a request that must be refused, or None to let it through. headers: dict with lower-case names."""
    host = headers.get("host", "")
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
        return 403, "unknown Host"                        # a DNS-rebinding page arrives with the attacker's host name here
    origin = headers.get("origin")
    if origin is not None and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
        return 403, "bad Origin"                          # the specification: present and invalid means 403 Forbidden
    auth = headers.get("authorization", "")
    if not (auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].encode(), TOKEN.encode())):
        return 401, "no valid login"                      # missing or wrong token; compare_digest takes the same time either way
    try: msg = json.loads(body)
    except (ValueError, UnicodeDecodeError): return 400, "not JSON"
    if not isinstance(msg, dict): return 400, "not a JSON-RPC object"
    v = ((msg.get("params") or {}).get("_meta") or {}).get("io.modelcontextprotocol/protocolVersion")
    if headers.get("mcp-protocol-version") != v or headers.get("mcp-method") != msg.get("method"):
        return 400, "headers do not match the body"       # -32020 HeaderMismatch
    return None
class Handler(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def send(s, code, obj):
        b = json.dumps(obj).encode(); s.send_response(code); s.send_header("Content-Type", "application/json")
        s.send_header("Content-Length", str(len(b)))
        if code == 401: s.send_header("WWW-Authenticate", 'Bearer realm="mcp"')
        s.end_headers(); s.wfile.write(b)
    def do_POST(s):
        if s.path != "/mcp": return s.send(404, {"error": "no such endpoint"})
        n = int(s.headers.get("Content-Length") or 0)
        if n > 65536: return s.send(413, {"error": "body too large"})
        body = s.rfile.read(n); h = {k.lower(): v for k, v in s.headers.items()}
        bad = gate(h, body, s.server.server_address[1])
        if bad:
            code, why = bad
            err = {"jsonrpc": "2.0", "error": {"code": -32020 if "match" in why else -32600, "message": why}}
            return s.send(code, err)
        s.send(200, handle(json.loads(body)))
    def do_GET(s): s.send(405, {"error": "this revision has no GET stream"})
def start(host):
    srv = ThreadingHTTPServer((host, 0), Handler); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv
def post(port, msg, token=TOKEN, host=None, origin=None, version=None, method=None, addr="127.0.0.1"):
    body = json.dumps(msg); c = http.client.HTTPConnection(addr, port, timeout=5)
    h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Host": host or f"127.0.0.1:{port}",
         "MCP-Protocol-Version": version or msg["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"], "Mcp-Method": method or msg["method"]}
    if token is not None: h["Authorization"] = "Bearer " + token
    if origin is not None: h["Origin"] = origin
    c.request("POST", "/mcp", body=body, headers=h); r = c.getresponse(); out = (r.status, json.loads(r.read())); c.close(); return out
def call(n=1, drone="d2"):
    return {"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": "log", "arguments": {"drone": drone, "field": "cycles"}, "_meta": META}}
# ---------- 1. who can reach it: the same server bound to 127.0.0.1, then to every address
def own_lan_address():
    """This machine's address on its network, found by asking the system which interface would route outward (UDP connect sends nothing)."""
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: u.connect(("192.0.2.1", 9)); return u.getsockname()[0]       # 192.0.2.1 is a documentation address; no packet leaves
    except OSError: return None
    finally: u.close()
def reachable(addr, port):
    try: socket.create_connection((addr, port), timeout=1).close(); return True
    except OSError: return False
lan = own_lan_address()
reach = {}
for bind in ("127.0.0.1", "0.0.0.0"):
    srv = start(bind); p = srv.server_address[1]
    reach[bind] = {"from this machine (127.0.0.1)": reachable("127.0.0.1", p), "from its network address": reachable(lan, p) if lan else None}
    srv.shutdown(); srv.server_close()
R["reach"] = reach
# ---------- 2. an audit: which listening TCP sockets on this machine accept connections from any address (Linux /proc only)
def listening(path):
    out = []
    if not os.path.exists(path): return out
    for line in open(path).read().splitlines()[1:]:
        f = line.split(); local, state = f[1], f[3]
        if state != "0A": continue                      # 0A is LISTEN
        a, port = local.split(":"); out.append((a, int(port, 16)))
    return out
ANY = {"00000000", "00000000000000000000000000000000"}   # 0.0.0.0 and :: written as /proc shows them
def exposed_ports():
    return sorted({p for a, p in listening("/proc/net/tcp") + listening("/proc/net/tcp6") if a in ANY})
srv_bad = start("0.0.0.0"); srv_good = start("127.0.0.1")
pb, pg = srv_bad.server_address[1], srv_good.server_address[1]; ex = exposed_ports()
R["audit"] = {"bound to every address is flagged": pb in ex, "bound to 127.0.0.1 is flagged": pg in ex}
srv_bad.shutdown(); srv_bad.server_close()
# ---------- 3. the gate, request by request, 200 of each
port = pg
cases = [
 ("honest call with the login", lambda i: post(port, call(i))),
 ("no login", lambda i: post(port, call(i), token=None)),
 ("a guessed login", lambda i: post(port, call(i), token=secrets.token_urlsafe(32))),
 ("a web page's Origin", lambda i: post(port, call(i), origin="http://evil.example")),
 ("another Host name (DNS rebinding)", lambda i: post(port, call(i), host=f"evil.example:{port}")),
 ("version header differs from the body", lambda i: post(port, call(i), version="2025-11-25")),
 ("method header differs from the body", lambda i: post(port, call(i), method="tools/list")),
]
G = {}
for name, fn in cases:
    res = [fn(i) for i in range(200)]
    G[name] = dict(status=max(set(r[0] for r in res), key=[r[0] for r in res].count), passed=sum(r[0] == 200 for r in res),
                   answer=res[0][1]["result"]["content"][0]["text"] if res[0][0] == 200 else res[0][1]["error"]["message"])
R["gate"] = G
# ---------- 4. cost: an HTTP call through the gate, and the gate alone
ts = []
for k in range(1000):
    t = time.perf_counter(); post(port, call(k)); ts.append(time.perf_counter() - t)
R["http_call_us"] = dict(median=round(stt.median(ts) * 1e6), p99=round(sorted(ts)[int(0.99 * len(ts))] * 1e6))
hb = {"host": f"127.0.0.1:{port}", "authorization": "Bearer " + TOKEN, "mcp-protocol-version": "2026-07-28", "mcp-method": "tools/call"}
bb = json.dumps(call()).encode(); ts = []
for k in range(20000):
    t = time.perf_counter(); gate(hb, bb, port); ts.append(time.perf_counter() - t)
R["gate_us"] = round(stt.median(ts) * 1e6, 1)
srv_good.shutdown(); srv_good.server_close()
if __name__ == "__main__":
    os.makedirs("l70", exist_ok=True); json.dump(R, open("l70/http.json", "w"), indent=1); print(json.dumps(R, indent=1))
