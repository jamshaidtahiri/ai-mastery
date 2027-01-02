YT = [
(1, "write a request by hand",
 "Write `call_msg(n, name, arguments)`: the JSON-RPC request for tools/call with id n, as a dict, with the `_meta` that version 2026-07-28 requires inside `params` (use the `META` above). Then send it with the client's pipe and read the answer.",
'''def call_msg(n, name, arguments):
    return {"jsonrpc": "2.0", "id": n, "method": ..., "params": ...}

msg = call_msg(99, "log", {"drone": "d5", "field": "model"})
print(json.dumps(msg))''',
'''try:
    m = call_msg(99, "log", {"drone": "d5", "field": "model"})
    p = m.get("params", {})
    ok = (m.get("jsonrpc") == "2.0" and m.get("id") == 99 and m.get("method") == "tools/call" and p.get("name") == "log"
          and p.get("arguments") == {"drone": "d5", "field": "model"} and p.get("_meta", {}).get("io.modelcontextprotocol/protocolVersion") == "2026-07-28"
          and "io.modelcontextprotocol/clientCapabilities" in p.get("_meta", {}))
    if ok:
        print("Right: one line of JSON with the method, the tool's name and arguments, and _meta inside params. Every request carries it, because 2026-07-28 keeps no session.", "Sent as one line, the answer is the next line the server prints.")
    elif m.get("method") == "tools/call" and "_meta" not in p:
        print("Not yet: the server will refuse this. Put the _meta inside params: dict(name=name, arguments=arguments, _meta=META).")
    else:
        print('Not yet: method "tools/call", and params {"name": name, "arguments": arguments, "_meta": META}.')
except (TypeError, AttributeError):
    print("Not yet: return a dict.")''',
'''def call_msg(n, name, arguments):
    return {"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": name, "arguments": arguments, "_meta": META}}'''),
(5, "check an agent card",
 "Write `card_problems(card)`: a list of what is missing. The card needs name, description, version, skills and supportedInterfaces; each interface needs protocolBinding, url and protocolVersion. Return [] for a good card. A client should run this before it trusts a card's shape (its truth is another matter).",
'''def card_problems(card):
    problems = []
    for k in ("name", "description", "version", "skills", "supportedInterfaces"):
        ...
    for i, itf in enumerate(card.get("supportedInterfaces", [])):
        for k in ("protocolBinding", "url", "protocolVersion"):
            ...
    return problems

print(card_problems(CARD), card_problems({"name": "Parts agent", "supportedInterfaces": [{"url": "http://parts.local/a2a"}]}))''',
'''try:
    good = card_problems(CARD) == []
    bad = card_problems({"name": "x", "supportedInterfaces": [{"url": "u"}, {"protocolBinding": "JSONRPC", "url": "u", "protocolVersion": "1.0"}]})
    want = {"description", "version", "skills", "protocolBinding", "protocolVersion"}
    flat = " ".join(map(str, bad))
    if good and all(w in flat for w in want) and len(bad) == 5:
        print(f"Right: the good card passes and the bad one has 5 problems: {bad}. A card that passes is well formed, not true: anyone can publish one, so pin the agents you trust by address and key.")
    else:
        print(f"Not yet: got {bad!r} for the bad card. Append the missing key's name in both loops: if k not in card: problems.append(k); and for interfaces, if k not in itf.")
except (TypeError, AttributeError):
    print("Not yet: return a list of strings.")''',
'''def card_problems(card):
    problems = []
    for k in ("name", "description", "version", "skills", "supportedInterfaces"):
        if k not in card: problems.append(k)
    for i, itf in enumerate(card.get("supportedInterfaces", [])):
        for k in ("protocolBinding", "url", "protocolVersion"):
            if k not in itf: problems.append(f"interface {i}: {k}")
    return problems'''),
(7, "nonces that survive a restart",
 "Write `seen_before(path, nonce)`: True if `nonce` is already a line in the file at `path`; otherwise add it as a new line and return False. The check builds an inbox on it, restarts the inbox, and replays an approval.",
'''import os, tempfile
def seen_before(path, nonce):
    old = set(open(path).read().split()) if os.path.exists(path) else set()
    ...

p = os.path.join(tempfile.mkdtemp(), "nonces.txt")
print(seen_before(p, "a1b2"), seen_before(p, "a1b2"))''',
'''import os, tempfile
try:
    p = os.path.join(tempfile.mkdtemp(), "nonces.txt")
    class DiskInbox(Inbox):
        def accept(s, env, now):
            why = super().accept(env, now)
            return "refused: replay" if why == "accepted" and seen_before(p, env["nonce"]) else why
    e = seal("supervisor", "worker-1", {"approve": "yes"}, KEYS["supervisor"], 1000)
    first = DiskInbox("worker-1").accept(e, 1001)
    again = DiskInbox("worker-1").accept(e, 1005)          # a new inbox: the old one's memory is gone, the file is not
    other = DiskInbox("worker-1").accept(seal("supervisor", "worker-1", {"approve": "yes"}, KEYS["supervisor"], 1002), 1003)
    if first == "accepted" and again == "refused: replay" and other == "accepted":
        print("Right: after the restart the replay was refused, because the nonce was on disk. Inbox's own memory forgot it. Keep the file with the checkpoint, and drop nonces older than the time window so it does not grow for ever.")
    elif again == "accepted":
        print("Not yet: the restarted inbox accepted the replay. If nonce in old: return True; else append it to the file as a line of its own and return False.")
    else:
        print(f"Not yet: first {first}, replay {again}, new message {other}.")
except (TypeError, AttributeError):
    print("Not yet: return True or False.")''',
'''def seen_before(path, nonce):
    old = set(open(path).read().split()) if os.path.exists(path) else set()
    if nonce in old:
        return True
    with open(path, "a") as f:
        f.write(nonce + "\\n")
    return False'''),
(10, "find the open doors",
 "Write `exposed(entries)`: given a list of `(address, port)` pairs, as a listing of listening sockets shows them, return the sorted list of ports that accept connections from any address. `0.0.0.0`, `::` and `*` mean any address; `127.0.0.1`, `::1` and `localhost` mean this machine only. A port listed twice counts once.",
'''def exposed(entries):
    ANYWHERE = {"0.0.0.0", "::", "*"}
    ...

print(exposed([("127.0.0.1", 8765), ("0.0.0.0", 8080), ("::", 8080), ("::1", 5432), ("*", 22)]))''',
'''try:
    got = exposed([("127.0.0.1", 8765), ("0.0.0.0", 8080), ("::", 8080), ("::1", 5432), ("*", 22), ("192.168.1.20", 9000), ("localhost", 11434)])
    if got == [22, 8080]:
        print("Right: 22 and 8080 answer from anywhere; the rest answer only on this machine or on one named address. Port 9000 listens on one network address, so that network can still reach it: it is not on this list, but ask why it is open.", "Run the same check on every machine you ship, and after every install.")
    elif isinstance(got, list) and 8765 in got:
        print("Not yet: 127.0.0.1 is this machine only. Keep a port only if its address is in ANYWHERE.")
    elif isinstance(got, list) and got.count(8080) > 1:
        print("Not yet: 8080 is listed twice. Collect the ports in a set, then sort it.")
    else:
        print(f"Not yet: got {got!r}. Keep the ports whose address is in ANYWHERE, in a set, then sort them.")
except (TypeError, ValueError):
    print("Not yet: return a sorted list of port numbers.")''',
'''def exposed(entries):
    ANYWHERE = {"0.0.0.0", "::", "*"}
    return sorted({port for addr, port in entries if addr in ANYWHERE})'''),
]
