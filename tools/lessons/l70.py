"""Lesson 70 · Agent protocols: MCP, A2A and your own messages.
Experiment (Intel Xeon 2.10 GHz, plain Python, l70_ref.py; results l70_results.json). Our own small MCP server and client over stdio, written
to the 2026-07-28 specification's messages (no handshake; _meta with protocolVersion and clientCapabilities in every request's params;
server/discover, tools/list, tools/call): a tools/call request 331 bytes and its answer 130 bytes; a call over stdio 59.3 µs median (99th
percentile 96.1 µs) against 0.10 µs for the same lookup in the same process; starting the server and one discover 18.5 ms. Errors: unknown
tool -32602; missing _meta -32602 (our choice; the specification requires the fields); protocol version 2025-11-25 -32022 with the supported
list. Server killed every 40 calls: 200 of 200 calls right after 5 restarts and retries. An A2A-style agent card is 474 bytes. Signed
messages (HMAC-SHA256 over sorted JSON, known sender, fresh nonce, 30 s window), 1,000 tries each: honest 1,000 accepted; body changed, sender
changed, sent again, an hour late, signed with a guessed key, signature removed, meant for another agent: 0 accepted each. Sealing 6.6 µs,
checking 6.5 µs; 84 bytes plain, 210 signed. Without a signature a forged approval was accepted.
Sources: MCP specification 2026-07-28, pages Versioning and Compatibility, Discovery, Tools (message shapes, error codes, security
considerations); A2A v1.0: A Builder's Guide, part 1 (aaif.io): v1.0 froze on March 12, 2026; the agent card at /.well-known/agent-card.json
and its fields; nine task states; SendMessage and GetTask; the A2A-Version: 1.0 header; JSONRPC, GRPC and HTTP+JSON bindings.
Reading: Infante, AI Agents and Applications (Manning, 2026), chapter 13, Building and consuming MCP servers (written for an earlier MCP version
with the initialize handshake); then the MCP specification pages above."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l70_results.json")))
AT = R["attacks"]; SC = R["sign_cost"]; ER = R["errors"]; H = R["http"]; HG = H["gate"]
SPEC = "https://modelcontextprotocol.io/specification/2026-07-28"
A2A = "https://aaif.io/blog/a2a-v1-0-a-builder-s-guide-part-1-discovery-tasks-and-clients"
CVE = "https://cveawg.mitre.org/api/cve/CVE-2026-81735"
PLUTO = "https://pluto.security/blog/cvss-10-in-bytedance/"
VC = "https://www.vulncheck.com/advisories/ui-tars-desktop-agent-infra-mcp-servers-bind-every-interface-without-authentication-exposing-arbitrary-command-execution"
REQ = '{"jsonrpc": "2.0", "id": 3, "method": "tools/call",\n "params": {"name": "log", "arguments": {"drone": "d2", "field": "cycles"},\n  "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",\n            "io.modelcontextprotocol/clientCapabilities": {},\n            "io.modelcontextprotocol/clientInfo": {"name": "course-client", "version": "1.0.0"}}}}'
ANS = '{"jsonrpc": "2.0", "id": 3, "result": {"resultType": "complete",\n "content": [{"type": "text", "text": "271"}], "isError": false}}'

S = []
S.append(dict(id="why", toc="Why protocols", h2="Agents need a shared language", body=f'''
  <p>So far every agent and every tool lived in one Python program, and a tool call was a function call. Real systems are split: the log reader runs on the hangar computer, the parts agent belongs to the supplier, the planner runs on a laptop. They need an agreed way to say “here are my tools”, “call this one with these arguments” and “here is a task for you”. That agreement is a <a href="{G}agent-protocol">protocol</a>.</p>
  <p>Two open protocols cover most of it. <b>MCP</b>, the Model Context Protocol, connects an agent to tools and data. <b>A2A</b>, Agent2Agent, connects one agent to another agent. Both send JSON. Neither, by itself, proves who sent a message, which is why the last part of this lesson builds signed messages of your own.</p>
  <p>Protocols change, so this lesson pins its versions: MCP <b>2026-07-28</b> and A2A <b>1.0</b>. Tutorials written before mid-2026, including the MCP chapter of our reading, show an older MCP that opened every connection with an <code>initialize</code> handshake. The current version has none.</p>
'''))

STEPS = stepper_html("psteps", "Worked example: one tool call over MCP",
    "The agent asks the hangar's log server for d2's battery cycles. Press Play, or use Back and Next.",
    "Step-through of an MCP exchange over stdio: discover, list, call, answer", viewbox="0 0 440 280")
S.append(dict(id="mcp", toc="MCP", h2="MCP: tools across a process boundary", body=f'''
  <p>An <a href="{G}mcp">MCP</a> server offers tools; a client, inside the agent’s runtime, calls them. On one machine they usually talk over <b>stdio</b>: the client starts the server as a child process and they exchange JSON-RPC messages, one per line, the server’s answers on its standard output and its logs on standard error. Version 2026-07-28 keeps no session: every request carries its own <code>_meta</code> with the protocol version and the client’s capabilities (<a href="{SPEC}/basic/versioning">versioning page</a>).</p>
  <pre><code>{REQ}</code></pre>
  <pre><code>{ANS}</code></pre>
  <p>Three methods are enough for tools. <code>server/discover</code> returns the versions, capabilities and name of the server; every server must have it (<a href="{SPEC}/server/discover">discovery page</a>). <code>tools/list</code> returns each tool with its name, description and a JSON Schema for its arguments. <code>tools/call</code> runs one and returns <code>content</code> and <code>isError</code> (<a href="{SPEC}/server/tools">tools page</a>).</p>
  {STEPS}
  {quizbox("q1")}
'''))

def erow(k, v):
    code = v.get("code", "none (isError true)")
    return f'<tr><td>{k}</td><td class="num">{code}</td><td>{v.get("message", v.get("content", [{}])[0].get("text", ""))[:70]}</td></tr>'
S.append(dict(id="server", toc="Our server", h2="Build it: a small MCP server, and how it fails", body=f'''
  <p>We wrote a small server and client to those messages, about 60 lines in all, with one tool: read a drone’s log. It is our own code, not the official software kits, and we did not run it through a conformance test. It shows the moving parts:</p>
  <ul>
   <li><b>Cost of a call.</b> {R["stdio_call_us"]["median"]} µs over stdio, median of 2,000 calls (99 in 100 under {R["stdio_call_us"]["p99"]:.0f} µs), against {R["inprocess_call_us"]} µs for the same lookup inside one program. Starting the server and asking <code>server/discover</code> took {R["start_ms"]} ms. Next to a model step these are nothing.</li>
   <li><b>Size.</b> The request above is {R["call_bytes"][0]} bytes and its answer {R["call_bytes"][1]}, counted as sent: one line of JSON with Python’s default spacing (a space after each comma and colon, none of the line breaks shown above) and the newline that ends it. The <code>_meta</code> repeated in every request is more than half of the request.</li>
   <li><b>A server that dies.</b> We killed the server every 40 calls. The client noticed the closed pipe, started a new server and sent the call again: {R["kill"]["right"]} of {R["kill"]["calls"]} calls came back right after {R["kill"]["restarts"]} restarts. Retrying is safe here because reading a log changes nothing; a tool that orders a part needs Lesson 67’s idempotency key first.</li>
  </ul>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what the client sent</th><th>error code</th><th>message</th></tr></thead><tbody>
   {erow("a tool the server does not have", ER["unknown tool"])}{erow("a drone that does not exist", ER["bad arguments"])}{erow("no _meta", ER["no _meta"])}{erow("the older version 2025-11-25", ER["old version"])}
  </tbody></table></div>
  <p>Note the two kinds of error. An unknown tool is a protocol error, code −32602. A bad drone name is a <b>tool</b> error: a normal result with <code>isError</code> true and a message the model can read and fix, as Lesson 60’s clear error messages did. An unsupported version gets −32022 with the list of versions the server does speak, so the client can retry with one of them.</p>
'''))

S.append(dict(id="a2a", toc="A2A", h2="A2A: one agent hands a task to another", body=f'''
  <p>MCP gives an agent tools. <a href="{G}a2a">A2A</a> lets an agent give a <b>task</b> to another agent that it does not control, such as the supplier’s parts agent. Version 1.0 froze on 12 March 2026 (<a href="{A2A}">builder’s guide</a>). Its pieces:</p>
  <ul>
   <li><b>The agent card</b>, a JSON file at <code>/.well-known/agent-card.json</code> on the agent’s address: its name, description, provider, version, capabilities, its skills, and in <code>supportedInterfaces</code> the address and binding to use (JSON-RPC, gRPC or HTTP with JSON). Ours for a parts agent is {R["card_bytes"]} bytes.</li>
   <li><b>Messages and tasks.</b> A client sends a message with <code>SendMessage</code>, gets back a task, and can ask how it stands with <code>GetTask</code>. Results come back as artifacts. Every request carries the header <code>A2A-Version: 1.0</code>.</li>
   <li><b>Task states.</b> Submitted, working, input required, auth required, completed, failed, canceled and rejected (on the wire, with the prefix <code>TASK_STATE_</code>). <b>Input required</b> is Lesson 67’s interrupt, across a company boundary: the parts agent can stop and ask for a person’s approval before it orders.</li>
  </ul>
  <p>Our small state machine allowed the path submitted, working, input required, working, completed, and refused all {R["a2a"]["tried"]} moves out of a finished state that we tried, such as completed back to working. A finished task stays finished, so a late or repeated message cannot reopen it.</p>
'''))

def arow(k):
    v = AT[k]; return f'<tr><td>{k}</td><td class="num">{v["accepted"]:,} of 1,000</td><td>{v["why"]}</td></tr>'
S.append(dict(id="signed", toc="Signed messages", h2="Your own messages: signed, fresh and for you", body=f'''
  <p>Neither protocol, by itself, stops a message that pretends to come from the supervisor. Without a check, our worker accepted a forged “approve: yes” at once. So agents that act on each other’s messages need an envelope of their own, with four checks:</p>
  <ol>
   <li><b>Who sent it.</b> The sender’s name must be on a fixed list, each with its own secret key.</li>
   <li><b>Nothing changed.</b> An <a href="{G}hmac">HMAC</a> signature of the whole message, made with the sender’s key; any change to any field breaks it.</li>
   <li><b>Not sent before.</b> A <a href="{G}nonce">nonce</a>, a random number used once; the receiver remembers the nonces it has seen and refuses a repeat, which defeats a <a href="{G}replay-attack">replay</a>.</li>
   <li><b>Recent, and for me.</b> A time within 30 seconds of now, and the receiver’s own name in <code>to</code>.</li>
  </ol>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>message</th><th>accepted</th><th>why</th></tr></thead><tbody>
   {"".join(arow(k) for k in AT)}
  </tbody></table></div>
  <p>Every honest message got through and none of the 7,000 attack messages did, 1,000 of each of the seven kinds above. That covers the kinds we tried; it says nothing about a stolen key, a flaw in the code or an attack we did not think of. Sealing a message took {SC["seal_us"]} µs and checking it {SC["check_us"]} µs; the envelope grew a {SC["bytes_plain"]}-byte message to {SC["bytes_signed"]} bytes. This is the “known voters” fix that Lesson 69 asked for.</p>
  {quizbox("q2")}
'''))

def grow(k):
    v = HG[k]; return f'<tr><td>{k}</td><td class="num">{v["status"]}</td><td class="num">{v["passed"]} of 200</td><td>{v["answer"]}</td></tr>'
def yes(b): return "yes" if b else "no"
S.append(dict(id="http", toc="MCP over HTTP", h2="Over a network: MCP over HTTP, safely", body=f'''
  <p>stdio only works when the client starts the server on the same machine. When the server must run on its own, for several clients or on another computer, MCP uses its <b>Streamable HTTP</b> transport: every request is a POST to one address, such as <code>http://127.0.0.1:8765/mcp</code>. That opens a door that stdio never had. Anything that can reach the port can knock.</p>
  <h3>A real case: the UI-TARS MCP servers</h3>
  <p>UI-TARS-desktop is ByteDance’s open desktop agent. According to its CVE record, <a href="{CVE}">CVE-2026-81735</a>, its small HTTP server package listened on every network address when no host was given. The login check was optional, and the commands and file servers built on it passed none. The commands server’s <code>run_command</code> tool hands its input to the shell. So anyone who could reach the port could run commands as the server’s user. The record scores it 10.0 of 10.</p>
  <p>The researchers who found it, Pluto Security, write that the fix (listen on 127.0.0.1 by default) was merged in July 2026 but never published to npm, and that the project was archived in November. They also write that VulnCheck added it to its list of exploited flaws on 26 December 2026, after seeing attacks on its own decoy machines (<a href="{PLUTO}">Pluto’s write-up</a>). VulnCheck’s own advisory page says it is on that list, without dates (<a href="{VC}">advisory</a>). We found no other confirmation of the attacks.</p>
  <p>Nothing here was clever. It was two defaults: listen everywhere, and no login. Both are one line to fix.</p>
  <h3>Worked example: what “listen on an address” means</h3>
  <p>A computer has several addresses: <code>127.0.0.1</code>, the loopback, reachable only from the computer itself, and one or more network addresses such as <code>192.168.1.20</code>, reachable from the rest of the network. A server picks which to listen on, its <a href="{G}bind-address">bind address</a>. <code>0.0.0.0</code> (or <code>::</code> for IPv6) means all of them. We started the same server both ways on the course machine and tried to connect:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>bound to</th><th>from the machine itself</th><th>from its network address</th><th>our audit flags it</th></tr></thead><tbody>
   <tr><td><code>127.0.0.1</code></td><td>{yes(H["reach"]["127.0.0.1"]["from this machine (127.0.0.1)"])}</td><td>{yes(H["reach"]["127.0.0.1"]["from its network address"])}</td><td>{yes(H["audit"]["bound to 127.0.0.1 is flagged"])}</td></tr>
   <tr><td><code>0.0.0.0</code></td><td>{yes(H["reach"]["0.0.0.0"]["from this machine (127.0.0.1)"])}</td><td>{yes(H["reach"]["0.0.0.0"]["from its network address"])}</td><td>{yes(H["audit"]["bound to every address is flagged"])}</td></tr>
  </tbody></table></div>
  <p>The audit is about a dozen lines in the notebook: it reads the list of listening sockets that Linux keeps in <code>/proc/net/tcp</code> and flags every port bound to all addresses. Run it on your own machines; on Windows or a Mac, <code>netstat -an</code> shows the same thing, with <code>0.0.0.0</code> or <code>*</code> in the local address column.</p>
  <h3>Localhost is not enough: the gate</h3>
  <p>Binding to <code>127.0.0.1</code> keeps other machines out, but not a web page open in your own browser. A page can send requests to <code>127.0.0.1</code>, and with a trick called <a href="{G}dns-rebinding">DNS rebinding</a> it can make the browser treat its own name as pointing there. Pluto reports a second, unpatched flaw of this kind in the same servers. So the MCP specification also says a server must check the <code>Origin</code> header and refuse a foreign one with 403, and should ask for a login on every connection (<a href="{SPEC}/basic/transports/streamable-http">Streamable HTTP page</a>). Its full login is OAuth 2.1 (<a href="{SPEC}/basic/authorization">authorization page</a>). Ours is one random token made when the server starts, a simpler stand-in that suits a single machine.</p>
  <p>Our gate runs five checks, in order, before any tool runs:</p>
  <ol>
   <li><b>Host.</b> Only <code>127.0.0.1</code> or <code>localhost</code> with our port. A rebinding page arrives with its own name here. This check is our addition; the researchers advise it.</li>
   <li><b>Origin.</b> If present, it must be our own address, or 403.</li>
   <li><b>Login.</b> <code>Authorization: Bearer</code> and the token, compared with <code>hmac.compare_digest</code>, or 401.</li>
   <li><b>The body is JSON,</b> or 400.</li>
   <li><b>Headers match the body.</b> The <code>MCP-Protocol-Version</code> and <code>Mcp-Method</code> headers must equal what the body says, or 400 with code −32020, so that a proxy reading the headers and the server reading the body cannot be told different things.</li>
  </ol>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>request, sent 200 times</th><th>status</th><th>reached the tool</th><th>answer</th></tr></thead><tbody>
   {"".join(grow(k) for k in HG)}
  </tbody></table></div>
  <p>Only the honest call got through. Checking costs {H["gate_us"]} µs a request here. This covers the requests we tried; it says nothing about a stolen token or a flaw in our own code. The cheapest fix of all is the one the researchers recommend first: if the client and server are on one machine, use stdio and open no port.</p>
  {quizbox("q3")}
'''))

S.append(dict(id="lab", toc="Envelope lab", h2="Try it: attack a signed message", body='''
  <p>A signed message from the supervisor to worker 1, sealed in your browser with the Web Crypto HMAC. Change something, or send it twice, and see what the inbox says.</p>
  <div class="ctl"><label for="mbody">Body</label><input id="mbody" value='{"task":"order","drone":"d2","part":"motor"}' size="44">
   <label for="msend">Sender</label><select id="msend"><option>supervisor</option><option>worker-2</option><option>stranger</option></select>
   <label for="mage">Seconds old</label><input type="range" id="mage" min="0" max="120" step="5" value="0"><b id="magev" class="num">0</b>
   <button id="mseal" class="pri">Seal as the supervisor</button><button id="msendb">Send to worker 1</button><button id="mtamper">Change the body after sealing</button></div>
  <div class="res" id="mres" aria-live="polite"></div>
  <ol class="try">
   <li>Seal and send. Then send the same message again. What does the inbox say the second time, and why?</li>
   <li>Seal, then change the body. Does it matter how small the change is?</li>
   <li>Set the age to 60 seconds. Would a longer window be safer or less safe?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: what the messages cost", body=f'''
  <ul>
   <li><b>stdio is nearly free.</b> {R["stdio_call_us"]["median"]} µs a call on this Intel Xeon 2.10 GHz. Run tool servers on the same board as the agent and the protocol adds nothing you will notice.</li>
   <li><b>Radio is not.</b> Between drone and ground station, bytes cost time. By our sums (not measured), the {R["call_bytes"][0]}-byte request takes about {R["call_bytes"][0] * 10 / 57600 * 1000:.0f} ms at 57,600 bits a second, a common telemetry radio rate, counting the start and stop bit that a serial link adds to every byte ({R["call_bytes"][0] * 8 / 57600 * 1000:.0f} ms for the bare 8 bits a byte), and before any radio framing or retries; the repeated <code>_meta</code> is most of it. Over such a link, send short messages of your own and translate to MCP on the ground.</li>
   <li><b>Signing is cheap.</b> {SC["seal_us"]} µs to seal and {SC["check_us"]} µs to check here; HMAC needs only Python’s standard library, so it runs on any board that runs Python.</li>
   <li><b>HTTP costs more.</b> A call over HTTP to the same tool, through the gate, took {H["http_call_us"]["median"]:,} µs median here (99 in 100 under {H["http_call_us"]["p99"]:,} µs), against {R["stdio_call_us"]["median"]} µs over stdio. Our client opened a new connection for every call; keeping one open would cut that. The checks themselves were {H["gate_us"]} µs.</li>
   <li><b>No network needed.</b> stdio needs no ports and no network stack at all, which suits an air-gapped machine.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: trust nothing that arrives", body=f'''
  <ul>
   <li><b>Self-description is not proof.</b> The MCP discovery page says a server’s name and version are self-reported and must not be used for security decisions. The same goes for an A2A agent card: anyone can publish one claiming to be your supplier. Pin which servers and agents you use, by path or address and by key.</li>
   <li><b>Tool descriptions are untrusted text.</b> A description can carry instructions aimed at the model. The specification says clients must treat tool annotations as untrusted unless they come from trusted servers; in an air-gapped system, review every tool description before it ships.</li>
   <li><b>What the specification asks.</b> Servers must validate inputs, apply access controls, rate-limit calls and clean their outputs. Clients should confirm sensitive operations with a person, show the inputs before a call, check results, use timeouts and log every call (<a href="{SPEC}/server/tools">tools page, Security Considerations</a>).</li>
   <li><b>Every open port is a door.</b> Bind to <code>127.0.0.1</code>, check Host and Origin, ask for a login, and run the audit from section 6 on every machine you ship. If a server was ever reachable from the network with no login, Pluto advises treating that machine as taken over: look for strange processes, and change every key and password its user could read.</li>
   <li><b>Keys and nonces.</b> Keep each agent’s key out of its prompt and out of its state. Store seen nonces on disk with the checkpoint (Lesson 67), or a restart forgets them and a replay gets in. Use <code>hmac.compare_digest</code>, which takes the same time whether the first byte or the last is wrong.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where agent protocols are used", body='''
  <ul>
   <li><b>Desktop and coding assistants.</b> Many connect to local tools through MCP servers over stdio: files, a database, a test runner.</li>
   <li><b>Companies’ agents working together.</b> A2A is meant for agents of different owners, such as a buyer’s agent and a supplier’s, each publishing a card and keeping its own tools private.</li>
   <li><b>Signed commands in the field.</b> Drones and ground stations sign commands for the same reason as our envelope: a radio anyone can transmit on must not be able to order a landing.</li>
  </ul>
'''))

ROUTE = [("Connect", "Sections 1–3 · why protocols, MCP, our server", ["why", "mcp", "server"]),
         ("Delegate, sign and guard", "Sections 4–6 · A2A, signed messages, MCP over HTTP", ["a2a", "signed", "http"]),
         ("Try and secure it", "Sections 7–10, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In MCP 2026-07-28, how does a server know which protocol version a request uses?", ["From a handshake made when the connection opened", "From _meta in every request", "From the tool’s name", "It guesses from the message’s size"], 1, "No handshake: each request says it.",
   ["That was the older initialize handshake.", None, "Names say nothing about versions.", "No guessing."]],
  ["Which method returns the tools a server offers?", ["server/discover, together with the server’s name", "tools/list", "tools/call", "initialize"], 1, "Each tool with a name, a description and a JSON Schema.",
   ["Discover gives versions and capabilities.", None, "That runs one tool.", "Not in this version."]],
 ],
 "q2": [
  ["What does the nonce in a signed message stop?", ["The same message being accepted twice", "Someone reading the message on its way", "A change to the body after it was sealed", "A message from an unknown sender"], 0, "The receiver remembers nonces it has seen.",
   [None, "Signing does not hide it.", "The signature stops that.", "The list of senders stops that."]],
  ["A worker restarts and its list of seen nonces was only in memory. What can now get through?", ["A message whose body was changed after it had been sealed", "A replay of an old message, inside the time window", "A message from a stranger’s key", "Nothing new"], 1, "Store nonces with the checkpoint.",
   ["The signature still catches that.", None, "The key list still catches that.", "Replays inside the window do."]],
 ],
 "q3": [
  ["A local MCP server is bound to 0.0.0.0. Who can reach its port?", ["Only programs on the same machine", "Anything that can reach any of its addresses", "Only a client that already holds the right login token", "Nobody until a browser opens it"], 1, "0.0.0.0 means every address the machine has.",
   ["That is 127.0.0.1.", None, "Reaching the port needs no token; the login check comes after.", "Nothing needs a browser to connect."]],
  ["Our server listens only on 127.0.0.1. Why does it still check Host and Origin?", ["To make each call run faster", "A web page in your own browser can still send it requests", "The specification forbids 127.0.0.1", "To count how many different clients connect to it each day"], 1, "DNS rebinding comes from inside the machine.",
   ["They cost time, a little.", None, "It asks for 127.0.0.1.", "They say nothing about counts."]],
 ],
 "final": [
  ["What is the difference between MCP and A2A?", ["MCP is for images, A2A is for text", "MCP connects an agent to tools; A2A hands tasks to other agents", "They are two names for one protocol, made by different companies", "A2A only runs over stdio"], 1, "Tools versus other agents.",
   ["Both carry JSON of any kind.", None, "They are separate.", "A2A uses JSON-RPC, gRPC or HTTP."]],
  ["What made the UI-TARS MCP servers dangerous, according to their CVE record?", ["A weak hash used for their passwords", "They listened on every address with no login", "Their tool descriptions held hidden prompts for the model", "They ran an outdated MCP version"], 1, "Two defaults, each one line to fix.",
   ["There were no passwords to hash.", None, "That is another kind of attack.", "Versions were not the problem."]],
  ["A tool is called with a drone that does not exist. What should the server return?", ["A protocol error, code −32602, with no message for the model to read at all", "A normal result with isError true and a message the model can act on", "No answer at all", "A made-up value"], 1, "Tool errors are for the model to read and fix.",
   ["That is for an unknown tool.", None, "Never leave a call hanging.", "Never invent values."]],
  ["Our stdio call took about 59 µs. What does that mean for a design?", ["Protocols are too slow for agents and should be avoided", "The protocol costs nothing next to a model step", "stdio is slower than a radio link", "Each call needs a new server"], 1, "Run tool servers locally without worry.",
   ["A model step takes far longer.", None, "Radio is far slower.", "One server serves many calls."]],
  ["Why was retrying a call after the server died safe in our test?", ["Retries are always safe, whatever the tool does", "Reading a log changes nothing", "The server remembered the call", "The client sent a key"], 1, "A tool with side effects needs an idempotency key first.",
   ["Not for a tool that orders.", None, "A new server remembers nothing.", "Not in this test."]],
  ["What is the A2A agent card for?", ["Proving who the agent really is, so it can be trusted at once", "Telling clients the agent’s skills and where to reach it", "Holding the agent’s secret key", "Listing the agent’s past tasks"], 1, "It is self-description, not proof.",
   ["Anyone can publish a card.", None, "Never put keys in it.", "Tasks are fetched with GetTask."]],
  ["Which check catches a message whose body was changed after sealing?", ["The nonce check, which spots it", "The HMAC signature", "The time window", "The ‘to’ field"], 1, "Any change breaks the signature.",
   ["The nonce is unchanged.", None, "It may still be fresh.", "It may still be for you."]],
  ["Why use hmac.compare_digest instead of == to compare signatures?", ["It is shorter to type and runs faster than the == operator does", "It takes the same time however much of the signature matches", "It makes the signature longer", "It checks the nonce too"], 1, "Timing can leak how much of a guess was right.",
   ["Not the reason.", None, "It only compares.", "Separate check."]],
 ],
}

STEPSJS = r'''
const PS=[['start','The agent’s runtime starts the log server as a child process. They will talk through its standard input and output.',[],null],
 ['disc','Request 1, server/discover, with _meta: protocol version 2026-07-28 and the client’s capabilities.',['→ server/discover'],'client'],
 ['disc2','The server answers: versions [2026-07-28], capabilities {tools}, name “workshop”. No session is opened.',['→ server/discover','← versions, tools, name'],'server'],
 ['list','Request 2, tools/list. The answer lists one tool, log, with a JSON Schema: drone and field, both required.',['→ server/discover','← versions, tools, name','→ tools/list','← log(drone, field)'],'server'],
 ['call','The model chooses log for d2’s cycles. Request 3, tools/call, again with its own _meta.',['→ server/discover','← versions, tools, name','→ tools/list','← log(drone, field)','→ tools/call log d2 cycles'],'client'],
 ['ans','The answer: content [text “271”], isError false. About 59 µs for the round trip.',['→ server/discover','← versions, tools, name','→ tools/list','← log(drone, field)','→ tools/call log d2 cycles','← 271'],'server'],
 ['err','A bad drone, d9, comes back as a normal result with isError true and a message the model can read and fix.',['→ tools/call log d9 cycles','← isError: no such drone'],'server']];
function drawP(st,i){i=Math.max(0,Math.min(i,PS.length-1));const s=PS[i];let h='';
 const box=(x,lab,on)=>`<rect x="${x}" y="20" width="120" height="40" rx="8" style="fill:color-mix(in srgb,var(--${on?'acc':'bg2'}) ${on?25:100}%,transparent);stroke:var(--${on?'acc':'line2'})"/><text x="${x+60}" y="45" text-anchor="middle" style="font:13px var(--f-body);fill:var(--ink)">${lab}</text>`;
 h+=box(20,'agent + client',s[3]==='client')+box(300,'log server',s[3]==='server');
 h+=`<line x1="140" y1="40" x2="300" y2="40" style="stroke:var(--mute);stroke-dasharray:4 3"/><text x="220" y="34" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">stdio</text>`;
 s[2].forEach((t,j)=>{const right=t.startsWith('→');h+=`<text x="${right?150:290}" y="${90+j*28}" text-anchor="${right?'start':'end'}" style="font:12px var(--f-mono);fill:var(--${right?'ink':'ok'})">${t}</text>`});
 return h}
AM.stepper('psteps',{steps:PS.map(x=>[x[0],x[1],'']),draw:drawP});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const enc=new TextEncoder();
const KEYS={};let env=null,seen=new Set();
async function key(name){if(!KEYS[name])KEYS[name]=await crypto.subtle.importKey('raw',crypto.getRandomValues(new Uint8Array(32)),{name:'HMAC',hash:'SHA-256'},false,['sign','verify']);return KEYS[name]}
const canon=m=>JSON.stringify(Object.keys(m).sort().reduce((o,k)=>(o[k]=m[k],o),{}));
const hex=b=>[...new Uint8Array(b)].map(x=>x.toString(16).padStart(2,'0')).join('');
async function seal(){let body;try{body=JSON.parse($('mbody').value)}catch(e){$('mres').innerHTML='<div><span>Body</span><b>not valid JSON</b></div>';return}
 const m={sender:'supervisor',to:'worker-1',body,nonce:hex(crypto.getRandomValues(new Uint8Array(12))),time:Math.floor(Date.now()/1000)-(+$('mage').value)};
 m.sig=hex(await crypto.subtle.sign('HMAC',await key('supervisor'),enc.encode(canon(m))));env=m;show('Sealed. '+JSON.stringify(m).length+' bytes, ready to send.')}
async function send(){if(!env){show('Seal a message first.');return}const m={...env};m.sender=$('msend').value;const sig=m.sig;delete m.sig;
 let why='accepted';const known=['supervisor','worker-2'];
 if(!known.includes(m.sender))why='refused: unknown sender';
 else{const ok=await crypto.subtle.verify('HMAC',await key(m.sender),Uint8Array.from(sig.match(/../g).map(x=>parseInt(x,16))),enc.encode(canon(m)));
  if(!ok)why='refused: bad signature';else if(m.to!=='worker-1')why='refused: not for me';else if(Math.abs(Date.now()/1000-m.time)>30)why='refused: too old';else if(seen.has(m.nonce))why='refused: replay';else seen.add(m.nonce)}
 show('Worker 1’s inbox: '+why)}
function tamper(){if(!env){show('Seal a message first.');return}env.body={...env.body,part:'propeller'};show('Changed the body after sealing: part is now propeller. Send it.')}
function show(t){$('mres').innerHTML=`<div><span>Inbox</span><b>${t}</b></div>`}
$('mage').oninput=()=>$('magev').textContent=$('mage').value;$('mseal').onclick=seal;$('msendb').onclick=send;$('mtamper').onclick=tamper;
'''

LESSON = dict(
    num=70, slug="70-agent-protocols", stage=11, stage_name="Multi-agent systems and framework design", concept="protocols",
    title="Agent protocols: MCP, A2A and your own messages", short="Agent protocols",
    lede="Agents and tools that live in different programs need an agreed way to talk. You will build a small MCP server that speaks the current 2026-07-28 version, see how A2A hands a task to another agent, sign your own messages so that a forged, changed or replayed one is refused, and put a server on HTTP without leaving the door open.",
    minutes=65, needs="needs Lessons 61 and 68",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-70-agent-protocols.ipynb",
    nb_note="Sections 3 and 4 run in the browser version, which needs nothing installed; sections 1, 2 and 5 start a server, so run them on Colab or your own computer.",
    nb_intro="Now build both ends: an MCP server and client over stdio, the errors a client must expect, a server that dies mid-run, A2A task states, a signed envelope with its seven attacks, and an HTTP server with a gate and an audit of open ports.",
    keyterms=[("mcp", "MCP"), ("a2a", "A2A"), ("hmac", "HMAC"), ("nonce", "nonce"), ("replay-attack", "replay attack"), ("bind-address", "bind address"), ("dns-rebinding", "DNS rebinding")],
    prev=("Lesson 69 · Coordination and negotiation", "Bids, auctions and votes.", "../69-coordination/"),
    next=("Lesson 71 · Agent factories", "Many agents from one specification.", "../71-agent-factories/"),
    next_text="With protocols, an agent is just a specification: its instructions, its tools and its permissions. Lesson 71 builds a factory that makes agents from such specifications, tests them, and gives each only the permissions it needs.",
    read=f'Infante, <i>AI Agents and Applications</i> (Manning, 2026), chapter 13, Building and consuming MCP servers, for the ideas (it shows the older handshake version); then the MCP 2026-07-28 pages on <a href="{SPEC}/basic/versioning">versioning</a> and <a href="{SPEC}/server/tools">tools</a>, the <a href="{A2A}">A2A 1.0 builder’s guide, part 1</a>, and for section 6 the <a href="{SPEC}/basic/transports/streamable-http">Streamable HTTP page</a> and <a href="{PLUTO}">Pluto Security’s write-up of the UI-TARS flaw</a>.',
)

CHEAT = dict(
    lede="MCP 2026-07-28, A2A 1.0, signed messages and MCP over HTTP, with what each measured. Prints on one sheet.",
    key_aria="MCP connects an agent to tools with per-request metadata and no handshake; A2A hands tasks to other agents; sign your own messages with an HMAC, a nonce and a time window",
    key=[(None, "MCP: agent to tools", "A2A", "agent to agent"), ("Envelope", "who, unchanged, once, now", "Trust", "pin servers and keys")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#mcp">MCP</a> 2026-07-28 sends <code>_meta</code> in every request (no handshake) and needs <code>server/discover</code>, <code>tools/list</code>, <code>tools/call</code>. <a href="../../../glossary/#a2a">A2A</a> 1.0 hands tasks to other agents. Neither proves who sent a message, so sign with an <a href="../../../glossary/#hmac">HMAC</a> and a <a href="../../../glossary/#nonce">nonce</a>.</p>'),
     dict(h="Measured here", body='<table><tr><td>stdio call</td><td class="eq">59 µs</td></tr><tr><td>request / answer</td><td class="eq">331 / 130 bytes</td></tr><tr><td>seal / check</td><td class="eq">6.6 / 6.5 µs</td></tr><tr><td>7,000 attacks</td><td class="eq">0 accepted</td></tr><tr><td>HTTP call, new connection</td><td class="eq">1.06 ms</td></tr></table>'),
     dict(h="Over HTTP", body='<ul><li>Bind to <code>127.0.0.1</code>, never <code>0.0.0.0</code>.</li><li>Check Host and Origin (403).</li><li>A login on every request (401).</li><li>Headers must match the body (400, −32020).</li><li>Same machine? Use stdio.</li></ul>'),
     dict(h="Errors", body='<table><tr><td>unknown tool</td><td class="eq">−32602</td></tr><tr><td>bad version</td><td class="eq">−32022 + list</td></tr><tr><td>bad arguments</td><td class="eq">isError true</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Cards and server names are self-description.</li><li>Tool descriptions are untrusted text.</li><li>Store seen nonces on disk.</li><li>Retry only idempotent calls.</li><li>Audit open ports on every machine.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>params["_meta"] = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}\nsig = hmac.new(key, json.dumps(msg, sort_keys=True).encode(), hashlib.sha256).hexdigest()\nok = hmac.compare_digest(sig, env["sig"]) and env["nonce"] not in seen and abs(now - env["time"]) &lt;= 30</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 and 2 start a server process, which the browser lab cannot do; run them on Colab or your own computer. Sections 3 and 4 run anywhere.")
REF = open(os.path.join(HERE, "l70_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C1 = "import sys, os, json, time, subprocess, tempfile, hmac, hashlib, secrets, statistics as stt\nR = {}\n" + part("R = {}\n", "c = StdioClient(path)") + '''
c = StdioClient(path)
print(json.dumps(c.ask("server/discover")["result"], indent=1))
print(json.dumps(c.ask("tools/list")["result"]["tools"][0], indent=1))
print(c.ask("tools/call", {"name": "log", "arguments": {"drone": "d2", "field": "cycles"}})["result"])'''
C2 = '''for what, args in (("unknown tool", ("tools/call", {"name": "order", "arguments": {}})), ("bad drone", ("tools/call", {"name": "log", "arguments": {"drone": "d9", "field": "cycles"}}))):
    print(what, "->", c.ask(*args))
print("no _meta ->", c.ask("tools/list", meta=None))
print("old version ->", c.ask("tools/list", meta=dict(META, **{"io.modelcontextprotocol/protocolVersion": "2025-11-25"})))
ts = []
for k in range(500):
    t = time.perf_counter(); c.ask("tools/call", {"name": "log", "arguments": {"drone": "d1", "field": "cycles"}}); ts.append(time.perf_counter() - t)
print(f"a call over stdio: {stt.median(ts) * 1e6:.1f} microseconds (median)")
ok = 0
for k in range(100):
    if k % 40 == 20: c.p.kill(); c.p.wait()
    ok += c.ask("tools/call", {"name": "log", "arguments": {"drone": "d1", "field": "cycles"}})["result"]["content"][0]["text"] == "148"
print(ok, "of 100 calls right with the server killed twice;", c.restarts, "restarts")
c.close()'''
C3 = "import json\n" + part("# ---------- A2A-style: an agent card and the task states (the shape of A2A 1.0, from its builder's guide; not a full implementation)\n", 'R["a2a"] =') + '''
print(len(json.dumps(CARD)), "bytes of agent card;", "path ok:", good)
for a, b in bad: print(f"{a} -> {b}:", move(a, b) or "refused")'''
HREF = open(os.path.join(HERE, "l70_http_ref.py"), encoding="utf-8").read()
def hpart(a, b): return HREF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C5_TAIL = """
for bind, r in R["reach"].items(): print(f"bound to {bind:<10}", r)
print("audit:", R["audit"])"""
C5 = ("import json, time, socket, threading, hmac, secrets, statistics as stt, http.client\nfrom http.server import ThreadingHTTPServer, BaseHTTPRequestHandler\n"
      "exec(SERVER.split('for line in sys.stdin:', 1)[0])     # handle(req): the same tool logic as the stdio server in section 1\nR = {}\n"
      + hpart("R = {}\n", "# ---------- 3. the gate") + C5_TAIL)
C6_TAIL = """
for name, v in R["gate"].items(): print(f"{name:<40} status {v['status']}  reached the tool {v['passed']:>3} of 200  ({v['answer']})")
print(f"HTTP call through the gate: {R['http_call_us']['median']} microseconds median; the gate alone {R['gate_us']} microseconds")
srv_good.shutdown(); srv_good.server_close()"""
C6 = hpart("srv_bad.shutdown(); srv_bad.server_close()\n", "srv_good.shutdown()") + C6_TAIL
C4 = "import json, time, hmac, hashlib, secrets, statistics as stt\nR = {}\n" + part("# ---------- signed messages: HMAC over the canonical JSON, a known sender, a fresh nonce, a time window\n", 'R["attacks"] = attacks()') + '''
for name, v in attacks(200).items(): print(f"{name:<28} accepted {v['accepted']:>3} of 200  ({v['why']})")'''

NOTEBOOK = [
 ("md", "## 1. An MCP server and client over stdio\n\nThe server is a small Python file written to a temporary folder and started as a child process. Run this on Colab or your own computer."),
 ("code", C1),
 ("md", "## 2. Errors, speed, and a server that dies"),
 ("code", C2),
 ("md", "## 3. A2A: an agent card and task states"),
 ("code", C3),
 ("md", "## 4. Signed messages and seven attacks"),
 ("code", C4),
 ("md", "## 5. MCP over HTTP, safely\n\nThe same tool behind an HTTP endpoint on this machine only. First, who can reach a server bound to 127.0.0.1 and to 0.0.0.0, and an audit of the listening ports; then the gate's five checks, request by request. Run it on Colab or your own computer: it opens ports on your machine and talks to nothing else."),
 ("code", C5),
 ("code", C6),
 ("md", "## Try changing this\n\n- Add a second tool, `parts(model)`, to the server, with its JSON Schema. What does the client need to change?\n- Store the inbox's seen nonces in a file, restart the inbox, and replay a message. Is it refused now?\n- Give each agent a key pair (Ed25519 from the `cryptography` package) instead of a shared secret. What does that change about who can forge a message?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l70_yt.py"))

F = "../lessons/70-agent-protocols/"
TERMS = [
 dict(id="agent-protocol", name="Agent protocol", also="agent communication protocol", defn="An agreed format and set of messages that let agents and tools in different programs, or owned by different people, work together; MCP and A2A are two open ones.",
      phys="Our MCP call over stdio took 59 µs, nothing next to a model step.", first=(F + "#why", "Lesson 70 · 1 Agents need a shared language"), rel=["mcp", "a2a"]),
 dict(id="mcp", name="MCP (Model Context Protocol)", also="Model Context Protocol", defn="An open protocol that connects an agent to tools and data: a server lists its tools with JSON Schemas and runs them on request; in version 2026-07-28 every JSON-RPC request carries its protocol version in _meta, with no handshake.",
      phys="A tools/call request was 331 bytes and its answer 130; the server must answer server/discover.", first=(F + "#mcp", "Lesson 70 · 2 MCP"), rel=["a2a", "tool-call", "agent-protocol"]),
 dict(id="a2a", name="A2A (Agent2Agent)", also="Agent2Agent protocol", defn="An open protocol for handing tasks between agents of different owners: each agent publishes a card at /.well-known/agent-card.json, and tasks move through states such as working, input required and completed; version 1.0 froze in March 2026.",
      phys="Our parts agent's card was 474 bytes; input required is an interrupt across a company boundary.", first=(F + "#a2a", "Lesson 70 · 4 A2A"), rel=["mcp", "interrupt"]),
 dict(id="hmac", name="HMAC", also="keyed hash, message authentication code", defn="A short code computed from a message and a secret key, such as HMAC-SHA256; anyone without the key cannot make a valid one, and any change to the message gives a different code.",
      phys="Sealing a message took 6.6 µs and checking it 6.5 µs; changed bodies, changed senders and guessed keys were all refused.", first=(F + "#signed", "Lesson 70 · 5 Signed messages"), rel=["nonce", "replay-attack"]),
 dict(id="nonce", name="Nonce", also="number used once", defn="A random value put in a message once; the receiver remembers the nonces it has seen and refuses a message whose nonce it has seen before.",
      phys="All 1,000 messages sent a second time were refused as replays.", first=(F + "#signed", "Lesson 70 · 5 Signed messages"), rel=["replay-attack", "hmac"]),
 dict(id="bind-address", name="Bind address", also="listen address, 0.0.0.0, 127.0.0.1", defn="The network address a server listens on. 127.0.0.1 accepts connections only from the same machine; 0.0.0.0 (or :: for IPv6) accepts them on every address the machine has, including from the rest of the network.",
      phys="Our server bound to 127.0.0.1 could not be reached from the machine's network address; bound to 0.0.0.0, it could.", first=(F + "#http", "Lesson 70 · 6 MCP over HTTP"), rel=["dns-rebinding", "mcp"]),
 dict(id="dns-rebinding", name="DNS rebinding", also="rebinding attack", defn="A trick in which a web page makes the visitor's browser send requests to a server on the visitor's own machine or network, by changing what the page's own name points to. Servers defend by checking the Host and Origin headers and asking for a login.",
      phys="200 requests carrying another Host name were all refused with 403 before any tool ran.", first=(F + "#http", "Lesson 70 · 6 MCP over HTTP"), rel=["bind-address", "mcp"]),
 dict(id="replay-attack", name="Replay attack", also="message replay", defn="Sending again a genuine message that was recorded earlier, such as an old approval, so that it is acted on twice; stopped by nonces and a time window.",
      phys="A signature alone does not stop it: the replayed message is genuine. Nonces stopped 1,000 of 1,000.", first=(F + "#signed", "Lesson 70 · 5 Signed messages"), rel=["nonce", "idempotency-key"]),
]
