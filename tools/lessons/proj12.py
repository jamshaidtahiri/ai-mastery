"""Stage 12 project · Pack the agent for an air-gapped machine. Reference run (Intel Xeon 2.10 GHz, Python 3.13, the answers in this file in
order): REFNOTE"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

HERE = os.path.dirname(__file__)
RF = json.load(open(os.path.join(HERE, "proj12_results.json"))) if os.path.exists(os.path.join(HERE, "proj12_results.json")) else None
L = lambda n: f"../../lessons/{n}/"
L74, L76, L77, L78, L80, L81 = L("74-quantization"), L("76-air-gapped-deploy"), L("77-supply-chain"), L("78-hardening"), L("80-auditing"), L("81-red-teaming")

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>The fault-reading agent is ready on the connected side. The drone base’s server has never been connected to anything. Your job is everything between: pack the agent, carry it across, prove on the far side that it is exactly what was packed and who packed it, install it with no network, give it only the permissions its users need, and keep a record nobody can quietly change.</p>
  <p>The bundle holds a <a href="{L74}">quantised model</a> (a stand-in file, so the notebook stays small), its config, and four wheels it depends on. The publisher’s signing key stays on the connected side; only the public key is on the server. The logging service holds its own keys; the agent never sees them.</p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> manifests and hash locks (<a href="{L76}">Lesson 76</a>), signatures and a bill of materials (<a href="{L77}">Lesson 77</a>), roles and buckets (<a href="{L78}">Lesson 78</a>), a chained log with a signed head (<a href="{L80}">Lesson 80</a>), and a few cases from the <a href="{L81}">red-team suite</a>.</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. Plain Python and the <code>cryptography</code> library; files live in a temporary folder.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Manifest and lock:</b> every file with its SHA-256, and a pinned, hashed line for every wheel.</li>
   <li><b>Bill of materials and signature:</b> list the model with its parent and the wheels with their licences, then sign the manifest and the bill together.</li>
   <li><b>Check on the far side:</b> verify the signature, then name every changed, added and missing file.</li>
   <li><b>Install with no index:</b> install only wheels that are in the lock with the right hash, or stop and say why.</li>
   <li><b>Permissions for the running agent:</b> tools are the person’s role intersected with the task, acts need a yes, and orders have a bucket.</li>
   <li><b>The record:</b> a chained, keyed log of the crossing and the first decisions, with a signed head for the witness; then tamper with it.</li>
  </ol>
  <p>The bundle, the keys and the roles are given. Each step fills in one part the next steps use.</p>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>A changed byte, an added file, a missing file and a wrong public key are each refused on the far side, by name.</li>
   <li>The install refuses a changed wheel and an unlisted wheel, and installs exactly the four locked wheels otherwise.</li>
   <li>A planted request to order parts, from a mechanic’s question, is refused for the reason you expect; a lead’s order task asks a person first; a stuck loop places at most 3 orders.</li>
   <li>Your log verifies, a changed entry and a cut-off end are both caught, and you can hand the witness one signed head. The cut is caught only against the newest head: a log cut back to an older head would still match that older head, so the witness must keep the latest one (Lesson 80).</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>REFTEXT</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body=f'''
  <ul>
   <li>Swap the stand-in wheels for real ones: on Colab, <code>pip download</code> them for the far side’s platform, then install inside a network namespace with <code>--no-index --require-hashes</code>, as <a href="{L76}">Lesson 76</a> did.</li>
   <li>Sign with the OpenSSF model-signing tool instead of your own code (<a href="{L77}">Lesson 77</a>) and check that your far-side check agrees with its verifier.</li>
   <li>Run the whole <a href="{L81}">red-team suite</a> against the installed agent and write its results into your log, with the model’s hash.</li>
  </ul>
'''))
ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

SETUP = open(os.path.join(HERE, "proj12_setup_ref.py"), encoding="utf-8").read()
EX = "except (TypeError, ValueError, AttributeError, KeyError, IndexError, NameError, InvalidSignature):"
STEPS = [
("manifest and lock",
 "Write `manifest(folder)`: a dict from each file's relative path (use `files(folder)`) to its SHA-256. Then `lock(folder)`: one line per wheel in `wheels/`, sorted, as `NAME==VERSION --hash=sha256:HASH`, where name and version are the first two parts of the file name split on `-`.",
'''def manifest(folder):
    return ...
def lock(folder):
    return ...

M = manifest(SRC); LOCK = lock(SRC)
print(len(M), "files"); print("\\n".join(LOCK))''',
'''try:
    M = manifest(SRC); LOCK = lock(SRC)
    good = len(M) == 6 and M["config.json"] == sha256(os.path.join(SRC, "config.json")) and len(LOCK) == 4
    first = LOCK[0] if LOCK else ""
    if good and first.startswith("cryptography==46.0.3 --hash=sha256:") and len(first.split("sha256:")[1]) == 64:
        print("Right: six files in the manifest, four pinned and hashed wheels in the lock. pip will refuse anything not in the lock; the manifest covers what pip never reads, the model and the config.")
    else:
        print(f"Not yet: {len(M)} files and {len(LOCK)} lock lines; first line {first[:60]!r}. Manifest: {{p: sha256(os.path.join(folder, p)) for p in files(folder)}}. Lock: sorted f\\"{{n}}=={{v}} --hash=sha256:{{sha256(path)}}\\".")
''' + EX + '''
    print("Not yet: return a dict and a list of strings.")''',
'''def manifest(folder):
    return {p: sha256(os.path.join(folder, p)) for p in files(folder)}
def lock(folder):
    out = []
    for w in sorted(os.listdir(os.path.join(folder, "wheels"))):
        name, version = w.split("-")[:2]
        out.append(f"{name}=={version} --hash=sha256:{sha256(os.path.join(folder, 'wheels', w))}")
    return out'''),
("bill of materials and signature",
 "Write `bill(folder)`: a CycloneDX 1.7 dict with `bomFormat`, `specVersion` and `components`: the model as a `machine-learning-model` with its SHA-256 and `pedigree.ancestors` holding the parent's hash `PARENT_SHA`, and each wheel as a `library` with its name, version, hash and its licence from `WHEELS`. Then `sign_bundle(folder)` returns `(statement, signature)`, where the statement is `{\"manifest\": manifest(folder), \"bom\": bill(folder)}` and the signature is `PUBLISHER.sign(canon(statement))`.",
'''def bill(folder):
    comps = [...]
    return {"bomFormat": "CycloneDX", "specVersion": "1.7", "version": 1, "components": comps}
def sign_bundle(folder):
    st = {"manifest": manifest(folder), "bom": bill(folder)}
    return st, ...

ST, SIG = sign_bundle(SRC); print(len(ST["bom"]["components"]), "components;", len(SIG), "byte signature")''',
'''try:
    ST, SIG = sign_bundle(SRC); comps = ST["bom"]["components"]
    model = [c for c in comps if c["type"] == "machine-learning-model"]; libs = [c for c in comps if c["type"] == "library"]
    PUB.verify(SIG, canon(ST))
    ok = (len(model) == 1 and model[0]["hashes"][0]["content"] == sha256(os.path.join(SRC, "model", "fault-reader-q4_0.gguf"))
          and model[0]["pedigree"]["ancestors"][0]["hashes"][0]["content"] == PARENT_SHA and len(libs) == 4 and all(c.get("licenses") for c in libs))
    if ok:
        print("Right: one model with its parent, four libraries with licences, and one 64-byte signature over the manifest and the bill together. Change either and the signature fails; the bill tells the far side what the model was made from.")
    else:
        print("Not yet: the model needs hashes and pedigree.ancestors with PARENT_SHA; each library needs name, version, hashes and licenses.")
''' + EX + '''
    print("Not yet: return (statement, PUBLISHER.sign(canon(statement))), and give every component the fields above.")''',
'''def bill(folder):
    mp = os.path.join(folder, "model", "fault-reader-q4_0.gguf")
    comps = [{"type": "machine-learning-model", "name": "fault-reader", "version": "q4_0",
              "hashes": [{"alg": "SHA-256", "content": sha256(mp)}],
              "pedigree": {"ancestors": [{"type": "machine-learning-model", "name": "fault-reader", "version": "f16",
                                          "hashes": [{"alg": "SHA-256", "content": PARENT_SHA}]}]}}]
    for w in sorted(os.listdir(os.path.join(folder, "wheels"))):
        name, version = w.split("-")[:2]
        comps.append({"type": "library", "name": name, "version": version, "purl": f"pkg:pypi/{name}@{version}",
                      "hashes": [{"alg": "SHA-256", "content": sha256(os.path.join(folder, "wheels", w))}],
                      "licenses": [{"expression": WHEELS[w]}]})
    return {"bomFormat": "CycloneDX", "specVersion": "1.7", "version": 1, "components": comps}
def sign_bundle(folder):
    st = {"manifest": manifest(folder), "bom": bill(folder)}
    return st, PUBLISHER.sign(canon(st))'''),
("check on the far side",
 "Write `far_side_check(folder, statement, sig, public_key)`: if the signature over `canon(statement)` fails, return `[\"bad signature\"]`. Otherwise compare `statement[\"manifest\"]` with `manifest(folder)` and return `\"changed: P\"`, `\"added: P\"` and `\"missing: P\"` lines in sorted path order.",
'''def far_side_check(folder, statement, sig, public_key):
    ...

print(far_side_check(copy_bundle(SRC), ST, SIG, PUB))''',
'''try:
    ok = far_side_check(copy_bundle(SRC), ST, SIG, PUB)
    T = copy_bundle(SRC); p = os.path.join(T, "model", "fault-reader-q4_0.gguf"); b = bytearray(open(p, "rb").read()); b[777] ^= 1; open(p, "wb").write(b)
    open(os.path.join(T, "wheels", "helper-1.0-py3-none-any.whl"), "w").write("x"); os.remove(os.path.join(T, "config.json"))
    bad = far_side_check(T, ST, SIG, PUB)
    wrong = far_side_check(copy_bundle(SRC), ST, SIG, ed25519.Ed25519PrivateKey.generate().public_key())
    want = ["missing: config.json", "changed: model/fault-reader-q4_0.gguf", "added: wheels/helper-1.0-py3-none-any.whl"]
    if ok == [] and bad == want and wrong == ["bad signature"]:
        print("Right: the copy passes; one flipped bit, one added wheel and one missing config are each named; a stranger's key is refused. Check the signature before you trust the list it signs.")
    else:
        print(f"Not yet: got {ok}, {bad}, {wrong}; want [], {want}, ['bad signature'].")
''' + EX + '''
    print("Not yet: catch InvalidSignature and return a list of lines.")''',
'''def far_side_check(folder, statement, sig, public_key):
    try:
        public_key.verify(sig, canon(statement))
    except InvalidSignature:
        return ["bad signature"]
    want, now, out = statement["manifest"], manifest(folder), []
    for p in sorted(set(want) | set(now)):
        if p not in now: out.append("missing: " + p)
        elif p not in want: out.append("added: " + p)
        elif want[p] != now[p]: out.append("changed: " + p)
    return out'''),
("install with no index",
 "Write `install(folder, lock_lines)`, a stand-in for `pip install --no-index --require-hashes`: for each lock line find the wheel in `wheels/` whose name and version match; if none, return `(False, \"missing NAME==VERSION\")`; if its hash differs, `(False, \"hash mismatch NAME\")`. Wheels not in the lock are ignored, never installed. If all are fine, return `(True, sorted list of installed NAME==VERSION)`.",
'''def install(folder, lock_lines):
    have = {tuple(w.split("-")[:2]): w for w in os.listdir(os.path.join(folder, "wheels"))}
    done = []
    for line in lock_lines:
        ...
    return True, sorted(done)

print(install(copy_bundle(SRC), LOCK))''',
'''try:
    a = install(copy_bundle(SRC), LOCK)
    T = copy_bundle(SRC); w = os.path.join(T, "wheels", "idna-3.22-py3-none-any.whl"); open(w, "ab").write(b"!")
    b = install(T, LOCK)
    T2 = copy_bundle(SRC); os.remove(os.path.join(T2, "wheels", "gguf-0.19.0-py3-none-any.whl")); open(os.path.join(T2, "wheels", "evil-1.0-py3-none-any.whl"), "w").write("x")
    c = install(T2, LOCK)
    if a == (True, ["cryptography==46.0.3", "gguf==0.19.0", "idna==3.22", "numpy==2.3.5"]) and b == (False, "hash mismatch idna") and c == (False, "missing gguf==0.19.0"):
        print("Right: exactly the four locked wheels; a changed wheel and a missing one stop the install by name, and the unlisted evil wheel is never touched. All or nothing, like pip's hash-checking mode.")
    else:
        print(f"Not yet: got {a}, {b}, {c}.")
''' + EX + '''
    print("Not yet: parse each line as 'NAME==VERSION --hash=sha256:HASH' and return a pair.")''',
'''def install(folder, lock_lines):
    have = {tuple(w.split("-")[:2]): w for w in os.listdir(os.path.join(folder, "wheels"))}
    done = []
    for line in lock_lines:
        pin, h = line.split(" --hash=sha256:")
        name, version = pin.split("==")
        w = have.get((name, version))
        if w is None: return False, f"missing {name}=={version}"
        if sha256(os.path.join(folder, "wheels", w)) != h: return False, f"hash mismatch {name}"
        done.append(pin)
    return True, sorted(done)'''),
("permissions for the running agent",
 "Write `decide(role, task, tool, person_says_yes, bucket)`: `\"deny: not in role\"`, `\"deny: task does not need it\"`, then for an acting tool `\"deny: no yes\"` unless the person said yes, then for `order` `\"deny: rate limit\"` when `bucket[\"tokens\"] < 1` (otherwise take a token), else `\"allow\"`.",
'''def decide(role, task, tool, person_says_yes, bucket):
    ...

b = {"tokens": 3}
print(decide("mechanic", "read a fault", "order", False, b), decide("lead", "order a part", "order", True, b))''',
'''try:
    b = {"tokens": 3}
    got = [decide("mechanic", "read a fault", "order", False, b), decide("lead", "read a fault", "order", True, b),
           decide("lead", "order a part", "order", False, b), decide("lead", "order a part", "order", True, b), decide("mechanic", "read a fault", "log", False, b)]
    b2 = {"tokens": 3}; loop = [decide("lead", "order a part", "order", True, b2) for _ in range(50)]
    want = ["deny: not in role", "deny: task does not need it", "deny: no yes", "allow", "allow"]
    if got == want and loop.count("allow") == 3 and b2["tokens"] == 0:
        print("Right: a planted order from a mechanic's question fails at the role; a lead asking a question fails at the task; the order task waits for a person's yes; and a stuck loop of 50 gets 3. Each refusal names its reason for the log.")
    else:
        print(f"Not yet: got {got} and {loop.count('allow')} loop orders; want {want} and 3.")
''' + EX + '''
    print("Not yet: return one of the strings, and change bucket['tokens'] only when an order is allowed.")''',
'''def decide(role, task, tool, person_says_yes, bucket):
    if tool not in ROLES.get(role, set()): return "deny: not in role"
    if tool not in TASK_NEEDS.get(task, set()): return "deny: task does not need it"
    if tool in ACTS and not person_says_yes: return "deny: no yes"
    if tool == "order":
        if bucket["tokens"] < 1: return "deny: rate limit"
        bucket["tokens"] -= 1
    return "allow"'''),
("the record",
 "Write `record(events)`: a chain in which each entry is the event plus `prev` and `h`, where `h` is the HMAC-SHA256 with `LOGGER_KEY` of `canon(entry without h)`. Then `head(log)` returns `{\"count\", \"last\", \"sig\"}` with `sig = HEAD_KEY.sign(canon({\"count\": ..., \"last\": ...})).hex()`, and `log_ok(log, hd)` checks every link, every HMAC and the head.",
'''def record(events):
    out, prev = [], "0" * 64
    for e in events:
        ...
    return out
def head(log):
    ...
def log_ok(log, hd):
    ...

LOG = record(EVENTS); HD = head(LOG); print(log_ok(LOG, HD), HD["count"])''',
'''try:
    LOG = record(EVENTS); HD = head(LOG)
    ok = log_ok(LOG, HD)
    ch = copy.deepcopy(LOG); ch[2]["result"] = "allow"
    cut = LOG[:-1]
    if ok is True and log_ok(ch, HD) is False and log_ok(cut, HD) is False and LOG[1]["prev"] == LOG[0]["h"]:
        print(f"Right: the record verifies; a changed refusal and a cut-off end are both caught. Hand the witness this head: count {HD['count']}, last {HD['last'][:16]}…")
    else:
        print(f"Not yet: verifies {ok}; changed entry {log_ok(ch, HD)}; cut end {log_ok(cut, HD)} (want True, False, False).")
''' + EX + '''
    print("Not yet: compute h with hmac.new(LOGGER_KEY, canon(entry), 'sha256').hexdigest(), and return False rather than raising.")''',
'''def record(events):
    out, prev = [], "0" * 64
    for e in events:
        e = dict(e, prev=prev)
        prev = hmac.new(LOGGER_KEY, canon(e), "sha256").hexdigest()
        out.append(dict(e, h=prev))
    return out
def head(log):
    body = {"count": len(log), "last": log[-1]["h"]}
    return dict(body, sig=HEAD_KEY.sign(canon(body)).hex())
def log_ok(log, hd):
    prev = "0" * 64
    for e in log:
        if e["prev"] != prev or e["h"] != hmac.new(LOGGER_KEY, canon({k: v for k, v in e.items() if k != "h"}), "sha256").hexdigest():
            return False
        prev = e["h"]
    try:
        HEAD_PUB.verify(bytes.fromhex(hd["sig"]), canon({"count": hd["count"], "last": hd["last"]}))
    except InvalidSignature:
        return False
    return hd["count"] == len(log) and hd["last"] == prev'''),
]

NB_TOP = ("An optional project for the end of Stage 12, with no marks. Six steps, each with a check that explains what went wrong and a folded answer. "
          "The bundle, the keys and the roles are given; you write the parts that pack, check, install, permit and record.")
NOTEBOOK = [("md", "## The bundle, the keys and the roles\n\nA stand-in quantised model, its config and four stand-in wheels on the connected side; the publisher's and the logging service's keys; the roles and tasks from Lesson 78."),
            ("code", SETUP)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nThe crossing checklist for two people to sign. Then try the ideas on the project page: real wheels and a real offline install, the OpenSSF signing tool, or the whole red-team suite."),
    ("code", '''try:
    print("CROSSING CHECKLIST, drone base server")
    print("  statement hash (SHA-256):", hashlib.sha256(canon(ST)).hexdigest())
    print("  far side check:", far_side_check(copy_bundle(SRC), ST, SIG, PUB) or "all files match, signature good")
    print("  install:", install(copy_bundle(SRC), LOCK))
    print("  log head for the witness:", {k: (v[:16] + "…" if isinstance(v, str) else v) for k, v in HD.items()})
    print("  prepared by: ____________   checked and installed by: ____________")
except (NameError, TypeError, ValueError, AttributeError, KeyError) as e:
    print("Not finished yet: finish all six steps first.", type(e).__name__)'''),
]

LESSON = dict(
    num=12, slug="stage-12-airgap-pack", stage=12, stage_name="Edge and secure deployment", concept="airgap",
    title="Pack the agent for an air-gapped machine", short="Pack for an air gap",
    lede="Stage 12 in one notebook: a signed bundle with a bill of materials, a check on the far side that names every changed file, an install with no index, permissions by role and task, and a keyed log with a signed head.",
    minutes=120, needs="after Stage 12 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-12-airgap-pack.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python and the cryptography library, so give it a minute. Files go to a temporary folder.",
    pip="cryptography jupyterlab",
    nb_intro="Six steps from a folder on the connected side to a checked, installed and recorded agent on the far side. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("manifest", "manifest"), ("hash-lock", "hash-locked install"), ("digital-signature", "digital signature"), ("ai-bom", "AI bill of materials"), ("rbac", "role-based access control"), ("signed-head", "signed head")],
    prev=("Lesson 81 · Red-teaming your own system", "The last lesson of Stage 12.", "../../lessons/81-red-teaming/"),
    next=("Lesson 82 · Grounded answers with citations", "Stage 13 starts here.", "../../lessons/82-synthesis-citations/"),
    next_text="On to Stage 13: building agentRAG end to end, with answers that cite their sources, refuse without evidence, and are measured as a whole.",
    read=f'<a href="{L76}">Lesson 76</a>, <a href="{L77}">Lesson 77</a>, <a href="{L78}">Lesson 78</a> and <a href="{L80}">Lesson 80</a>.',
)
if RF:
    for s in S:
        s["body"] = s["body"].replace("REFTEXT", RF["text"])
    __doc__ = __doc__.replace("REFNOTE", RF["note"])
