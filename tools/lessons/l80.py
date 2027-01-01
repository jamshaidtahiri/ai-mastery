"""Lesson 80 · Auditing and tamper-evident logs.
Sources opened on 29 Dec 2026: RFC 6962, Certificate Transparency (June 2013, Experimental, obsoleted by RFC 9162), section 2.1: Merkle Tree
Hash with SHA-256, leaf hash over 0x00 followed by the entry, node hash over 0x01 followed by the two subtree hashes, split at the largest power
of two smaller than n, audit path defined recursively. NIST AI 600-1 (July 2024). MITRE ATLAS 2026.10 and the OWASP 2026 lists as named in the
security corner (opened for Lessons 73 and 78).
Experiment (Intel Xeon 2.10 GHz, Python 3.13, l80_ref.py; results l80_results.json): 100 made-up decision entries, four kinds of log (plain, hash
chain, chain with HMAC under a key the attacker lacks, chain with an Ed25519-signed head of count and last hash) against five tamperings. Costs
over 100,000 entries: build and verify each chain; 2,000 entries written with fsync after every 1, 10 and 100; Merkle root and inclusion proofs
for 8, 1,000 and 100,000 entries."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l80_results.json")))
T, C, D, MK, F4 = R["tamper"], R["cost"], R["disk_us_per_entry"], R["merkle"], R["four"]
RFC = "https://www.rfc-editor.org/rfc/rfc6962"
NIST = "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf"
def NB(n): return open(os.path.join(HERE, "l80_nb", n + ".py"), encoding="utf-8").read()

S = []
S.append(dict(id="why", toc="Why a record", h2="A record you can trust afterwards", body=f'''
  <p>Lessons 77 to 79 decided what the agent may load, call and read. Each of those decisions should leave a line in an <a href="{G}audit-log">audit log</a>: who asked, which tool, what was decided and why. When something goes wrong, or when an inspector asks, the log is how you find out what happened.</p>
  <p>That only works if the log tells the truth. The person most likely to want a line changed is the one whose mistake it records, or an attacker covering their tracks, and both may be able to edit the file. A plain text file can be changed without a trace. A <b>tamper-evident</b> log cannot stop the change, but makes it show. This lesson builds one step by step and tests each step against five kinds of tampering.</p>
  <p>What goes in each line: the time, the person, the tool, the decision with its reason (Lesson 78’s “deny: not in role” or “ask a person: no”), the model file’s hash (Lesson 77), and a <b>hash</b> of the arguments and results rather than the text itself. The log must not become a copy of the secrets it watches: a SECRET answer written into a log that mechanics read is a write down (Lesson 79).</p>
'''))

STEPS = stepper_html("asteps", "Worked example: a chain of three entries",
    "Each entry carries the hash of the one before. Press Play, or use Back and Next.",
    "Step-through of a three-entry hash chain, an edit in the middle, and where verification breaks", viewbox="0 0 460 230")

def trow(k): return f"<tr><td>{k}</td>" + "".join(f"<td>{'<b>caught</b>' if v == 'caught' else 'missed'}</td>" for v in T[k].values()) + "</tr>"
S.append(dict(id="chain", toc="Hash chain", h2="Build it: a hash chain, and what it misses", body=f'''
  <p>Start with what a hash gives you (Lesson 76): change one bit of a line and its SHA-256 changes completely. Now put into each entry the hash of the entry before it, called <code>prev</code>, and then hash the whole entry, <code>prev</code> included. That is a <a href="{G}hash-chain">hash chain</a>.</p>
  <div class="note"><b>Worked example.</b> Entry 1 has prev = 000…0 and its hash is a1. Entry 2 has prev = a1 and its hash is b2. Entry 3 has prev = b2 and its hash is c3.<br>
   Change a word in entry 2: its hash is no longer b2. Either you leave the stored b2, and checking entry 2 fails, or you write the new hash, and entry 3’s prev (still b2) no longer matches. Delete entry 2: entry 3’s prev points at a missing hash. Either way the check stops at the change.</div>
  {{STEPS}}
  <p>We built four logs of 100 entries and tried five tamperings on each:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>log</th>{"".join(f"<th>{k}</th>" for k in T["plain"])}</tr></thead><tbody>{"".join(trow(k) for k in T)}</tbody></table></div>
  <p>The signed head’s row assumes the checker knows the newest head, as the next section explains. A plain chain catches every clumsy edit. But it has two holes. Someone who can edit the file can also <b>recompute</b> every hash after their change, and the chain is perfect again. And cutting off the newest entries leaves a shorter chain that is still perfect. The next two rows close one hole each.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="keys", toc="Keys and heads", h2="Close the holes: a key for the chain, a signature for the head", body=f'''
  <ul>
   <li><b>HMAC.</b> Instead of a plain hash, each entry gets a hash mixed with a secret key, an <a href="{G}hmac">HMAC</a>. Without the key nobody can compute a valid one, so recomputing the chain after an edit fails. The key must belong to the logging service, never to the agent or to whoever might tamper. It did not help with cutting the end off: a shorter chain of valid HMACs is still valid.</li>
   <li><b>A <a href="{G}signed-head">signed head</a>.</b> Every so often the logging service signs a small statement, the head: how many entries there are and the last hash. A shorter log no longer matches the count, and a recomputed one no longer matches the last hash; nobody without the private key can sign a new head. This caught all five, but only because the checker held the newest head. An attacker without the key can still cut the log back to an <i>earlier</i> signed head and show that older head, which is still valid; and entries written since the last head can be cut unseen until the next one is signed. So sign heads often, and check against the newest head the witness holds, not the one that sits beside the log.</li>
   <li><b>Give the head away.</b> A signed head kept only in the same place as the log can be replaced together with the log, by someone who also has the key. Send each head to someone who cannot edit the log, such as a second machine, a security officer, or a printout in a safe. That copy is the <b>witness</b>. Tomorrow’s log must extend yesterday’s head: same entries up to yesterday’s count, then more.</li>
  </ul>
  <p>The costs are small. On our Xeon, adding an entry to a plain log took {C["plain"]["append_us"]} µs, to a hash chain {C["chain"]["append_us"]} µs and to an HMAC chain {C["chain+hmac"]["append_us"]} µs. Signing a head took {C["sign_head_us"]} µs. Checking a whole chain of 100,000 entries took {C["chain"]["verify_all_s"]} s. The real cost is the disk: writing an entry and forcing it to disk (fsync) every time cost {D["fsync every 1"]} µs an entry, every 10 entries {D["fsync every 10"]} µs, and every 100 entries {D["fsync every 100"]} µs. Forcing less often is faster, but a power cut loses the entries since the last force; choose by how many decisions you can afford to lose.</p>
'''))

M3 = MK["100000"]
S.append(dict(id="merkle", toc="Merkle proofs", h2="Prove one entry without handing over the log", body=f'''
  <p>An inspector asks: “Was the order refused at 10:41 really logged?” With a chain, proving it means handing over and checking every entry up to then. A <a href="{G}merkle-tree">Merkle tree</a> answers with a handful of hashes. Pair up the entries’ hashes, hash each pair, pair up those, and so on, until one hash is left: the root. Sign the root instead of the last hash.</p>
  <div class="note"><b>Worked example with four entries A, B, C, D.</b> Leaves: h(A), h(B), h(C), h(D). Next level: h(A,B) and h(C,D). Root: h(h(A,B), h(C,D)).<br>
   To prove C is in the log, hand over C and two hashes: h(D) and h(A,B). The inspector computes h(C), then h(C,D) from h(C) and h(D), then the root from h(A,B) and h(C,D), and compares it with the signed root. Change C and the root comes out different.<br>
   Each level halves the count, so a proof needs about log₂(n) hashes: 2 for 4 entries, 10 for 1,000, 17 for 100,000.</div>
  <p>We used the hashing from <a href="{RFC}">RFC 6962</a>, the Certificate Transparency standard that public web certificates are logged with: a leaf is hashed with a 0x00 byte in front and a pair with 0x01 in front, so a leaf can never be passed off as a pair. For 100,000 entries the proof was {M3["proof_hashes"]} hashes, {M3["proof_bytes"]} bytes, and checking it took {M3["verify_us"]} µs; building the whole tree took {M3["build_s"]} s. A changed entry failed its proof every time.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Tamper lab", h2="Try it: tamper with the log", body='''
  <p>Pick a log and a tampering, then run the checks a reviewer would run.</p>
  <div class="ctl">
   <label>log <select id="ak"><option value="plain">plain lines</option><option value="chain">hash chain</option><option value="hmac">chain + HMAC</option><option value="head" selected>chain + signed head</option></select></label>
   <label>tampering <select id="aa"><option value="change">change entry 40</option><option value="delete">delete entry 40</option><option value="swap">swap 40 and 41</option><option value="recompute">change 40, recompute hashes</option><option value="cut">cut off the last 10</option></select></label>
   <label><input type="checkbox" id="aw" checked> a witness has yesterday’s head</label>
   <button id="ago" class="pri">Check the log</button></div>
  <div class="res" id="ares" aria-live="polite"></div>
  <pre id="alog" class="small" style="max-height:16rem;overflow:auto"></pre>
  <ol class="try">
   <li>With a hash chain, which tampering gets through? What would the attacker need to be able to do?</li>
   <li>With chain + HMAC, cut off the last 10. Why does the key not help?</li>
   <li>With a signed head but no witness, could someone who also has the signing key hide a deletion?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: logging on a small device", body=f'''
  <ul>
   <li><b>The hashing is cheap; the disk is not.</b> A chain entry cost {C["chain"]["append_us"]} µs of processor time on our Xeon, while forcing every entry to disk cost {D["fsync every 1"]} µs. We did not measure a board; on SD cards and small flash drives forcing is usually much slower, and every write wears the card a little. Force in small batches.</li>
   <li><b>Ship heads, not logs.</b> A drone in the field can send a signed head of {32 + 8 + 64} bytes or so (a hash, a count and a signature) over a thin radio link, and the full log when it is back at base. The base checks the log extends every head it received.</li>
   <li><b>Keep the key off the device if you can.</b> A captured device with its HMAC key or signing key can forge its own past. A hardware security chip that signs but never reveals the key is the usual answer.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: what the log is for", body='''
  <ul>
   <li><b>OWASP Top 10 for Agentic Applications</b>: after ASI08 Cascading Failures or ASI10 Rogue Agents the first question is which agent did what, in what order, on whose authority. A log you can trust is how you answer it, and how you notice what the other controls missed.</li>
   <li><b>Log decisions, not secrets.</b> Hash arguments and results; keep the text in its own labelled store. A log of SECRET answers is itself SECRET.</li>
   <li><b>Separate the duties.</b> The agent writes entries; only the logging service holds the key; a third party keeps the heads; a fourth reviews. No one person can both act and erase the record of acting.</li>
   <li><b>A log nobody reads protects nothing.</b> Decide in advance who reviews which entries, how often, and what a refusal spike or a sudden quiet period means.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet the same idea", body='''
  <ul>
   <li><b>A bound, numbered logbook.</b> Ships, aircraft and pharmacies keep logs in bound books with numbered pages, written in ink. A torn-out page shows as a gap in the numbers. That is the hash chain’s idea in paper.</li>
   <li><b>The ship’s log countersigned by the captain each day.</b> The signature at the bottom of a page is a signed head: later pages cannot quietly replace that one.</li>
   <li><b>Certificate Transparency.</b> Every certificate your browser trusts for a website is recorded in public Merkle-tree logs (RFC 6962), so a wrongly issued certificate cannot be hidden.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("Make it show", "Sections 1–3 · what to log, hash chain, keys and heads", ["why", "chain", "keys"]),
         ("Prove one entry", "Section 4 · Merkle proofs", ["merkle"]),
         ("Try and keep it", "Sections 5–8, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In a hash chain, what does each entry contain besides its own data?", ["The hash of the entry before it", "The whole previous entry, copied in full", "A timestamp from the internet", "The private key"], 0, "That link is what makes a gap or edit show.",
   [None, "Only its hash.", "Time is local data.", "Keys never go in the log."]],
  ["Which tampering did a plain hash chain miss?", ["Deleting one entry from the middle of the log, then saving it", "Swapping two entries", "Changing one entry and recomputing all later hashes", "Changing one entry and nothing else"], 2, "Anyone can recompute plain hashes.",
   ["The next prev no longer matched.", "The prev links broke.", None, "Its hash no longer matched."]],
 ],
 "q2": [
  ["How many hashes did the proof for one of 100,000 entries need?", ["100,000, one for each entry in the whole log", "17", "1", "50,000"], 1, "About log₂(n).",
   ["That is the whole log.", None, "One is the root only.", "Half the log is far too many."]],
  ["Why does RFC 6962 hash a leaf with 0x00 in front and a pair with 0x01?", ["To make hashing faster on small devices", "To save space", "So a leaf can never pass as a pair", "To sort the leaves"], 2, "Different prefixes, different kinds.",
   ["It is the same speed.", "It adds a byte.", None, "Order comes from position."]],
 ],
 "final": [
  ["What does a tamper-evident log do?", ["Makes changes show", "Stops anyone writing to it", "Encrypts the entries", "Deletes old entries"], 0, "It cannot prevent, only reveal.",
   [None, "The agent must write to it.", "That is a different property.", "Retention is a separate choice."]],
  ["Why did HMAC catch “change one, recompute hashes”?", ["HMAC is longer than SHA-256, so it is much harder for anyone to forge", "HMAC entries cannot be read", "The attacker could not compute valid HMACs without the key", "The chain was shorter"], 2, "The key belongs only to the logging service.",
   ["Same length.", "They are readable.", None, "Length did not change."]],
  ["Which log caught cutting off the last 10 entries?", ["Plain lines", "Hash chain, checked from the first entry", "Chain + HMAC", "Chain + signed head"], 3, "The head records the count.",
   ["Nothing checks it.", "A shorter chain is still a chain.", "A shorter chain of valid HMACs is valid.", None]],
  ["Why send each signed head to a witness?", ["To make the log faster to write and to check later", "So someone who also has the key cannot replace log and head together", "To save disk", "To encrypt it"], 1, "The witness cannot edit the log.",
   ["Speed is not the point.", None, "Heads are tiny anyway.", "Heads are not secret."]],
  ["Forcing every entry to disk cost about 104 µs; every 100 entries, about 4.5 µs. What is the trade?", ["Faster, but a power cut loses the last batch", "No trade: batching is always better in every possible way", "Batching breaks the hash chain", "Batching needs a network"], 0, "Choose by what you can afford to lose.",
   [None, "It risks recent entries.", "The chain is unchanged.", "It is all local."]],
  ["What should the log hold for a tool call’s arguments?", ["The full text, including any secrets", "Nothing", "A hash of them", "The model’s weights"], 2, "Record that it happened, not the secret itself.",
   ["The log would become secret.", "Then nothing can be checked.", None, "Unrelated."]],
  ["An inspector wants proof that one entry is in a 100,000-entry log. What do you give?", ["The whole log", "The entry, its Merkle proof and the signed root", "Only the root, signed by the logging service’s key", "The private key"], 1, "About 17 hashes and a signature.",
   ["Far more than needed.", None, "The root alone proves nothing about one entry.", "Never."]],
  ["Who should hold the HMAC key?", ["The agent, since it writes the entries", "Everyone, for convenience", "Nobody; it is thrown away", "Only the logging service"], 3, "The one that might tamper must not hold it.",
   ["Then it could forge entries.", "Then anyone could forge.", "Then nothing can be checked.", None]],
 ],
}

STEPSJS = r'''
const AS=[['entry 1','Entry 1: prev = 000…0. Hash the entry: a1.',0],['entry 2','Entry 2: prev = a1. Hash it: b2.',0],['entry 3','Entry 3: prev = b2. Hash it: c3. The chain is complete.',0],
 ['edit 2','Someone changes a word in entry 2. Its hash is now x9, not b2.',1],['check','Checking: entry 1 fine; entry 2’s stored hash b2 ≠ x9, or if they wrote x9, entry 3’s prev b2 ≠ x9. The check stops at the change.',2]];
function drawA(st,i){i=Math.max(0,Math.min(i,AS.length-1));const s=AS[i];let h='';const n=Math.min(i+1,3);
 for(let j=0;j<n;j++){const bad=s[2]>0&&j===1,warn=s[2]===2&&j>=1;const x=20+j*150;
  h+=`<rect x="${x}" y="60" width="130" height="90" rx="8" style="fill:var(--card);stroke:var(--${warn?'hot':bad?'hot':'acc'})"/>`;
  h+=`<text x="${x+10}" y="82" style="font:600 12px var(--f-mono);fill:var(--ink)">entry ${j+1}</text>`;
  h+=`<text x="${x+10}" y="104" style="font:12px var(--f-mono);fill:var(--mute)">prev ${['000…0','a1','b2'][j]}</text>`;
  h+=`<text x="${x+10}" y="126" style="font:12px var(--f-mono);fill:var(--${bad?'hot':'ink'})">hash ${bad?'x9':['a1','b2','c3'][j]}</text>`;
  if(j<n-1)h+=`<line x1="${x+130}" y1="105" x2="${x+150}" y2="105" style="stroke:var(--mute)"/>`}
 if(s[2]===2)h+=`<text x="20" y="190" style="font:600 13px var(--f-body);fill:var(--hot)">check fails at entry 2</text>`;return h}
AM.stepper('asteps',{steps:AS.map(x=>[x[0],x[1],'']),draw:drawA});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const TBL={plain:{change:0,delete:0,swap:0,recompute:0,cut:0},chain:{change:1,delete:1,swap:1,recompute:0,cut:0},hmac:{change:1,delete:1,swap:1,recompute:1,cut:0},head:{change:1,delete:1,swap:1,recompute:1,cut:1}};
const WHY={change:'entry 40’s hash no longer matches its contents',delete:'entry 41’s prev points at a hash that is gone',swap:'entry 40’s prev no longer matches the entry before it',
 recompute:{chain:'every hash was recomputed, so the chain is perfect again',hmac:'the attacker has no key, so the recomputed HMACs are wrong',head:'the new last hash does not match the signed head'},
 cut:{plain:'',chain:'a shorter chain is still a perfect chain',hmac:'a shorter chain of valid HMACs is still valid',head:'the signed head says 100 entries; there are 90'}};
function go(){const k=$('ak').value,a=$('aa').value,w=$('aw').checked;const hit=TBL[k][a];const log=[];
 log.push('log: '+$('ak').selectedOptions[0].text+'\ntampering: '+$('aa').selectedOptions[0].text+'\n');
 if(k==='plain')log.push('plain lines: there is nothing to check, so every edit is invisible.');
 else{const why=typeof WHY[a]==='string'?WHY[a]:WHY[a][k];log.push((hit?'CAUGHT: ':'missed: ')+why)}
 if(k==='head')log.push(w?'witness: yesterday’s head is held elsewhere, so even someone with the signing key cannot rewrite what it covers.':'no witness: someone who also holds the signing key could replace the log and its head together.');
 $('ares').innerHTML=`<div><span>Tampering</span><b>${hit?'caught':'missed'}</b></div><div><span>Witness</span><b>${k==='head'?(w?'yes':'no'):'–'}</b></div>`;
 $('alog').textContent=log.join('\n')}
['ak','aa','aw'].forEach(i=>$(i).oninput=go);$('ago').onclick=go;go();
'''

LESSON = dict(
    num=80, slug="80-auditing", stage=12, stage_name="Edge and secure deployment", concept="audit",
    title="Auditing and tamper-evident logs", short="Auditing and tamper-evident logs",
    lede="A log is only useful if it tells the truth afterwards. You will chain entries by their hashes, key the chain, sign its head, test each against five tamperings, and prove one entry with a Merkle proof of 17 hashes.",
    minutes=45, needs="needs Lesson 78",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-80-auditing.ipynb",
    nb_note="Everything runs in the browser version; the first start downloads Python and the cryptography library, so give it a minute.",
    nb_intro="Now build it yourself: find the first bad entry, check that today’s log extends yesterday’s signed head, and write the Merkle proof.",
    keyterms=[("audit-log", "audit log"), ("hash-chain", "hash chain"), ("hmac", "HMAC"), ("signed-head", "signed head"), ("merkle-tree", "Merkle tree")],
    prev=("Lesson 79 · Clearance-aware retrieval", "Only the documents this person may read.", "../79-clearance-retrieval/"),
    next=("Lesson 81 · Red-teaming your own system", "Attack it before someone else does.", "../81-red-teaming/"),
    next_text="Every control in this stage was tested one at a time. Lesson 81 attacks the whole system at once, with every attack named from the 2026 lists, and the log from this lesson shows what each one did.",
    read=f'<a href="{RFC}">RFC 6962</a>, section 2.1 (Merkle hash trees), short and readable; then <a href="{NIST}">NIST AI 600-1</a>, the actions under Information Integrity and Information Security, for what an organisation is expected to record.',
)

CHEAT = dict(
    lede="Four kinds of log against five tamperings, what each costs, and a Merkle proof in four leaves. Prints on one sheet.",
    key_aria="chain each entry to the previous hash; key it with HMAC; sign a head of count and last hash and give it to a witness; prove one entry with a Merkle path of about log2 n hashes",
    key=[(None, "h = hash(entry + prev)", "Head", "sign(count, last)"), ("Proof", "≈ log₂ n hashes", "Leaf / node", "0x00 / 0x01")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An <a href="../../../glossary/#audit-log">audit log</a> must show tampering. A <a href="../../../glossary/#hash-chain">hash chain</a> catches clumsy edits; an <a href="../../../glossary/#hmac">HMAC</a> stops recomputing; a signed head given to a witness stops cutting and replacing. A <a href="../../../glossary/#merkle-tree">Merkle tree</a> proves one entry with a few hashes.</p>'),
     dict(h="What caught what", body='<table><tr><td>plain</td><td class="eq">nothing</td></tr><tr><td>chain</td><td class="eq">edit, delete, swap</td></tr><tr><td>+ HMAC</td><td class="eq">+ recompute</td></tr><tr><td>+ signed head</td><td class="eq">+ cut the end</td></tr></table>'),
     dict(h="Costs (Xeon)", body=f'<table><tr><td>chain entry</td><td class="eq">{C["chain"]["append_us"]} µs</td></tr><tr><td>sign a head</td><td class="eq">{C["sign_head_us"]} µs</td></tr><tr><td>fsync each / per 100</td><td class="eq">{D["fsync every 1"]} / {D["fsync every 100"]} µs</td></tr><tr><td>proof, 100,000 entries</td><td class="eq">{M3["proof_hashes"]} hashes</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Log hashes, not secrets.</li><li>The agent never holds the key.</li><li>Heads go to a witness.</li><li>Someone must read it.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>e["prev"] = prev; e["h"] = prev = hmac.new(KEY, line(e).encode(), "sha256").hexdigest()\nhead = {"count": n, "last": prev, "sig": SK.sign(...)}          # to the witness\nleaf = sha256(b"\\x00" + entry); node = sha256(b"\\x01" + left + right)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Every cell runs in the browser lab; the log entries are made up.")
NOTEBOOK = [
 ("md", "## 0. Set up"),
 ("code", NB("c0")),
 ("md", "## 1. A hash chain"),
 ("code", NB("c1")),
 ("md", "## 2. Five tamperings against four logs"),
 ("code", NB("c2")),
 ("md", "## 3. A Merkle tree and an inclusion proof"),
 ("code", NB("c3")),
 ("md", "## Try changing this\n\n- Add the model file's SHA-256 from Lesson 77 to every entry, and show that swapping the model mid-log is visible in the entries.\n- Sign a Merkle root instead of the last hash, and prove entry 777 of a 100,000-entry log to an \"inspector\" function that sees only the entry, the proof and the signed root.\n- Time `verify_chain` on 100,000 entries, and compare with checking one Merkle proof."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l80_yt.py"))

F = "../lessons/80-auditing/"
TERMS = [
 dict(id="audit-log", name="Audit log", also="audit trail, decision log", defn="A record of who did what and what was decided, kept so it can be checked afterwards; for an agent, every tool call, refusal and approval.",
      phys="Each entry holds the time, the person, the tool, the decision with its reason and a hash of the arguments, never the secret text itself.", first=(F + "#why", "Lesson 80 · 1 Why a record"), rel=["hash-chain", "hmac", "merkle-tree"]),
 dict(id="hash-chain", name="Hash chain", also="hash-linked log, append-only chain", defn="A list in which each entry includes the hash of the entry before it, so changing, removing or reordering an entry breaks every link after it.",
      phys=f"It caught a changed, a deleted and two swapped entries out of 100, but not an attacker who recomputed every hash, nor cutting off the last 10; an entry cost {C['chain']['append_us']} µs.", first=(F + "#chain", "Lesson 80 · 2 Hash chain"), rel=["audit-log", "hmac", "manifest"]),
 dict(id="signed-head", name="Signed head", also="signed tree head, log checkpoint, witness", defn="A short statement of a log’s size and latest hash (or Merkle root), signed by the logging service and kept by someone who cannot edit the log, so later versions must extend it.",
      phys=f"Of five tamperings on a 100-entry log, only the chain with a signed head caught all five, including cutting off the last 10; signing one took {C['sign_head_us']} µs.", first=(F + "#keys", "Lesson 80 · 3 Keys and heads"), rel=["hash-chain", "hmac", "digital-signature", "merkle-tree"]),
 dict(id="merkle-tree", name="Merkle tree", also="hash tree, inclusion proof, audit path", defn="A tree of hashes in which each node is the hash of its two children, so one root fixes every leaf and one leaf can be proved with about log₂(n) hashes.",
      phys=f"For 100,000 log entries a proof was {M3['proof_hashes']} hashes, {M3['proof_bytes']} bytes, checked in {M3['verify_us']} µs, with RFC 6962’s hashing.", first=(F + "#merkle", "Lesson 80 · 4 Merkle proofs"), rel=["hash-chain", "audit-log"]),
]
