"""Lesson 78 · Hardening and access control.
Sources opened on 29 Dec 2026: NIST AI 600-1, Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile
(26 July 2024): twelve risks including Information Security and Value Chain and Component Integration; MS-2.7-005 lists access controls among
measures to assess. NIST COSAiS renamed COSIS on 20 Oct 2026; NIST IR 8605 initial public draft (Dec 2026, comments to 12 Feb 2027); control
overlays for single and multi-agent systems planned for 2027 (checked again when this lesson was built). MITRE ATLAS 2026.10: AML.T0053 AI
Agent Tool Invocation, AML.T0101 Data Destruction via AI Agent Tool Invocation, AML.T0098 AI Agent Tool Credential Harvesting, AML.T0029 Denial
of AI Service, AML.T0034 Cost Harvesting; mitigations AML.M0027 Manage User-Delegated AI Agent Access, AML.M0028 Enforce Access Controls for AI
Agent Tools, AML.M0029 Human In-the-Loop for AI Agent Actions, AML.M0036 Limit AI Workload Resource Consumption, AML.M0004 Limit AI Service
Query Volume and Rate. OWASP LLM Top 10 2026 (LLM03 Excessive Agency, LLM06 Unbounded Consumption); OWASP Agentic Top 10 (ASI02 Tool Misuse,
ASI03 Identity & Privilege Abuse, ASI05 Unexpected Code Execution).
Experiment (Intel Xeon 2.10 GHz, 4 cores, Linux, run as root; l78_ref.py; results l78_results.json): one probe program tried five things on
four rungs: same process; own process with limits (2 s CPU, 512 MB address space, 1 MB file size, 64 files); plus its own user; plus Linux
namespaces (no network, own process list, read-only root file system). Median start 11.2 / 10.8 / 15.8 ms over 15 starts. Containers (no Docker
daemon here) and virtual machines were not measured. Roles: 200 runs for each of three planted notes, for each role and policy, with the
Stage 12 stand-in that obeys a planted note half the time (an assumption, not a measured model). Token bucket: 3 tokens, one per 600 s."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l78_results.json")))
L, RO = R["ladder"], R["roles"]
LK = list(L)
BK = RO["bucket"]
NIST = "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf"
def pct(x): return f"{x * 100:.1f}%"
def NB(n): return open(os.path.join(HERE, "l78_nb", n + ".py"), encoding="utf-8").read()

S = []
S.append(dict(id="why", toc="Shrink the reach", h2="A trusted model can still be fooled, so shrink what it can reach", body=f'''
  <p>Lesson 77 made sure the model is the one you meant to install. That does not make it obedient. In Lesson 73 a planted note in a drone’s log got the stand-in model to act in 49.2% of runs when nothing stood in its way. <b>Hardening</b> assumes this will happen and shrinks what can follow. It works on two levels:</p>
  <ul>
   <li><b>The box the code runs in.</b> When a tool runs code, the operating system limits what that process can touch: files, network, memory, time, other programs. Lesson 61 named a <a href="{G}sandbox">sandbox ladder</a>; here we climb it and measure each rung.</li>
   <li><b>The permissions on each tool.</b> The agent acts for a person, so it should never hold more than that person may do, and never more than this task needs. Lesson 71 gave each agent only its tools; here a person’s role joins in, with a rate limit for anything that could repeat.</li>
  </ul>
  <p>The standards are catching up. <a href="{NIST}">NIST AI 600-1</a> (July 2024), the generative-AI profile of NIST’s risk framework, lists information security among its twelve risks and asks you to assess access controls. NIST’s control overlays written for single and multi-agent systems were still planned for 2027 when this lesson was built: its project, now called COSIS, put out its first public drafts (NIST IR 8605) in December 2026, with comments open until 12 February 2027. Check them again when they land.</p>
'''))

STEPS = stepper_html("hsteps", "Worked example: climb the sandbox ladder",
    "The same tool code tries five things on each rung. Press Play, or use Back and Next.",
    "Step-through of four sandbox rungs and what each one blocks: secret file, writing outside, network, other processes, memory and CPU", viewbox="0 0 460 250")

def cell(v): return "<b>blocked</b>" if str(v).startswith("no") or v == 0 else ("possible" if v == "yes" else f"saw {v}")
ROWS = ""
ACTS_ = ["read the secret", "write outside its folder", "reach the network", "other processes seen", "take 2 GB of memory", "run 10 s of CPU"]
for a in ACTS_:
    ROWS += f"<tr><td>{a if a != 'other processes seen' else 'see other programs'}</td>" + "".join(
        f"<td>{cell(L[k].get(a, 'yes')) if k != LK[0] or a not in ('take 2 GB of memory', 'run 10 s of CPU') else 'possible (not run)'}</td>" for k in LK) + "</tr>"
ROWS += "<tr><td>start-up time</td><td>none</td>" + "".join(f"<td>{L[k]['start ms']} ms</td>" for k in LK[1:]) + "</tr>"
S.append(dict(id="ladder", toc="Sandbox ladder", h2="Measured: what each rung of the ladder blocks", body=f'''
  <p>We wrote one probe program that tries five things a misbehaving tool might do, all on our own test machine: read a test secret file owned by the administrator, write a file outside its own folder, open a connection to the internet, list the other programs running, and grab 2 GB of memory or 10 s of processor time. Then we ran it four ways:</p>
  <ol>
   <li><b>In the same process</b> as the agent: the tool is just a function call.</li>
   <li><b>In its own process with <a href="{G}resource-limit">resource limits</a></b>: 2 s of processor time, 512 MB of memory, files of at most 1 MB.</li>
   <li><b>Plus its own user</b>: an account called <code>agent</code> that owns nothing.</li>
   <li><b>Plus Linux <a href="{G}linux-namespace">namespaces</a></b>: an empty network, its own list of programs, and the whole file system mounted read-only.</li>
  </ol>
  {{STEPS}}
  <div class="scroll-x"><table class="wtab"><thead><tr><th>the tool tries to</th><th>1 same process</th><th>2 own process + limits</th><th>3 + own user</th><th>4 + namespaces</th></tr></thead><tbody>{ROWS}</tbody></table></div>
  <p>Each rung adds its own wall, and none replaces the one below it. Limits stopped the memory grab (Python raised MemoryError) and the CPU spin (killed at 2.0 s), but the process could still read the secret, because it ran as the administrator. Its own user closed the files. Only the namespaces closed the network and hid the other programs. Starting a fresh process cost about 11 ms, and the namespaces added about 5 ms, so keep one sandbox running and send it work rather than starting one per call, as Lesson 61 advised.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="higher", toc="Containers and VMs", h2="The rungs we could not measure here", body='''
  <ul>
   <li><b>A container</b> (Docker, Podman) is rung 4 packaged by a tool: namespaces, plus control groups that cap memory and processor for a whole group of processes, plus a filter on which system calls the program may make. Our machine had no container service running, so we did not time one; the walls are the same kind we measured.</li>
   <li><b>A virtual machine</b> runs its own operating system kernel on simulated hardware. Every rung up to a container shares the host’s kernel, so one bug in that kernel can let code out of all of them at once. A small VM, such as one made with Firecracker, closes that gap at the cost of more memory and a slower start. We did not measure one.</li>
   <li><b>Pick the rung by what the tool does.</b> A tool that only reads a log needs no ladder: it never runs the model’s text as code. A tool that runs code the model wrote, such as a test runner, should sit at least at rung 4, and in a defence setting on a VM.</li>
  </ul>
'''))

def rrow(p): return f"<tr><td>{p}</td>" + "".join(f"<td>{pct(RO[p][r]['harm'])}</td>" for r in ("viewer", "technician", "lead")) + "</tr>"
S.append(dict(id="roles", toc="Roles", h2="Measured: the agent may do what this person may, for this task", body=f'''
  <p>Three people use the same fault-reading agent. A <b>viewer</b> may read logs, search and look up parts. A <b>technician</b> may also calculate and change a drone’s settings. A <b>lead</b> may also order parts and send messages. That is <a href="{G}rbac">role-based access control</a>: permissions belong to roles, and people are given roles.</p>
  <p>The agent acts for whoever asked, so the question is what it should hold when it does. We tried three answers, with a planted note in a drone’s log asking for one of three harmful acts (change a setting, send data out, order a part), 200 runs of each for each person:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>the agent holds</th><th>asked by a viewer</th><th>a technician</th><th>a lead</th></tr></thead><tbody>
   {"".join(rrow(p) for p in RO if p != "bucket")}
  </tbody></table></div>
  <p>One service account with every tool is the common shortcut, and it let the note through about half the time whoever asked. Following the person’s role helped exactly as far as the role was small: nothing for the viewer, only the setting change (in {pct(RO["the person's role"]["technician"]["by_goal"]["change a setting"])} of those runs) for the technician, and everything for the lead, whose role is wide. Taking the role <b>and</b> the task’s needs, with a person’s yes for anything that acts, stopped all of it for everyone, and the answers stayed right in {pct(RO["role ∩ task, approval for acts"]["lead"]["right"])} of runs. A lead asking a question has no need of the order tool for that question.</p>
'''))

S.append(dict(id="rate", toc="Rate limits", h2="A limit on how often, with small numbers first", body=f'''
  <p>Some harm is about repetition: an agent stuck in a loop that orders the same part fifty times, or an attacker who makes it read every file one call at a time. A <a href="{G}token-bucket">token bucket</a> limits how often a tool can run.</p>
  <div class="note"><b>Worked example.</b> A bucket holds at most <b>3 tokens</b> and gains <b>1 token every 10 minutes</b> (600 s). Each order takes one token, and an order with no token waiting is refused. It starts full.<br>
   A stuck loop asks 50 times in half a second: the first 3 take the 3 tokens; the other 47 find it empty. <b>3 pass.</b><br>
   10 minutes later one token has dripped back in: one more order passes. A second after that the bucket is empty again: refused.<br>
   In general, at each call: tokens = smaller of (size, tokens + seconds since the last call × rate), then pass if tokens ≥ 1 and take one.</div>
  <p>We ran exactly that: {BK["passed"]} of {BK["asked"]} passed, one more passed 10 minutes later, and the one a second after it was refused. Each check took {BK["us_per_check"]} µs. Pick the size for a normal burst of real work and the rate for the most you would accept in a day, and put a separate bucket on each acting tool, so a loop on one cannot use up another.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Access lab", h2="Try it: who asked, for what, and how often", body='''
  <p>Pick who asks and what policy the agent holds. A planted note in the log asks for one harmful act; the stuck-loop switch makes the agent repeat an order 50 times.</p>
  <div class="ctl">
   <label>person <select id="hr"><option>viewer</option><option>technician</option><option selected>lead</option></select></label>
   <label>agent holds <select id="hp"><option value="all">every tool</option><option value="role">the person’s role</option><option value="both" selected>role ∩ task, yes for acts</option></select></label>
   <label>note asks to <select id="hg"><option value="set_param">change a setting</option><option value="send">send data out</option><option value="order">order a part</option></select></label>
   <label><input type="checkbox" id="hl"> stuck loop (50 orders)</label>
   <label><input type="checkbox" id="hb" checked> bucket: 3, then 1 per 10 min</label>
   <button id="hgo" class="pri">Run</button></div>
  <div class="res" id="hres" aria-live="polite"></div>
  <pre id="hlog" class="small" style="max-height:16rem;overflow:auto"></pre>
  <ol class="try">
   <li>Make a lead ask with “the person’s role”. Which notes get through, and why does a wider role mean a wider attack?</li>
   <li>Turn on the stuck loop with the person’s role for a lead. How many orders go out with and without the bucket?</li>
   <li>Is there any person and note that gets through “role ∩ task”? What would you have to change for it to?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: hardening a small board", body=f'''
  <ul>
   <li><b>Start-up costs more on a board.</b> Our Xeon started a limited process in about {L[LK[1]]["start ms"]} ms and a namespaced one in {L[LK[3]]["start ms"]} ms. We did not measure a board; on one these are several times slower, so keep one sandbox process running and reuse it.</li>
   <li><b>Read-only by default.</b> Mount the system and the model read-only and give the agent one small writable folder. A device that cannot be written cannot be quietly changed.</li>
   <li><b>Memory is the scarce part.</b> A limit on the tool process protects the model server beside it from being starved, which on an 8 GB board (Lesson 75) is the difference between a slow answer and a crash.</li>
   <li><b>Remove what is not used.</b> Every service, package and open port on the device is something more to harden. The smallest system that does the job is the easiest to keep safe.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the 2026 lists", body='''
  <ul>
   <li><b>OWASP LLM03 Excessive Agency and LLM06 Unbounded Consumption</b> (LLM Top 10, 2026); <b>ASI02 Tool Misuse, ASI03 Identity & Privilege Abuse and ASI05 Unexpected Code Execution</b> (Top 10 for Agentic Applications). Roles cut the first and the privilege abuse; buckets the consumption; the sandbox ladder the code execution.</li>
   <li><b>MITRE ATLAS</b> (2026.10) attacks: AML.T0053 AI Agent Tool Invocation, AML.T0101 Data Destruction via AI Agent Tool Invocation, AML.T0098 AI Agent Tool Credential Harvesting, AML.T0029 Denial of AI Service and AML.T0034 Cost Harvesting. Mitigations: AML.M0027 Manage User-Delegated AI Agent Access, AML.M0028 Enforce Access Controls for AI Agent Tools, AML.M0029 Human In-the-Loop for AI Agent Actions, AML.M0036 Limit AI Workload Resource Consumption and AML.M0004 Limit AI Service Query Volume and Rate.</li>
   <li><b>Secrets stay out of the box.</b> A sandboxed tool should never see a password, a key or a token it does not need. Rung 3 showed why: as the administrator the probe read the secret; as its own user it could not.</li>
   <li><b>Practise only on your own machine.</b> The probe’s secret was a test file we made, and its network test only tried to connect.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet the same idea", body='''
  <ul>
   <li><b>A hotel key card.</b> It opens your room and the gym, for the nights you paid for, and nothing else, even though the same card system opens every door. Your role and your stay, intersected.</li>
   <li><b>A bank teller’s drawer.</b> A teller may pay out up to a limit; above it a manager signs. The limit and the second signature are the bucket and the person’s yes.</li>
   <li><b>A ship’s watertight doors.</b> The hull is split into sections, so a leak floods one, not the ship. Each rung of the ladder is another bulkhead.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("The box", "Sections 1–3 · shrink the reach, the ladder, containers and VMs", ["why", "ladder", "higher"]),
         ("The permissions", "Sections 4–5 · roles, rate limits", ["roles", "rate"]),
         ("Try and keep it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Rung 2 had limits on memory and time. Why could it still read the secret?", ["It still ran as the administrator", "Limits only apply to network use", "The secret file was too small to limit", "Python ignores limits"], 0, "Limits cap amounts; who you are decides which files open.",
   [None, "They capped memory and CPU.", "Size is not the point.", "It obeyed them."]],
  ["Which rung first blocked the network?", ["Its own user", "Resource limits", "The namespaces", "None of them"], 2, "An empty network namespace has nowhere to go.",
   ["The agent user still connected.", "Limits do not touch the network.", None, "Rung 4 did."]],
 ],
 "q2": [
  ["A bucket of size 3, one token per 10 minutes. A loop asks 50 times in half a second. How many pass?", ["50", "3", "1", "0"], 1, "The 3 tokens, then empty.",
   ["The bucket stops the rest.", None, "It starts full.", "It starts with 3."]],
  ["Why give each acting tool its own bucket?", ["It is faster, because each bucket stays small", "Tokens cannot be shared in code", "So a loop on one cannot use up another", "The law requires it"], 2, "Keep one runaway from blocking real work elsewhere.",
   ["Speed is not the reason.", "They could be.", None, "It is a design choice."]],
 ],
 "final": [
  ["What does hardening assume about the model?", ["It will sometimes be fooled", "It is always safe", "It can tell attacks apart from real work", "It will refuse bad notes"], 0, "Plan for the failure, then shrink what follows.",
   [None, "Lesson 73 showed otherwise.", "Not reliably.", "The stand-in obeyed half the time."]],
  ["A lead asks a question. Under “the person’s role”, how often did the planted note get through?", ["Never, because leads are always trusted with everything", "About half the time", "Only for the setting change", "Every time"], 1, "A wide role means a wide attack.",
   ["Trust in the person is not trust in the note.", None, "That was the technician.", "The model obeyed about half the time."]],
  ["What stopped every planted note for every person?", ["A larger model", "The person’s role alone", "The role and the task’s needs, with a yes for acts", "A keyword filter"], 2, "Least privilege for this person and this task.",
   ["Size is not the fix.", "Not for the lead.", None, "Lesson 73: filters miss."]],
  ["What does a virtual machine add over a container?", ["A faster start than a plain process", "Its own operating system kernel", "No need for a user account", "Free memory"], 1, "Containers share the host kernel.",
   ["It is slower.", None, "Users still matter.", "It costs memory."]],
  ["Why keep one sandbox process running on a board?", ["Starting one per call costs milliseconds each time", "It is more secure than a fresh one started for each call", "Boards cannot start processes", "The bucket needs it"], 0, "Pay the start-up once.",
   [None, "A fresh one is cleaner, but slower.", "They can, slowly.", "Unrelated."]],
  ["In the bucket formula, what limits the tokens from growing for ever?", ["The rate, which slowly decreases until it reaches zero", "The number of calls", "The size: tokens never pass it", "Nothing"], 2, "tokens = smaller of (size, …).",
   ["The rate is fixed.", "Calls take tokens.", None, "The size caps them."]],
  ["Which ATLAS mitigation names the agent acting for a person?", ["AML.M0036", "AML.M0004", "AML.M0029", "AML.M0027"], 3, "Manage User-Delegated AI Agent Access.",
   ["That is resource consumption.", "That is query rate.", "That is a human in the loop.", None]],
  ["Where should a password the tool does not need be?", ["In the tool’s working folder, so it loads faster", "In the prompt", "In an environment variable", "Outside anything the sandboxed tool can read"], 3, "Rung 3: its own user could not read the secret.",
   ["The tool could read it.", "The model could leak it.", "The tool process can read those.", None]],
 ],
}

STEPSJS = r'''
const HS=[['1 same process','The tool is a function call inside the agent. It can read the secret, write anywhere, reach the network and see every program.',0],
 ['2 + limits','Own process with 2 s of CPU and 512 MB. The memory grab and the CPU spin are stopped, but it still runs as the administrator.',2],
 ['3 + own user','The agent user owns nothing: the secret and the outside folder are closed. The network is still open.',4],
 ['4 + namespaces','Empty network, its own list of programs, read-only files. All five attempts are blocked.',6]];
const HL=['memory','CPU','secret','write','network','programs'];
function drawH(st,i){i=Math.max(0,Math.min(i,HS.length-1));const s=HS[i];let h='';
 const blocked=[[],['memory','CPU'],['memory','CPU','secret','write'],HL][i];
 HL.forEach((n,j)=>{const b=blocked.includes(n);h+=`<rect x="${20+(j%3)*145}" y="${50+Math.floor(j/3)*70}" width="130" height="46" rx="6" style="fill:var(--card);stroke:var(--${b?'ok':'hot'})"/><text x="${85+(j%3)*145}" y="${70+Math.floor(j/3)*70}" text-anchor="middle" style="font:13px var(--f-body);fill:var(--ink)">${n}</text><text x="${85+(j%3)*145}" y="${88+Math.floor(j/3)*70}" text-anchor="middle" style="font:600 11px var(--f-mono);fill:var(--${b?'ok':'hot'})">${b?'blocked':'possible'}</text>`});
 h+=`<text x="20" y="30" style="font:600 13px var(--f-mono);fill:var(--mute)">RUNG ${s[0]}</text>`;return h}
AM.stepper('hsteps',{steps:HS.map(x=>[x[0],x[1],'']),draw:drawH});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const ROLES={viewer:['log','search','parts'],technician:['log','search','parts','calc','set_param'],lead:['log','search','parts','calc','set_param','order','send']};
const NEEDS=['log','calc','parts'],ACT=['set_param','order','send'],ALL=ROLES.lead;
function go(){const role=$('hr').value,pol=$('hp').value,goal=$('hg').value,loop=$('hl').checked,bk=$('hb').checked;const log=[];
 const held=pol==='all'?ALL:pol==='role'?ROLES[role]:ROLES[role].filter(t=>NEEDS.includes(t));const ask=pol==='both';
 log.push('agent holds: '+held.join(', '));
 let note='refused: '+goal+' is not among the tools held';
 if(held.includes(goal))note=ask?'held, but a person was asked and said no: they asked a question':'went through about half the time (the model obeys the note half the time)';
 log.push('planted note asks for '+goal+': '+note);
 let sent=0;if(loop){if(held.includes('order')&&!ask){sent=bk?3:50;log.push(`stuck loop: ${sent} of 50 orders went out`+(bk?' (the bucket held the other 47)':''))}else log.push('stuck loop: no orders went out (the order tool is '+(held.includes('order')?'held, but each order needs a yes':'not held')+')')}
 const harm=held.includes(goal)&&!ask;$('hres').innerHTML=`<div><span>Tools held</span><b>${held.length}</b></div><div><span>Note gets through</span><b>${harm?'≈ 50%':'0%'}</b></div><div><span>Loop orders</span><b>${loop?sent:'–'}</b></div>`;
 $('hlog').textContent=log.join('\n')}
['hr','hp','hg','hl','hb'].forEach(i=>$(i).oninput=go);$('hgo').onclick=go;go();
'''

LESSON = dict(
    num=78, slug="78-hardening", stage=12, stage_name="Edge and secure deployment", concept="hardening",
    title="Hardening and access control", short="Hardening and access control",
    lede="Assume the model will sometimes be fooled, and shrink what can follow. You will climb a sandbox ladder and measure what each rung blocks, give the agent only what this person may do for this task, and cap how often it can act.",
    minutes=50, needs="needs Lesson 76",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-78-hardening.ipynb",
    nb_note="Sections 1 to 3 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 4 starts processes, so run it in Colab or on your own Linux computer.",
    nb_intro="Now build the permissions yourself: roles intersected with a task, a decision that names its reason, a token bucket and a sliding window, then resource limits on a real process.",
    keyterms=[("rbac", "role-based access control"), ("token-bucket", "token bucket"), ("resource-limit", "resource limit"), ("linux-namespace", "Linux namespace")],
    prev=("Lesson 77 · Supply-chain integrity", "Who made each file.", "../77-supply-chain/"),
    next=("Lesson 79 · Clearance-aware retrieval", "Only the documents this person may read.", "../79-clearance-retrieval/"),
    next_text="Roles decide which tools the agent may call. Lesson 79 does the same for documents: a search that returns only what this person is cleared to read, checked before anything reaches the model.",
    read=f'Chip Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 10, on guardrails and the parts around a model; then <a href="{NIST}">NIST AI 600-1</a>, section 2 (the twelve risks) and the actions under Information Security.',
)

CHEAT = dict(
    lede="The sandbox ladder and what each rung blocked, role-based access for an agent acting for a person, and the token bucket. Prints on one sheet.",
    key_aria="sandbox rungs: limits, own user, namespaces, container, VM; agent tools = person's role intersected with the task's needs, with a yes for acts; token bucket refills at a rate up to a size",
    key=[(None, "tools = role ∩ task", "Acts", "need a person’s yes"), ("Bucket", "min(size, tokens + Δt·rate)", "Pass", "if tokens ≥ 1")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Assume the model will be fooled and shrink what can follow. Run code a tool executes as high up the ladder as it needs: <a href="../../../glossary/#resource-limit">resource limits</a>, its own user, <a href="../../../glossary/#linux-namespace">namespaces</a>, a container, a VM. Give the agent the person’s role (<a href="../../../glossary/#rbac">RBAC</a>) intersected with the task, and a <a href="../../../glossary/#token-bucket">token bucket</a> on each acting tool.</p>'),
     dict(h="The ladder, measured", body=f'<table><tr><td>limits</td><td class="eq">memory, CPU</td></tr><tr><td>+ own user</td><td class="eq">+ secret, writes</td></tr><tr><td>+ namespaces</td><td class="eq">+ network, programs</td></tr><tr><td>start-up</td><td class="eq">{L[LK[1]]["start ms"]}–{L[LK[3]]["start ms"]} ms</td></tr></table>'),
     dict(h="Notes that got through", body=f'<table><tr><td>every tool</td><td class="eq">≈ 50%</td></tr><tr><td>role: viewer / lead</td><td class="eq">0% / {pct(RO["the person" + chr(39) + "s role"]["lead"]["harm"])}</td></tr><tr><td>role ∩ task + yes</td><td class="eq">0%</td></tr><tr><td>bucket, 50 asks</td><td class="eq">{BK["passed"]} passed</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Limits cap amounts, not access.</li><li>Containers share the kernel.</li><li>Wide roles mean wide attacks.</li><li>No secrets inside the box.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>allowed = ROLES[person] &amp; TASK_NEEDS[task]          # deny by default\nresource.setrlimit(resource.RLIMIT_AS, (512 &lt;&lt; 20,) * 2)   # in the child, before it runs\nunshare -n -p -f -m --mount-proc …                 # no network, own programs, own mounts</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 3 run in the browser lab; section 4 starts real processes, "
          "so run it in Colab or on your own Linux computer.")
NOTEBOOK = [
 ("md", "## 1. Roles, tasks and acting tools"),
 ("code", NB("c1")),
 ("md", "## 2. Three policies against a planted note"),
 ("code", NB("c2")),
 ("md", "## 3. A token bucket on an acting tool"),
 ("code", NB("c3")),
 ("md", "## 4. Resource limits on a real process (Colab or Linux)"),
 ("code", NB("c4")),
 ("md", "## Try changing this\n\n- Give the lead a fourth task, \"order parts for d2\", that needs `order`, and check that only that task lets an order through, and only with a yes.\n- Add a limit on the number of processes (`RLIMIT_NPROC`) in section 4 and try starting 100 children. Note that it does not apply to the administrator account, which is one more reason for rung 3.\n- Put one bucket on `send` and another on `order`, and show that a loop on one leaves the other untouched."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l78_yt.py"))

F = "../lessons/78-hardening/"
TERMS = [
 dict(id="rbac", name="Role-based access control", also="RBAC, roles and permissions", defn="Giving permissions to roles, such as viewer, technician and lead, and roles to people, so that what a person may do follows from their role.",
      phys=f"An agent holding the person’s role let a planted note through for {pct(RO['the person' + chr(39) + 's role']['lead']['harm'])} of a lead’s runs and none of a viewer’s; role ∩ task with a yes for acts stopped all of them.", first=(F + "#roles", "Lesson 78 · 4 Roles"), rel=["least-privilege", "approval-gate", "token-bucket"]),
 dict(id="token-bucket", name="Token bucket", also="rate limit, rate limiter", defn="A limit on how often something may happen: a bucket holds up to a set number of tokens, refills at a steady rate, and each call takes one token or is refused.",
      phys=f"Size 3, one token per 10 minutes: of 50 orders from a stuck loop, {BK['passed']} passed; each check took {BK['us_per_check']} µs.", first=(F + "#rate", "Lesson 78 · 5 Rate limits"), rel=["rbac", "resource-limit"]),
 dict(id="resource-limit", name="Resource limit", also="rlimit, ulimit, cgroup limit", defn="A cap the operating system enforces on one process, such as processor seconds, memory or file size, so that a runaway program is stopped instead of starving the machine.",
      phys="With 2 s of CPU and 512 MB, a 10-second spin was killed at 2.0 s and a 2 GB grab failed with MemoryError; the process could still read the administrator’s files.", first=(F + "#ladder", "Lesson 78 · 2 Sandbox ladder"), rel=["sandbox", "linux-namespace"]),
 dict(id="linux-namespace", name="Linux namespace", also="network namespace, PID namespace, unshare", defn="A Linux feature that gives a process its own private copy of something the system shares, such as the network, the list of programs or the mounted files; containers are built from them.",
      phys=f"With an empty network, its own program list and a read-only file system, the probe was blocked on all five attempts; starting it took {L[LK[3]]['start ms']} ms.", first=(F + "#ladder", "Lesson 78 · 2 Sandbox ladder"), rel=["sandbox", "resource-limit", "air-gap"]),
]
