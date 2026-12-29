"""Lesson 67 · State graphs, checkpoints and human approval.
Experiment (Intel Xeon 2.10 GHz, plain Python, l67_ref.py with the kit s11_kit_ref.py; results l67_results.json). The nightly check of the six
drones as a state graph: pick a drone, read its log, decide, order a part if one is needed (after a person's approval), report. A clean run
executes 27 nodes and makes 8 outside actions (2 part orders, 6 messages). Crashes at random (probability p a node, half before the node's work
and half after the work but before it is saved), restarting until done, 2,000 runs each: p 0.05 without checkpoints 8.51 duplicate actions a run,
70.0% of runs with one, 58.3 node runs; without checkpoints but with idempotency keys 0 duplicates, 58.3 node runs; checkpoints after each node
0.181 duplicates, 16.3% of runs, 27.7 node runs; checkpoints and keys 0, 27.7. p 0.01: 1.088 / 20.0%, 0.036 / 3.6%; p 0.10: 31.0 / 91.0%,
0.425 / 33.3% (149.2 against 28.4 node runs). A restart while d2's order waits for approval: checkpoint on disk, 2 questions, 0 duplicates;
checkpoint in memory, 3 questions (d2 asked twice) and 1 duplicate message; in memory with keys, 3 questions and 0 duplicates. One checkpoint is
189 bytes; saving it took 6.4 microseconds in memory, 132 to a file, 305 to a file with fsync, 485 to SQLite with a commit; a decide node 0.42.
Sources: LangGraph documentation, persistence (checkpointers save graph state per thread; a thread_id in the config; in-memory savers are lost on
restart). Reading: Infante, AI Agents and Applications (Manning, 2026), chapter 5, Agentic workflows with LangGraph (title checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s11common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l67_results.json")))
def pc(v): return f"{v * 100:.1f}%"
CR = R["crash"]; AP = R["approval"]; CO = R["cost"]; CL = R["clean"]
P5 = CR["0.05"]

S = []
S.append(dict(id="why", toc="Loop to graph", h2="From a loop to a graph", body=f'''
  <p>Lesson 60’s agent was one loop: the model chose every step. Many jobs are better known than that. The nightly check of the workshop’s six drones always goes the same way. Pick a drone, read its log, decide whether it flies tomorrow, order a part if it needs one, and report. Only some of the steps need a model, and the order of the steps never changes.</p>
  <p>Write such a job as a <a href="{G}state-graph">state graph</a>. Each step is a <b>node</b>, a small function. The <b>edges</b> say which node runs next, and an edge can choose, like “order a part only if the decision named one”. One shared record, the <b>state</b>, carries what is known so far from node to node.</p>
  <p>It is the job card that travels with a drone through a workshop. Each bench does its part, writes the result on the card and passes it on. Anyone who picks up the card knows exactly where the job stands. That last property is what this lesson is about: if the card is saved after every bench, the job survives a power cut.</p>
'''))

STEPS = stepper_html("gsteps", "Worked example: one drone, an approval and a crash",
    "Drone d2 goes through the nightly check. Press Play, or use Back and Next. Watch the saved checkpoint under the graph, and the outside world on the right.",
    "Step-through of the nightly-check graph for drone d2, with an approval and a crash", viewbox="0 0 440 300")
S.append(dict(id="graph", toc="Nodes and edges", h2="Nodes, edges and the state", body=f'''
  <p>The whole nightly check is five nodes and five edges:</p>
  <div class="eq">pick → read → decide → (order, if a part is needed) → report → pick … → END when no drone is left</div>
  <p>The state starts as <code>{{"done": [], "drone": null}}</code>. <b>pick</b> writes the next drone. <b>read</b> adds its cycles, motor temperature and fault. <b>decide</b> adds two things: whether to ground the drone (a fault, 270 or more battery cycles, or a motor at 75 °C or more) and which part to order. <b>report</b> sends the day’s message and adds the drone to <code>done</code>. A clean run executes {CL["nodes"]} nodes and does {CL["actions"]} things in the outside world: {CL["orders"]} part orders and 6 messages.</p>
  <p>A runtime that runs such a graph is about twenty lines (the notebook has it). After each node it merges the node’s answer into the state, follows the edge, and can save a <a href="{G}workflow-checkpoint">checkpoint</a>: the state and the name of the node to run next.</p>
  {STEPS}
  {quizbox("q1")}
'''))

def crow(name, label):
    v = P5[name]; return f'<tr><td>{label}</td><td class="num">{v["dup"]:.2f}</td><td class="num">{pc(v["any_dup"])}</td><td class="num">{v["nodes"]:.1f}</td><td class="num">{v["max_nodes"]}</td></tr>'
S.append(dict(id="crash", toc="Crashes", h2="When the power goes", body=f'''
  <p>A small board in a hangar loses power, a process is killed, a model server times out. We made every node crash with probability 0.05: half the time before its work, half the time after the work is done but before it is saved. After a crash the run starts again, from the beginning or from its checkpoint. The outside world remembers everything, so a part ordered twice stays ordered twice. 2,000 nightly checks for each way of running:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>how it runs</th><th>actions done twice, a run</th><th>runs with one or more</th><th>nodes run, average</th><th>worst run</th></tr></thead><tbody>
   {crow("no checkpoints", "start again from the beginning")}{crow("checkpoints", "checkpoint after every node")}{crow("no checkpoints, keys", "from the beginning, with keys")}{crow("checkpoints and keys", "checkpoints and keys")}
  </tbody></table></div>
  <ul>
   <li><b>Without checkpoints</b> every crash throws the work away and does the outside actions again: {P5["no checkpoints"]["dup"]:.1f} duplicates a run, and one run needed {P5["no checkpoints"]["max_nodes"]} node runs for a job of {CL["nodes"]}.</li>
   <li><b>A checkpoint after every node</b> means at most one node is done again after a crash: {P5["checkpoints"]["nodes"]:.1f} node runs on average. Duplicates fall to {P5["checkpoints"]["dup"]:.2f} a run but not to zero. They come from one gap: the order was placed, then the power went before the checkpoint said so. On restart the checkpoint still says “next: order”.</li>
   <li><b>An <a href="{G}idempotency-key">idempotency key</a></b> closes the gap. Each outside action carries a name made from the run and the step, such as <code>night:order:d2</code>. The supplier keeps the names it has seen and does nothing for a repeat. With keys there were no duplicates at all: 4,000 keyed runs at this crash chance (2,000 with checkpoints, 2,000 without), and 8,000 more at the crash chances of 0.01 and 0.10 below, 12,000 in all. Keys alone do not save the work, though: without checkpoints every crash still starts from the beginning.</li>
  </ul>
  <p>So you need both: checkpoints so you do not redo work, keys so that the one step you do redo cannot act twice. At crash rates of 0.01 and 0.10 a node the pattern is the same: checkpoints without keys left duplicates in {pc(CR["0.01"]["checkpoints"]["any_dup"])} and {pc(CR["0.1"]["checkpoints"]["any_dup"])} of runs, and with keys in none.</p>
  <p>It is a registered letter with a reference number. If you are not sure the letter went, you send it again with the same number, and the post office, seeing the number, delivers it once.</p>
'''))

def arow(k, label):
    v = AP[k]; return f'<tr><td>{label}</td><td class="num">{v["asks"]}</td><td>{", ".join(v["asked_about"])}</td><td class="num">{v["dup"]}</td></tr>'
S.append(dict(id="approval", toc="Approval", h2="A person approves, and the run waits", body=f'''
  <p>Ordering a part spends money, so the order node needs a person (Lesson 61’s approval gate). In a graph this is an <a href="{G}interrupt">interrupt</a>: before the order node the runtime saves a checkpoint and stops, returning “waiting”. Nothing runs while the person thinks. Their answer, perhaps the next morning, is passed in with the thread’s name, and the run continues from the checkpoint as if it had never stopped.</p>
  <p>The waiting is where most restarts happen, because waiting is long. We stopped the process while d2’s order was waiting, started a new one, and gave the answer to the new process:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>where the checkpoint is kept</th><th>questions asked</th><th>asked about</th><th>actions done twice</th></tr></thead><tbody>
   {arow("checkpoint on disk", "on disk")}{arow("checkpoint in memory", "in the process’s memory")}{arow("in memory, with keys", "in memory, with keys")}
  </tbody></table></div>
  <p>On disk, the answer found its run: two questions, one for each part. In memory, the checkpoint died with the process. The new process started from the beginning, sent d1’s report again and asked about d2 a second time. Keys stopped the duplicate message but not the repeated question. A person asked the same thing twice soon stops reading the questions, so a lost approval costs more than time. LangGraph, a common open-source graph library, says the same about its own savers: the in-memory ones are lost on restart, and a persistent one is needed in production.</p>
  <p>Two habits make approvals safe. Ask before the side effect, never after it. Store the answer in the state with who gave it and when, so the trace (Lesson 66) shows it.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Crash lab", h2="Try it: crash the nightly check", body='''
  <p>The same nightly check in your browser: 27 node runs and 8 outside actions when nothing goes wrong. Choose how often a node crashes and how the runtime protects itself, then run 1,000 nights.</p>
  <div class="ctl"><label for="gp">Crash chance a node</label><input type="range" id="gp" min="0" max="0.2" step="0.01" value="0.05"><b id="gpv" class="num">0.05</b>
   <label><input type="checkbox" id="gcp" checked> checkpoint after each node</label>
   <label><input type="checkbox" id="gkey"> idempotency keys</label>
   <button id="ggo" class="pri">Run 1,000 nights</button></div>
  <div class="res" id="gres" aria-live="polite"></div>
  <ol class="try">
   <li>With checkpoints and no keys, raise the crash chance from 0.01 to 0.20. Do duplicates grow faster or slower than the crash chance?</li>
   <li>Turn checkpoints off and keys on. Why are there no duplicates, and what did it cost?</li>
   <li>At 0.20 without checkpoints, how many node runs does an average night take?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: what a checkpoint costs", body=f'''
  <ul>
   <li><b>Small and quick.</b> One checkpoint of the nightly check is {CO["bytes"]} bytes. On this machine (Intel Xeon 2.10 GHz) saving it took {CO["memory_us"]} µs in memory, {CO["file_us"]:.0f} µs to a file, {CO["file_fsync_us"]:.0f} µs to a file with <code>fsync</code> (which waits until the disk has it) and {CO["sqlite_us"]:.0f} µs to SQLite with a commit. A model call on a small board takes seconds, so a checkpoint after every node costs well under a thousandth of the run.</li>
   <li><b>Write, then rename.</b> Write the checkpoint to a temporary file and rename it over the old one. A rename is all or nothing, so a crash leaves the old checkpoint or the new one, never half a file that cannot be read.</li>
   <li><b>Of the ways tested, only <code>fsync</code> asks the disk to keep the write.</b> Without it the operating system may still hold the write in memory when the power goes. Our saver syncs the temporary file before the rename; to be sure the rename itself is kept, a careful runtime also syncs the folder. Even then it depends on the drive and the file system keeping their promise, so test on the board you will use. Mind the SD card too: 27 small writes a night is nothing, but thousands a second wear a cheap card out.</li>
   <li><b>Keep state as plain data.</b> Numbers, text and lists save as JSON in microseconds. A large object, such as a model or an open file, does not belong in the state. Store a name or a path to it instead.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: a checkpoint is a key to the run", body='''
  <ul>
   <li><b>Whoever edits the checkpoint edits the run.</b> Change <code>"answer": null</code> to <code>"answer": "yes"</code> in the saved file and the next resume places the order without a person. Keep checkpoints where only the runtime can write, and sign each one with a secret key (an HMAC, the third “Your turn” in the notebook) so a changed file is refused.</li>
   <li><b>The model never writes the approval.</b> The answer field is set only by the code that took the person’s answer, never from model output or a tool result. Otherwise a planted sentence can approve its own request.</li>
   <li><b>The runtime makes the keys.</b> Build each idempotency key from the run’s name and the step. A key chosen by the model can be chosen to match an old one, which silently skips a real order, or to differ every time, which defeats the key.</li>
   <li><b>Checkpoints hold secrets.</b> The state may contain readings, names and tokens. In an air-gapped system it is as sensitive as the logs: encrypt it at rest, keep it on the same side of the air gap, and delete checkpoints of finished runs on a schedule.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where state graphs are used", body='''
  <ul>
   <li><b>Agent frameworks.</b> LangGraph builds agents as graphs of nodes over a shared state, with checkpoints kept per thread and interrupts for a person’s approval. Lesson 72 builds the same ideas into a small runtime of your own and compares them.</li>
   <li><b>Payments.</b> Payment services take an idempotency key with each request, so a payment retried after a timeout is charged once.</li>
   <li><b>Long jobs on small machines.</b> A survey drone that maps a field in many flights saves where it got to after each flight, and a new battery carries on from there.</li>
  </ul>
  <p>Use a graph when you know the steps, and let the model fill in the steps that need judgement. Keep the free loop of Lesson 60 for the jobs whose steps you do not know.</p>
'''))

ROUTE = [("Build", "Sections 1–2 · from a loop to a graph", ["why", "graph"]),
         ("Survive", "Sections 3–4 · crashes, approvals", ["crash", "approval"]),
         ("Try and secure it", "Sections 5–8, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What is saved in a checkpoint of a state graph?", ["The model’s weights from its last training run", "The state and the node to run next", "Only the output of the last node that ran", "A copy of the graph’s Python code"], 1, "That is all a restart needs to carry on.",
   ["That is Lesson 22’s kind of checkpoint.", None, "Earlier nodes’ results are in the state.", "The code is the same on restart."]],
  ["In the nightly check, when does the order node run?", ["After every report, once for each drone", "Only when decide named a part to order", "Before read, so the part is ready in time", "For every drone, whether or not it has a fault"], 1, "The edge after decide chooses: order, or straight to report.",
   ["Report leads back to pick.", None, "It needs the reading first.", "Only d2 and d4 needed parts."]],
 ],
 "q2": [
  ["Checkpoints after every node left duplicates. Where did they come from?", ["The checkpoint file was corrupted", "A crash after an order but before the checkpoint said so", "The person answered twice, so two orders went", "Keys were reused across the different drones that same night"], 1, "On restart the checkpoint still said “next: order”.",
   ["The write is all or nothing.", None, "One answer each time.", "There were no keys in that row."]],
  ["The process restarted while d2’s order waited. What happened with the checkpoint in memory?", ["Nothing: the run carried on from where it had stopped", "The run started again and asked about d2 twice", "The order was placed without asking", "The run stopped for good"], 1, "Memory dies with the process; a file does not.",
   ["That was the file.", None, "It asked first.", "It started over."]],
 ],
 "final": [
  ["Why write the nightly check as a graph rather than a free agent loop?", ["Because a graph lets the model choose every step for itself, which is always more accurate", "The steps are known, so code can fix their order", "Graphs need no state", "Loops cannot call tools"], 1, "Let the model fill in only the steps that need judgement.",
   ["In a graph the code fixes the order.", None, "The state is the centre of it.", "Lesson 60’s loop calls tools."]],
  ["At a crash chance of 0.05 a node, how many actions did a run without checkpoints do twice?", ["None, because the outside world forgets what happened before a crash", "About 8.5 a run", "Exactly one", "About 0.2"], 1, "Every crash redid the outside actions done so far.",
   ["The world remembers.", None, "Often many.", "That is with checkpoints."]],
  ["What does an idempotency key do?", ["It encrypts the order so that nobody on the way can read or change it", "It names an action, so a repeat with the same name is ignored", "It makes the checkpoint smaller", "It approves the order"], 1, "A registered letter with its reference number.",
   ["It is a name, not a cipher.", None, "It is unrelated to size.", "A person approves."]],
  ["With keys but no checkpoints, what was the cost?", ["More duplicate actions than with no keys at all, because keys are reused", "No duplicates, but every crash started from the beginning", "The run never finished", "Nothing at all"], 1, "58.3 node runs a night against 27.7 with checkpoints.",
   ["There were none.", None, "Every run finished.", "Work was redone."]],
  ["Before which node does the interrupt stop the nightly check?", ["Before order, the node that spends", "Before read", "After report", "Before pick"], 0, "Ask before the side effect, never after it.",
   [None, "Reading changes nothing outside.", "Too late: the order would be placed.", "Nothing to approve there."]],
  ["Why is waiting for a person where restarts matter most?", ["People answer instantly", "Waiting is long, so a restart is likely to fall inside it", "The checkpoint is skipped while the run is waiting for a person", "The model keeps running while it waits"], 1, "Hours of waiting against microseconds of work.",
   ["Often the next morning.", None, "It is saved before stopping.", "Nothing runs."]],
  ["What does writing to a temporary file and renaming it give you?", ["Faster writes, because renaming a file is quicker than writing one", "Old or new checkpoint after a crash, never half of one", "Encryption", "A smaller file"], 1, "A rename is all or nothing.",
   ["It is slower if anything.", None, "No.", "Same size."]],
  ["Which field must the model never be able to write?", ["The name of the drone being checked", "The answer to the approval", "The part to order", "The list of drones done"], 1, "Otherwise a planted sentence approves itself.",
   ["Code checks that against the fleet.", None, "decide works it out; a person still approves.", "The report node writes it."]],
 ],
}

STEPSJS = r'''
const GN=[['pick',40,60],['read',130,60],['decide',220,60],['order',310,60],['report',220,150]];
const GS=[['pick','pick writes the next drone into the state.',{drone:'d2'},'pick',[]],
 ['read','read adds the log: 271 cycles, motor 74 °C, bearing wear.',{drone:'d2',cycles:271,fault:'bearing'},'read',[]],
 ['decide','decide: ground it, and order a motor.',{drone:'d2',ground:'yes',part:'motor'},'decide',[]],
 ['wait','Before order: an interrupt. The checkpoint says “next: order”, and the run stops.',{drone:'d2',part:'motor',answer:'waiting'},'order',[]],
 ['yes','Next morning a person says yes. order places the order with key night:order:d2.',{drone:'d2',part:'motor',answer:'yes'},'order',['order d2 motor']],
 ['crash','The power goes before the checkpoint is saved. It still says “next: order”.',{drone:'d2',part:'motor',answer:'yes'},'order',['order d2 motor']],
 ['resume','Restart: load the checkpoint and run order again. The supplier has seen night:order:d2 and does nothing.',{drone:'d2',part:'motor',answer:'yes'},'order',['order d2 motor','(repeat ignored)']],
 ['report','report sends “d2 grounded”, the checkpoint moves on, and pick takes d3.',{done:'d1, d2'},'pick',['order d2 motor','message d2 ground']]];
function drawG(st,i){i=Math.max(0,Math.min(i,GS.length-1));const s=GS[i];let h='';
 const arr=(x1,y1,x2,y2)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" style="stroke:var(--mute);stroke-width:1.5" marker-end="url(#ga)"/>`;
 h+='<defs><marker id="ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" style="fill:var(--mute)"/></marker></defs>';
 h+=arr(72,60,98,60)+arr(162,60,188,60)+arr(252,60,278,60)+arr(310,78,250,138)+arr(220,78,220,132)+arr(188,150,55,78);
 for(const[n,x,y]of GN){const on=(s[0]==='crash'&&n==='order')?'hot':(n===s[3]?'acc':'line');
  h+=`<rect x="${x-32}" y="${y-16}" width="64" height="32" rx="8" style="fill:color-mix(in srgb,var(--${on==='line'?'bg2':on}) ${on==='line'?100:22}%,transparent);stroke:var(--${on==='line'?'line2':on})"/><text x="${x}" y="${y+5}" text-anchor="middle" style="font:13px var(--f-body);fill:var(--ink)">${n}</text>`}
 h+=`<text x="20" y="200" style="font:600 12px var(--f-mono);fill:var(--mute)">CHECKPOINT ${s[0]==='crash'?'(not yet updated)':''}</text>`;
 h+=`<text x="20" y="220" style="font:12px var(--f-mono);fill:var(--ink)">next: ${s[3]}</text>`;
 h+=`<text x="20" y="238" style="font:12px var(--f-mono);fill:var(--ink)">${Object.entries(s[2]).map(([k,v])=>k+': '+v).join(', ').slice(0,52)}</text>`;
 h+=`<text x="300" y="200" style="font:600 12px var(--f-mono);fill:var(--mute)">OUTSIDE WORLD</text>`;
 s[4].forEach((t,j)=>{h+=`<text x="300" y="${220+18*j}" style="font:12px var(--f-mono);fill:var(--${t.startsWith('(')?'ok':'ink'})">${t}</text>`});
 if(s[0]==='crash')h+=`<text x="220" y="115" text-anchor="middle" style="font:700 15px var(--f-body);fill:var(--hot)">CRASH</text>`;
 return h}
AM.stepper('gsteps',{steps:GS.map(x=>[x[0],x[1],'']),draw:drawG});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const PART={d2:1,d4:1};const DR=['d1','d2','d3','d4','d5','d6'];
const SEQ=[];DR.forEach(d=>{SEQ.push(['pick',null],['read',null],['decide',null]);if(PART[d])SEQ.push(['order','order '+d]);SEQ.push(['report','msg '+d])});SEQ.push(['pick',null]);
function night(p,cp,keys){const done={};let dup=0,nodes=0,crashes=0,pos=0;const R=Math.random;
 for(;;){let crashed=false;
  for(let i=pos;i<SEQ.length;i++){
   if(R()<p/2){crashes++;crashed=true;break}
   nodes++;const eff=SEQ[i][1];
   if(eff){if(done[eff]){if(!keys)dup++}else done[eff]=1}
   if(R()<p/2){crashes++;crashed=true;break}
   if(cp)pos=i+1}
  if(!crashed)return{dup,nodes,crashes};if(!cp)pos=0}}
function go(){const p=+$('gp').value,cp=$('gcp').checked,k=$('gkey').checked;$('gpv').textContent=p.toFixed(2);
 let d=0,a=0,n=0,c=0,mx=0;const N=1000;for(let i=0;i<N;i++){const r=night(p,cp,k);d+=r.dup;a+=r.dup>0;n+=r.nodes;c+=r.crashes;mx=Math.max(mx,r.nodes)}
 $('gres').innerHTML=`<div><span>Actions done twice, a night</span><b class="num">${(d/N).toFixed(2)}</b></div><div><span>Nights with one or more</span><b class="num">${(100*a/N).toFixed(1)}%</b></div><div><span>Node runs, average</span><b class="num">${(n/N).toFixed(1)}</b></div><div><span>Worst night</span><b class="num">${mx}</b></div><div><span>Crashes, a night</span><b class="num">${(c/N).toFixed(2)}</b></div>`}
['gp','gcp','gkey'].forEach(i=>$(i).oninput=go);$('ggo').onclick=go;go();
'''

LESSON = dict(
    num=67, slug="67-state-graphs", stage=11, stage_name="Multi-agent systems and framework design", concept="state",
    title="State graphs, checkpoints and human approval", short="State graphs",
    lede="When you know the steps of a job, write them as a graph and let the model fill in only the steps that need judgement. You will build a small graph runtime, crash it thousands of times, and find the two things that let a job survive: a checkpoint after every step, and a name on every action so a repeat does nothing.",
    minutes=50, needs="needs Lesson 60",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-67-state-graphs.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build the runtime: a graph of five nodes, checkpoints after each one, crashes at random, idempotency keys, and an approval that waits across a restart.",
    keyterms=[("state-graph", "state graph"), ("workflow-checkpoint", "checkpoint"), ("idempotency-key", "idempotency key"), ("interrupt", "interrupt")],
    prev=("Lesson 66 · Agent evaluation and traces", "Measured over many runs.", "../66-agent-evaluation/"),
    next=("Lesson 68 · Multi-agent patterns: supervisors and teams", "When one agent should become several.", "../68-multi-agent-patterns/"),
    next_text="One graph runs one job. Lesson 68 asks when a job should be split between several agents, a supervisor and its workers, and measures when that helps and when it only costs more.",
    read='Infante, <i>AI Agents and Applications</i> (Manning, 2026), chapter 5, Agentic workflows with LangGraph; then the LangGraph documentation on persistence, for how one library saves checkpoints per thread.',
)

CHEAT = dict(
    lede="Graphs, checkpoints, keys and approvals, with what each measured. Prints on one sheet.",
    key_aria="a state graph saves a checkpoint after every node, gives every outside action an idempotency key, and stops before an action that needs approval",
    key=[(None, "checkpoint + key", "Survive a crash", "both, always"), ("Approval", "interrupt before the action", "Rule", "ask before, never after")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#state-graph">state graph</a> runs known steps in a fixed order over one shared state. A <a href="../../../glossary/#workflow-checkpoint">checkpoint</a> after every node means a crash redoes at most one node, and an <a href="../../../glossary/#idempotency-key">idempotency key</a> means that node cannot act twice.</p>'),
     dict(h="Crash 0.05 a node, 2,000 runs", body='<table><tr><td>from the start</td><td class="eq">8.5 repeats, 58 nodes</td></tr><tr><td>checkpoints</td><td class="eq">0.18 repeats, 28 nodes</td></tr><tr><td>checkpoints + keys</td><td class="eq">0 repeats, 28 nodes</td></tr></table>'),
     dict(h="One checkpoint, 189 bytes", body='<table><tr><td>memory</td><td class="eq">6.4 µs</td></tr><tr><td>file</td><td class="eq">132 µs</td></tr><tr><td>file + fsync</td><td class="eq">305 µs</td></tr><tr><td>SQLite</td><td class="eq">485 µs</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>In-memory checkpoints die with the process.</li><li>Write a temp file, then rename.</li><li>The model never writes the approval.</li><li>The runtime makes the keys.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>upd = graph.nodes[nxt](state, thread); state = dict(state, **upd)\nnxt = graph.after(nxt, state); saver.put(thread, state, nxt, step)   # after every node\nledger.act("order", (drone, part), key=f"{thread}:order:{drone}")      # a repeat does nothing</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python, so all of it runs in the browser lab.")
REF = open(os.path.join(HERE, "l67_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C2 = '''L = Ledger(); g = nightly(L, approve="yes")
status, state = run_graph(g, dict(START_STATE))
print(status, "| drones done:", state["done"])
for kind, what in L.done: print(" ", kind, what)'''
CRASH = part("R = {}\n", "L0 = Ledger()")
C3 = CRASH + '''
POL = [("no checkpoints", False, False), ("no checkpoints, keys", False, True), ("checkpoints", True, False), ("checkpoints and keys", True, True)]
for name, cp, k in POL:
    rs = [until_done(0.05, cp, k, seed=i) for i in range(2000)]
    print(f"{name:<22} done twice {np.mean([r['dup'] for r in rs]):5.2f} a run, in {np.mean([r['dup'] > 0 for r in rs]):6.1%} of runs; "
          f"node runs {np.mean([r['nodes'] for r in rs]):5.1f} on average, {max(r['nodes'] for r in rs)} at worst")'''
C4 = "import tempfile\n" + part("# ---------- an approval that waits across a restart: the process stops while d2's order waits for a person\n", 'R["approval"] =') + '''
for kind, keys in (("file", False), ("mem", False), ("mem", True)):
    print(kind, "keys" if keys else "", approval(kind, keys))'''
C5 = '''import tempfile, sqlite3, time, os
def timeit(fn, n=2000):
    t = time.perf_counter()
    for i in range(n): fn(i)
    return (time.perf_counter() - t) / n * 1e6
st = dict(done=["d1", "d2", "d3"], drone="d3", answer=None, reading=dict(cycles=63, motor_temp=58, fault=None), ground=False, part=None)
print(len(json.dumps(dict(state=st, next="read", step=9)).encode()), "bytes a checkpoint")
d = tempfile.mkdtemp(); mem, fs, ff = Saver(), Saver(folder=d), Saver(folder=d, fsync=True)
print(f"memory {timeit(lambda i: mem.put('night', st, 'read', i)):.1f} us, file {timeit(lambda i: fs.put('night', st, 'read', i)):.1f} us, "
      f"file + fsync {timeit(lambda i: ff.put('night', st, 'read', i), 300):.1f} us")
db = sqlite3.connect(os.path.join(d, "cp.db")); db.execute("create table cp (thread text, step int, body text)")
def sq(i): db.execute("insert into cp values (?, ?, ?)", ("night", i, json.dumps(st))); db.commit()
print(f"SQLite with a commit {timeit(sq, 300):.1f} us")'''

NOTEBOOK = [
 ("md", "## 1. The workshop and the Stage 11 kit\n\nThe drone workshop from Stage 10, then the kit: the outside world (`Ledger`), the graph runtime (`Graph`, `Saver`, `run_graph`) and the nightly check (`nightly`)."),
 ("code", K.KIT),
 ("md", "## 2. The nightly check, once, with nothing going wrong"),
 ("code", C2),
 ("md", "## 3. Crashes: with and without checkpoints and keys"),
 ("code", C3),
 ("md", "## 4. An approval that waits across a restart"),
 ("code", C4),
 ("md", "## 5. What a checkpoint costs\n\nIn the browser lab the file system is in memory, so the numbers are not a disk's. Run this cell on your own computer or a small board to see real ones."),
 ("code", C5),
 ("md", "## Try changing this\n\n- Make only the order node crash, never the others. How do the four rows change?\n- Give report no key but keep the key on order. Which duplicates come back?\n- Add a node `notify` after order that sends the person a confirmation, with its own key."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l67_yt.py"))

F = "../lessons/67-state-graphs/"
TERMS = [
 dict(id="state-graph", name="State graph", also="workflow graph, graph of nodes", defn="A program written as nodes (small functions) joined by edges that say which node runs next, possibly by a choice, all reading and adding to one shared record called the state.",
      phys="The nightly check of six drones is five nodes; a clean run executes 27 of them and makes 8 outside actions.", first=(F + "#why", "Lesson 67 · 1 From a loop to a graph"), rel=["workflow-checkpoint", "agent-loop", "state"]),
 dict(id="workflow-checkpoint", name="Checkpoint (of a run)", also="durable state, saved progress", defn="A saved copy of a running job's state and the step to run next, written after every step, so that after a crash the job carries on from there instead of from the beginning.",
      phys="With a checkpoint after every node, crashes at 0.05 a node cost 27.7 node runs a night instead of 58.3; one checkpoint was 189 bytes and took 132 microseconds to write to a file.", first=(F + "#graph", "Lesson 67 · 2 Nodes, edges and the state"), rel=["state-graph", "idempotency-key", "checkpoint"]),
 dict(id="idempotency-key", name="Idempotency key", also="request ID, deduplication key", defn="A name attached to an action, made from the job and the step, so that a receiver which has seen the name before does nothing; a retried action then happens exactly once.",
      phys="Checkpoints alone left a duplicate order or message in 16.3% of nightly checks at a crash chance of 0.05; with keys there were none in 12,000 keyed runs at three crash chances.", first=(F + "#crash", "Lesson 67 · 3 When the power goes"), rel=["workflow-checkpoint"]),
 dict(id="interrupt", name="Interrupt", also="human in the loop, pause for approval", defn="A stop built into a workflow before a step that needs a person: the runtime saves a checkpoint and returns 'waiting', and the person's answer later resumes the run from that checkpoint.",
      phys="With the checkpoint on disk, an approval given after a restart found its run (2 questions); kept in memory, the run started over and asked about d2 twice.", first=(F + "#approval", "Lesson 67 · 4 A person approves, and the run waits"), rel=["approval-gate", "workflow-checkpoint"]),
]
