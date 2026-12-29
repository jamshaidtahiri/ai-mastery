"""Lesson 72 · Your own agent runtime.
Experiment (Intel Xeon 2.10 GHz, 4 cores, plain Python, l72_ref.py and l72_runner_ref.py with the kit s11_kit_ref.py; results l72_results.json).
The runtime keeps an append-only journal (one JSON event a line, fsync after each) and the outside world keeps its own file (the supplier,
which honours idempotency keys). The nightly check (27 node runs, 8 outside actions, 3 ms of work a node) runs in a child process that is killed
with SIGKILL at a random moment of its work and started again until it finishes. KILLNOTE Approval across processes: each process exits while it
waits; 3 processes, asked about d2 and d4 once each, both answers in the journal with who gave them, 8 actions, 0 duplicates. A journal cut off
in the middle of its last line still read back its whole events. One nightly check in one process: 8.7 ms with fsync, 0.60 ms without; starting
Python and the kit took about 0.2 s.
Sources: LangGraph documentation, Persistence (compile with a checkpointer; a thread_id in the config; MemorySaver and InMemorySaver lost on
restart; PostgresSaver for production, SqliteSaver for development); Pydantic AI documentation, Durable execution overview (a durable engine
journals model requests and tool calls; a restarted run replays completed ones and retries the one in flight; ten engines listed).
Reading: Infante, AI Agents and Applications (Manning, 2026), chapters 5 and 12, for how LangGraph does what you build here."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s11common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l72_results.json")))
def pc(v): return f"{v * 100:.1f}%"
KL = R["kill"]; AP = R["approval"]; CO = R["cost"]
LG = "https://docs.langchain.com/oss/python/langgraph/persistence"
PY = "https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/"
NAMES = {"journal-keys": "journal and keys", "journal-nokeys": "journal, no keys", "restart-keys": "start again, with keys", "restart-nokeys": "start again, no keys"}

S = []
S.append(dict(id="why", toc="Why your own", h2="Why build your own runtime?", body=f'''
  <p>Stage 11 has given you the parts: a graph of known steps (Lesson 67), teams that hand over work (68), rules for sharing it (69), messages that cannot be forged (70) and agents built from specs with only the tools they need (71). A <a href="{G}agent-runtime">runtime</a> is the program that runs them: it starts each step, records what happened, calls the tools, waits for people and carries on after a crash.</p>
  <p>Frameworks such as LangGraph and Pydantic AI give you one. Building a small one yourself, about a hundred lines, shows what they must get right and lets you run it where they cannot go, such as an air-gapped board with nothing installed but Python. The test of a runtime is simple and harsh: <b>kill it at any moment, start it again, and nothing may happen twice.</b></p>
'''))

STEPS = stepper_html("rsteps", "Worked example: killed halfway, started again",
    "The nightly check runs, is killed with kill -9 after d2’s order, and starts again. Press Play, or use Back and Next. Watch the journal on the left and the supplier’s file on the right.",
    "Step-through of a journaled run killed after an order and replayed from its journal", viewbox="0 0 440 300")
S.append(dict(id="journal", toc="The journal", h2="The journal: write down every step before the next", body=f'''
  <p>Lesson 67 saved one checkpoint, overwritten after each node. Our runtime keeps a <a href="{G}event-journal">journal</a> instead: it <b>appends</b> one line of JSON after each node, with the step number, the state and the node to run next, and never changes a line once written. On a restart it reads the journal from the top, takes the last complete line as where it stands, and carries on. Two more kinds of line record a pause and a person’s answer, with who gave it and when.</p>
  <ul>
   <li><b>Append, flush, fsync.</b> Each line is written, flushed out of Python and forced to the disk with <code>fsync</code> before the next step starts. A process killed with <code>kill -9</code> loses nothing it has written; <code>fsync</code> also asks the disk to keep it through a power cut, as far as the drive and the file system honour that.</li>
   <li><b>A torn last line is skipped.</b> A crash in the middle of a write can leave half a line. Reading stops at the first line that is not valid JSON, so the run goes back one step and does it again. We tested it: a journal with a cut-off last line read back its {R["torn_line"]["events_read"]} complete event.</li>
   <li><b>The journal is also the record.</b> Every step, pause and answer is there in order, which is Lesson 66’s trace for free. One nightly check wrote {KL["journal-keys"]["journal_lines"]:.0f} lines, {KL["journal-keys"]["journal_bytes"] / 1000:.1f} kB.</li>
  </ul>
  {STEPS}
  {quizbox("q1")}
'''))

def krow(k):
    v = KL[k]; return f'<tr><td>{NAMES[k]}</td><td class="num">{v["kills"]:.2f}</td><td class="num">{v["dup"]:.3f}</td><td class="num">{pc(v["runs_with_dup"])}</td><td class="num">{v["actions"]:.2f}</td></tr>'
S.append(dict(id="kill", toc="kill -9", h2="The test: kill -9 at random moments", body=f'''
  <p>We ran the nightly check in a separate process, waited until it had started, then killed it with <code>kill -9</code>, which gives a program no chance to tidy up, at a random moment of its work. Then we started a new process on the same folder, and again, until one finished. The supplier kept its own file, as a real supplier would. {KL["journal-keys"]["runs"]} nights for each way of running:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>how it runs</th><th>kills a night</th><th>actions done twice, a night</th><th>nights with one or more</th><th>actions in the supplier’s file (8 is right)</th></tr></thead><tbody>
   {krow("journal-keys")}{krow("journal-nokeys")}{krow("restart-keys")}{krow("restart-nokeys")}
  </tbody></table></div>
  <ul>
   <li><b>Journal and keys: nothing twice.</b> Every night ended with exactly the 8 actions, however many times it was killed.</li>
   <li><b>Journal without keys: rare repeats.</b> A kill after an order but before its journal line was written means the order runs again on restart. The gap is a few milliseconds, so it is rare, and rare is the worst kind of bug: it gets through testing.</li>
   <li><b>Starting again without keys: many repeats.</b> Every kill threw the work away and every restart sent the messages and orders again.</li>
   <li><b>Starting again with keys: also nothing twice, but more work.</b> Every restart redid the whole night, so a night took {KL["restart-keys"]["seconds"]:.2f} s against {KL["journal-keys"]["seconds"]:.2f} s, and the longer runs were killed more often: {KL["restart-keys"]["kills"]:.2f} kills a night against {KL["journal-keys"]["kills"]:.2f}.</li>
  </ul>
  <p>So the jobs are split. <b>The keys prevent the repeats</b>, as long as the supplier honours them. <b>The journal saves redoing work</b> and keeps the approvals and the record (next section). A runtime needs both.</p>
  <p>These are Lesson 67’s numbers again, now with real processes, real files and a real <code>kill -9</code> instead of a simulated crash.</p>
'''))

S.append(dict(id="approval", toc="Approvals", h2="Approvals that wait across processes", body=f'''
  <p>A process that waits for a person should not sit in memory all night. Ours writes a “waiting” line and <b>exits</b>. When the answer comes, a new process reads the journal, writes an “answer” line with the value and who gave it, and carries on from the node that was waiting.</p>
  <p>Run that way, the nightly check took {AP["processes"]} processes. It asked about {" and ".join(AP["asked_about"])}, once each; both answers are in the journal as “yes, by pcb”; the supplier’s file has {AP["actions"]} actions and {AP["dup"]} duplicates. Lesson 67’s in-memory checkpoint, in the same situation, asked about d2 twice.</p>
  <p>Two rules from Lesson 67 hold here too: the answer is written only by the code that received it from a person, never by a model, and the question is asked <b>before</b> the action, so a waiting run has done nothing that needs undoing.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="compare", toc="Frameworks", h2="What LangGraph and Pydantic AI do", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>our runtime</th><th>LangGraph</th><th>Pydantic AI</th></tr></thead><tbody>
   <tr><td>what is saved</td><td>an append-only journal, a line a step</td><td>checkpoints of the graph’s state, per thread</td><td>the durable engine’s journal of model requests and tool calls</td></tr>
   <tr><td>where</td><td>a local file, with fsync</td><td>a checkpointer you choose: in memory, SQLite (for development) or PostgreSQL (for production)</td><td>one of ten engines, among them Temporal, DBOS and Prefect, or your own</td></tr>
   <tr><td>after a crash</td><td>read the journal, redo at most the step in flight</td><td>call again with the same <code>thread_id</code></td><td>replay the completed steps, retry the one in flight</td></tr>
   <tr><td>approvals</td><td>a waiting line, then an answer line</td><td>interrupts</td><td>through the engine</td></tr>
   <tr><td>outside actions done twice</td><td>prevented by keys, if the supplier honours them</td><td>your tools must still be idempotent</td><td>your tools must still be idempotent</td></tr>
  </tbody></table></div>
  <p>Sources: LangGraph’s <a href="{LG}">persistence page</a>, which also warns that the in-memory savers lose every checkpoint when the process restarts, and Pydantic AI’s <a href="{PY}">durable execution page</a>. The last row is the lesson of this stage: no framework can know whether the supplier already received the order. Only an <a href="{G}idempotency-key">idempotency key</a> that the supplier honours makes a retried action safe.</p>
  <p>Choose a framework when you need its scale, its tools or its team. Keep your own when the system must run offline on a small board, must be read line by line by a reviewer, or must have nothing installed that you did not write.</p>
'''))

S.append(dict(id="lab", toc="Journal lab", h2="Try it: kill the runtime yourself", body='''
  <p>The nightly check as a list of events. Choose after which step the process is killed, whether it keeps a journal and whether its actions carry keys, then run, kill and restart, and read both files.</p>
  <div class="ctl"><label for="jk">Kill after step</label><input type="range" id="jk" min="1" max="26" step="1" value="10"><b id="jkv" class="num">10</b>
   <label><input type="checkbox" id="jj" checked> journal</label>
   <label><input type="checkbox" id="jy" checked> idempotency keys</label>
   <label><input type="checkbox" id="jgap"> kill lands after the action, before its line</label>
   <button id="jgo" class="pri">Run, kill, restart</button></div>
  <div class="res" id="jres" aria-live="polite"></div>
  <pre id="jlog" class="small" style="max-height:16rem;overflow:auto"></pre>
  <ol class="try">
   <li>Kill after step 10 with the journal on. Where does the restart begin?</li>
   <li>Tick “after the action, before its line” at a step that orders. What does the supplier do with and without keys?</li>
   <li>Turn the journal off. How many steps run in all?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: what durability costs on a small board", body=f'''
  <ul>
   <li><b>fsync is the cost.</b> One whole nightly check took {CO["fsync_ms"]} ms with fsync after every line and {CO["no_fsync_ms"]} ms without, on this Intel Xeon 2.10 GHz with its disk. That is {CO["fsync_ms"] / max(CO["no_fsync_ms"], 0.01):.0f} times slower, and still nothing next to one model step. Keep fsync on.</li>
   <li><b>Starting is the other cost.</b> Starting Python and loading the kit took about {CO["one_process_s"]:.1f} s here. A runtime that exits while it waits pays that once per answer, which is fine for approvals that come hours later.</li>
   <li><b>Mind the SD card.</b> {KL["journal-keys"]["journal_lines"]:.0f} small fsynced writes a night is nothing; thousands a second would wear a cheap card out. Write one line per step, not per token.</li>
   <li><b>Rotate the journal.</b> {KL["journal-keys"]["journal_bytes"] / 1000:.1f} kB a night is about 2 MB a year. Close a finished night’s journal, keep it with the run’s record, and start a new file.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the journal is the truth", body='''
  <ul>
   <li><b>Whoever edits the journal edits the past.</b> Add a line “answer: yes” and the next start places an order nobody approved. Keep the journal writable only by the runtime, and sign each line with an HMAC (Lesson 70) so a forged or changed line stops the restart.</li>
   <li><b>Nonces and keys live in files too.</b> The worker’s seen nonces and the supplier’s seen keys must survive a restart, or a replay gets in after it. Keep them beside the journal.</li>
   <li><b>Fail closed.</b> If the journal cannot be read, or a line’s signature is wrong, stop and ask a person. Never fall back to starting from the beginning, which would redo every action.</li>
   <li><b>Keep it inside the air gap.</b> The journal holds readings, decisions and approvals. It is as sensitive as the logs and belongs on the same side of the gap, encrypted at rest.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where journals keep systems alive", body='''
  <ul>
   <li><b>Databases.</b> A write-ahead log records each change before it is made, so a database that loses power replays the log and loses nothing it promised. Our journal is the same idea.</li>
   <li><b>Workflow engines.</b> Durable-execution engines such as Temporal record every step of a long business process, so a payment, a delivery and an email each happen once even across machine failures.</li>
   <li><b>Flight data.</b> A drone’s flight controller logs every event to its card as it happens, so after a crash the log still tells the story up to the last moment.</li>
  </ul>
'''))

ROUTE = [("Build", "Sections 1–2 · why your own, the journal", ["why", "journal"]),
         ("Break it", "Sections 3–4 · kill -9, approvals across processes", ["kill", "approval"]),
         ("Compare and secure it", "Sections 5–9, the quiz, then the notebook", ["compare", "lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["How is our journal different from Lesson 67’s checkpoint?", ["It is kept in memory, so it is much faster to read back again", "It appends a line for every step and never changes one", "It saves only the last step", "It is written by the model"], 1, "The whole history, in order.",
   ["It is on disk, with fsync.", None, "That is the checkpoint.", "The runtime writes it."]],
  ["A crash leaves half a line at the end of the journal. What happens on restart?", ["The run cannot start again until a person mends the broken file", "That line is skipped and the step in it is done again", "The run starts from the beginning", "The half line is filled in by guessing"], 1, "Reading stops at the first line that is not valid JSON.",
   ["The complete lines are enough.", None, "Only one step is redone.", "Never guess."]],
 ],
 "q2": [
  ["Why does a waiting run exit instead of sitting in memory?", ["Exiting makes the person answer the question much sooner", "Answers take hours, and the journal holds all it needs", "Python cannot wait", "The supplier needs the memory"], 1, "A new process reads the journal and continues.",
   ["Not related.", None, "It can; there is no reason to.", "Unrelated."]],
  ["With the journal but no keys, where did the rare repeats come from?", ["The journal lost lines that it had already written", "A kill after an order but before its journal line", "The person answered twice", "The supplier crashed"], 1, "A gap of a few milliseconds.",
   ["Written lines survive kill -9.", None, "One answer each.", "Its file survived."]],
 ],
 "final": [
  ["What is the test of an agent runtime in this lesson?", ["How quickly it can answer a single question from the person using it", "Kill it at any moment, start it again, and nothing happens twice", "How many tools it supports", "Whether it uses a framework"], 1, "Durability, measured with kill -9.",
   ["Speed was not the test.", None, "Tools are the specs’ business.", "Ours uses none."]],
  ["What does fsync add after a journal line is written?", ["A signature on the line, so that nobody can change it later", "The disk is asked to keep the line through a power cut", "The line is shorter", "The line is checked as JSON"], 1, "kill -9 alone loses nothing written; fsync asks the disk to keep it through a power cut.",
   ["That is an HMAC.", None, "Same length.", "Reading checks that."]],
  ["Which way of running did no action twice in any night?", ["Starting again from the beginning, with no keys at all", "Journal with keys, and starting again with keys", "Journal without keys", "None of them"], 1, "Keys stop repeats; the journal saves the work.",
   ["That was the worst.", None, "Rare repeats remained.", "Two did."]],
  ["Why is a rare repeat worse than a common one?", ["It costs more money each time that it happens in use", "It gets through testing and appears later in use", "It cannot be fixed", "It breaks the journal"], 1, "Test with many kills, not one.",
   ["The cost is the same.", None, "Keys fix it.", "The journal is fine."]],
  ["In LangGraph, what happens to checkpoints kept by MemorySaver when the process restarts?", ["They are written to PostgreSQL automatically when the process stops", "They are lost", "They move to SQLite", "They are signed"], 1, "In-memory savers live in RAM.",
   ["You choose PostgresSaver yourself.", None, "Only if you use SqliteSaver.", "No."]],
  ["What does Pydantic AI’s durable engine do with a restarted run?", ["Starts the whole run again from the very beginning, every single time it fails", "Replays the completed steps from its journal and retries the one in flight", "Skips the step that was in flight", "Asks a person to finish it"], 1, "The same idea as our journal.",
   ["That is what it avoids.", None, "It retries it.", "Not needed."]],
  ["Which problem does no framework solve for you?", ["Saving the state between the steps of a run so it can resume", "Whether the supplier already received a retried order", "Reading the journal back", "Resuming with the same thread"], 1, "Only a key the supplier honours makes a retry safe.",
   ["Frameworks do that.", None, "They do that.", "They do that."]],
  ["Someone adds a line “answer: yes” to the journal. What stops it?", ["Nothing can stop a line once it is already written in the file", "An HMAC on every line, so the restart refuses a forged one", "fsync", "Rotating the journal"], 1, "Sign each line; fail closed.",
   ["Signatures can.", None, "fsync only stores it.", "Rotation keeps old files."]],
 ],
}

STEPSJS = r'''
const RS=[['run','The run starts. After each node the runtime appends one line to the journal and fsyncs it.',['1 pick → read','2 read → decide','3 decide → report','4 report d1 → pick'],['message d1 fly'],null],
 ['d2','d2 needs a motor: decide → order. The order node runs and the supplier records it with key night:order:d2.',['…','7 decide → order'],['message d1 fly','order d2 motor  [night:order:d2]'],null],
 ['kill','kill -9 lands now: after the order, before line 8 is written. The process is gone.',['…','7 decide → order'],['message d1 fly','order d2 motor  [night:order:d2]'],'kill'],
 ['read','A new process reads the journal. The last complete line, 7, says: next is order.',['…','7 decide → order  ← resume here'],['message d1 fly','order d2 motor  [night:order:d2]'],null],
 ['again','order runs again and sends night:order:d2. The supplier has that key and does nothing.',['…','7 decide → order','8 order → report'],['message d1 fly','order d2 motor  [night:order:d2]','(repeat ignored)'],null],
 ['on','The run carries on to the end: 27 lines in the journal, 8 actions in the supplier’s file, none twice.',['…','8 order → report','…','27 pick → END'],['message d1 fly','order d2 motor','… 8 actions'],null]];
function drawR(st,i){i=Math.max(0,Math.min(i,RS.length-1));const s=RS[i];let h='';
 h+=`<text x="20" y="24" style="font:600 12px var(--f-mono);fill:var(--mute)">JOURNAL (append only)</text><text x="250" y="24" style="font:600 12px var(--f-mono);fill:var(--mute)">SUPPLIER’S FILE</text>`;
 s[2].forEach((t,j)=>h+=`<text x="20" y="${50+j*22}" style="font:12px var(--f-mono);fill:var(--${t.includes('resume')?'acc':'ink'})">${t}</text>`);
 s[3].forEach((t,j)=>h+=`<text x="250" y="${50+j*22}" style="font:12px var(--f-mono);fill:var(--${t.startsWith('(')?'ok':'ink'})">${t}</text>`);
 if(s[4])h+=`<text x="220" y="230" text-anchor="middle" style="font:700 16px var(--f-body);fill:var(--hot)">kill -9</text>`;
 return h}
AM.stepper('rsteps',{steps:RS.map(x=>[x[0],x[1],'']),draw:drawR});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const DR=['d1','d2','d3','d4','d5','d6'],PART={d2:'motor',d4:'propeller'};const SEQ=[];
DR.forEach(d=>{SEQ.push(['pick '+d,null],['read '+d,null],['decide '+d,null]);if(PART[d])SEQ.push(['order '+d,'order '+d+' '+PART[d]]);SEQ.push(['report '+d,'message '+d])});SEQ.push(['pick → END',null]);
function go(){const k=+$('jk').value,J=$('jj').checked,Y=$('jy').checked,gap=$('jgap').checked;$('jkv').textContent=k;
 const journal=[],sup=[],keys=new Set();let ran=0,log=[];
 const act=(e,i)=>{if(!e)return;const key='night:'+e;if(Y&&keys.has(key)){log.push(`   supplier: ${e} again, key seen, ignored`);return}keys.add(key);sup.push(e)};
 for(let i=0;i<k;i++){ran++;act(SEQ[i][1],i);journal.push(i)}
 if(gap&&k<SEQ.length){ran++;act(SEQ[k][1],k);log.push(`kill -9 after step ${k+1}'s work, before its journal line`)}else log.push(`kill -9 after step ${k}`);
 const start=J?journal.length:0;log.push(J?`restart: journal has ${journal.length} lines, resume at step ${start+1}`:'restart: no journal, start at step 1');
 for(let i=start;i<SEQ.length;i++){ran++;act(SEQ[i][1],i)}
 const cnt={};sup.forEach(a=>cnt[a]=(cnt[a]||0)+1);const dup=Object.values(cnt).reduce((s,v)=>s+v-1,0);
 $('jres').innerHTML=`<div><span>Steps run in all</span><b class="num">${ran}</b></div><div><span>Actions in the supplier’s file</span><b class="num">${sup.length}</b></div><div><span>Done twice</span><b class="num">${dup}</b></div>`;
 $('jlog').textContent=log.join('\n')+'\n\nsupplier’s file:\n'+sup.map(a=>'  '+a+(cnt[a]>1?'   ← twice':'')).join('\n')}
['jk','jj','jy','jgap'].forEach(i=>$(i).oninput=go);$('jgo').onclick=go;go();
'''

LESSON = dict(
    num=72, slug="72-agent-runtime", stage=11, stage_name="Multi-agent systems and framework design", concept="runtime",
    title="Your own agent runtime", short="Agent runtime",
    lede="A runtime runs the agents: it starts each step, records it, calls the tools, waits for people and carries on after a crash. You will build one in about a hundred lines, kill it with kill -9 at random moments, and compare what it does with LangGraph and Pydantic AI.",
    minutes=55, needs="needs Lessons 67 and 70",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-72-agent-runtime.ipynb",
    nb_note="Sections 1 to 4 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 5 starts and kills real processes, so run it on Colab or your own computer.",
    nb_intro="Now run your runtime: a journal you can read, crashes in the middle of steps, an approval that waits across restarts, a torn last line, and real kill -9.",
    keyterms=[("agent-runtime", "agent runtime"), ("event-journal", "journal"), ("idempotency-key", "idempotency key")],
    prev=("Lesson 71 · Agent factories", "Agents from specs.", "../71-agent-factories/"),
    next=("Stage 11 project · Two agents that hand over work and survive a restart", "Put the stage together.", "../../projects/stage-11-two-agent-handover/"),
    next_text="Stage 11 ends here, with an optional project: two agents that hand over work and survive a restart. Stage 12 takes the whole system to small boards and air-gapped machines, starting with what can attack it.",
    read=f'Infante, <i>AI Agents and Applications</i> (Manning, 2026), chapters 5 and 12, for the LangGraph way of doing what you build here; LangGraph’s <a href="{LG}">persistence page</a> and Pydantic AI’s <a href="{PY}">durable execution page</a>.',
)

CHEAT = dict(
    lede="A journal, keys, approvals across processes and the kill -9 test, with what each measured. Prints on one sheet.",
    key_aria="an agent runtime appends a line to a journal after every step with fsync, gives every outside action an idempotency key, and exits while it waits for a person",
    key=[(None, "journal + keys", "Test", "kill -9, many times"), ("Wait", "exit, resume later", "Frameworks", "tools still need keys the supplier honours")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An <a href="../../../glossary/#agent-runtime">agent runtime</a> keeps an append-only <a href="../../../glossary/#event-journal">journal</a>, a line a step, fsynced. After a kill it reads the journal and redoes at most the step in flight; an <a href="../../../glossary/#idempotency-key">idempotency key</a> makes that step safe.</p>'),
     dict(h="kill -9 at random", body='KILLTABLE'),
     dict(h="Costs here", body=f'<table><tr><td>night, fsync</td><td class="eq">{CO["fsync_ms"]} ms</td></tr><tr><td>night, no fsync</td><td class="eq">{CO["no_fsync_ms"]} ms</td></tr><tr><td>journal a night</td><td class="eq">{KL["journal-keys"]["journal_bytes"] / 1000:.1f} kB</td></tr><tr><td>start Python + kit</td><td class="eq">{CO["one_process_s"]:.1f} s</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Rare repeats get through testing.</li><li>Keep nonces and keys on disk.</li><li>Sign journal lines; fail closed.</li><li>In-memory savers die with the process.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>f.write(json.dumps(ev) + "\\n"); f.flush(); os.fsync(f.fileno())       # after every step\nfor ev in journal.events(): state, nxt = ev["state"], ev["next"]     # on restart\nsupplier.act("order", (drone, part), key=f"night:order:{drone}")       # a repeat does nothing</code></pre>'),
    ])
CHEAT["boxes"][1]["body"] = '<table>' + "".join(f'<tr><td>{NAMES[k]}</td><td class="eq">{KL[k]["dup"]:.2f} twice a night</td></tr>' for k in KL) + '</table>'
__doc__ = __doc__.replace("KILLNOTE", " ".join(f'{NAMES[k]}: {KL[k]["kills"]:.2f} kills, {KL[k]["dup"]:.3f} duplicates a night, {KL[k]["runs_with_dup"] * 100:.1f}% of nights;' for k in KL))

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 4 are plain Python and run in the browser lab; section 5 starts and kills processes, so run it on Colab or your own computer.")
REF = open(os.path.join(HERE, "l72_ref.py"), encoding="utf-8").read()
RUN = open(os.path.join(HERE, "l72_runner_ref.py"), encoding="utf-8").read()
C2 = '''import tempfile, random, statistics as stt
d = tempfile.mkdtemp(); sup = Supplier(os.path.join(d, "supplier.jsonl")); j = Journal(os.path.join(d, "journal.jsonl"))
status, st = run_journaled(nightly(sup, approve="yes"), dict(START_STATE), j)
print(status, "| journal lines:", len(j.events()), "| supplier:", [a["what"] for a in sup.actions()])
for ev in j.events()[:3]: print(json.dumps(ev)[:120])'''
C3 = '''def crash_night(p, seed, journal=True, keys=True):
    """The nightly check with a crash (an exception) at chance p before or after each node's work, restarted until done."""
    d = tempfile.mkdtemp(); rng = random.Random(seed); sup = Supplier(os.path.join(d, "s.jsonl"), keys=keys, fsync=False)
    jp = os.path.join(d, "j.jsonl"); crashes = 0
    while True:
        if not journal and os.path.exists(jp): os.remove(jp)
        g = nightly(sup, keyed=keys, approve="yes")
        for name in list(g.nodes):
            f = g.nodes[name]
            def wrapped(st, th, f=f):
                if rng.random() < p / 2: raise Crash("before")
                out = f(st, th)
                if rng.random() < p / 2: raise Crash("after the work, before the journal line")
                return out
            g.nodes[name] = wrapped
        try:
            run_journaled(g, dict(START_STATE), Journal(jp, fsync=False)); break
        except Crash:
            crashes += 1
    return dict(dup=sup.duplicates(), crashes=crashes)
for journal, keys in ((True, True), (True, False), (False, True), (False, False)):
    rs = [crash_night(0.05, i, journal, keys) for i in range(300)]
    print(f"journal {journal!s:<5} keys {keys!s:<5}  crashes {stt.mean(r['crashes'] for r in rs):4.2f} a night  done twice {stt.mean(r['dup'] for r in rs):5.3f} a night, in {sum(r['dup'] > 0 for r in rs) / 300:5.1%} of nights")'''
C4 = '''d = tempfile.mkdtemp(); sup = Supplier(os.path.join(d, "s.jsonl")); jp = os.path.join(d, "j.jsonl"); asked = []
status, st = run_journaled(nightly(sup, approve="ask"), dict(START_STATE), Journal(jp), interrupt_before={"order"})
while status == "waiting":                       # each pass is a new 'process': new graph, journal read from disk
    asked.append(st["drone"])
    status, st = run_journaled(nightly(sup, approve="ask"), dict(START_STATE), Journal(jp), interrupt_before={"order"}, answer="yes", by="pcb")
print("asked about", asked, "| answers in the journal:", [(e["value"], e["by"]) for e in Journal(jp).events() if e["type"] == "answer"],
      "| actions", len(sup.actions()), "| done twice", sup.duplicates())
open(jp, "a").write('{"type": "step", "sta')    # a torn last line, as a power cut can leave
print("events read back after a torn line:", len(Journal(jp).events()))'''
C5 = ("import subprocess, signal, sys, time\n"
      "KIT_TEXT = " + repr("import json, os, random, time, hashlib, copy\n" + K.KIT) + "\n"
      "RUNNER_TEXT = " + repr(RUN) + "\n"
      "runner = os.path.join(tempfile.mkdtemp(), 'runner.py'); kit = os.path.join(os.path.dirname(runner), 's11kit.py')\n"
      "open(kit, 'w').write(KIT_TEXT)                 # the kit and the runner side by side, so the child process can import them\n"
      "open(runner, 'w').write(RUNNER_TEXT.replace('/home/user/s11', os.path.dirname(runner)))\n") + '''
def until_done(mode, rng, max_kill_s=0.20):
    d = tempfile.mkdtemp(); kills = 0
    while True:
        p = subprocess.Popen([sys.executable, runner, d, mode], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        p.stdout.readline()
        try:
            p.wait(timeout=rng.uniform(0, max_kill_s))
            if p.returncode == 0: break
        except subprocess.TimeoutExpired:
            p.send_signal(signal.SIGKILL); p.wait(); kills += 1
    s = Supplier(os.path.join(d, "supplier.jsonl")); return dict(kills=kills, dup=s.duplicates())
for mode in ("journal-keys", "journal-nokeys", "restart-nokeys"):
    rs = [until_done(mode, random.Random(i)) for i in range(20)]
    print(f"{mode:<16} kills {stt.mean(r['kills'] for r in rs):4.2f} a night, done twice {stt.mean(r['dup'] for r in rs):5.2f} a night")'''

NOTEBOOK = [
 ("md", "## 1. The workshop and the Stage 11 kit\n\nThe kit now has `Journal`, `Supplier` (the outside world in its own file, honouring keys) and `run_journaled`, the runtime."),
 ("code", K.KIT),
 ("md", "## 2. One night, and its journal"),
 ("code", C2),
 ("md", "## 3. Crashes in the middle of steps\n\nHere a crash is an exception raised before or after a node's work, which the browser lab can do. Section 5 uses real processes and kill -9."),
 ("code", C3),
 ("md", "## 4. An approval that waits across restarts, and a torn last line"),
 ("code", C4),
 ("md", "## 5. Real kill -9\n\nOn Colab or your own computer: the runtime runs in a child process, which is killed at random moments and started again."),
 ("code", C5),
 ("md", "## Try changing this\n\n- Sign every journal line with an HMAC (Lesson 70) and refuse to resume from a changed line. Edit one line by hand and check.\n- Make the supplier forget its keys on restart (keep them in memory only). What comes back in section 3?\n- Add a second agent with its own journal, as in the Stage 11 project, and kill them at different moments."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l72_yt.py"))

F = "../lessons/72-agent-runtime/"
TERMS = [
 dict(id="agent-runtime", name="Agent runtime", also="agent framework core, orchestration runtime", defn="The program that runs agents: it starts each step, records what happened, calls the tools, waits for people and carries on after a crash.",
      phys="Ours is about a hundred lines; killed with kill -9 at random moments, with a journal and keys, it never did an outside action twice.", first=(F + "#why", "Lesson 72 · 1 Why build your own runtime?"), rel=["event-journal", "state-graph", "agent-harness"]),
 dict(id="event-journal", name="Journal (of a run)", also="event log, write-ahead log, durable execution log", defn="An append-only file with one record for every step of a run, written and forced to the disk before the next step, so that a restarted run reads it back and carries on from the last complete record.",
      phys=f"One nightly check wrote 27 lines, about 5.7 kB; fsync after each line made the whole night take {CO['fsync_ms']} ms instead of {CO['no_fsync_ms']}.", first=(F + "#journal", "Lesson 72 · 2 The journal"), rel=["workflow-checkpoint", "idempotency-key", "agent-trace"]),
]
