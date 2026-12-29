"""Lesson 68 · Multi-agent patterns: supervisors and teams.
Experiment (Intel Xeon 2.10 GHz, 4 cores, plain Python, l68_ref.py with the kit s11_kit_ref.py; results l68_results.json). Stand-in model
LongStandIn: Stage 10's slips, with the slip chance growing with the words in the agent's context, p = 0.03 + grow × words / 1000 (a stated
assumption). Two jobs, 2,000 runs each. The fleet report (18 parts, 24 tool calls, no part needs another): grow 0.03, one agent 82.1% right,
10,983 words read, 24.0 steps in sequence; 2 workers 84.7%, 8,706, 13.7; 6 workers 79.7%, 7,315, 5.7. grow 0: 87.2 / 88.0 / 83.0%; grow 0.06:
77.1 / 80.8 / 76.9%. The step-by-step job (most hours, its model, its parts; 8 calls): one agent 93.8%, 2,133 words, 9.1 steps; 3 workers in a
chain 92.8%, 2,677, 11.8. Longer instructions (fleet, 500 runs): prompt 180 words: one agent 10,907, 6 workers 7,300 words read; 600: 20,581
and 20,702; 1,500: 40,840 and 50,122. Flight recorder: 200 failed team runs recorded (about 4.0 kB each), all 200 replayed identically without
the model; in 183 one worker went wrong, in 17 two. Six model-sized calls (fixed NumPy work, 0.066 s each) one after another 0.42 s; 2 side by
side 0.21 s; 4 side by side 0.14 s; 6 side by side 0.12 s.
Sources: Cemri and others, Why Do Multi-Agent LLM Systems Fail? (arXiv 2503.13657), abstract: 14 failure modes in three groups (system design,
inter-agent misalignment, task verification), from traces of seven multi-agent frameworks.
Reading: Infante, AI Agents and Applications (Manning, 2026), chapter 12, Multi-agent systems; Poole and Mackworth, Artificial Intelligence:
Foundations of Computational Agents, chapter 14, Multiagent Systems."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s11common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l68_results.json")))
def pc(v): return f"{v * 100:.1f}%"
FL = R["fleet"]["0.03"]; CH = R["chain"]["0.03"]; PR = R["prompt"]; BU = R["budget"]; RC = R["recorder"]; PA = R["parallel"]; CL = R["clean"]
MAST = "https://arxiv.org/abs/2503.13657"

S = []
S.append(dict(id="why", toc="One or several", h2="One agent, or a team?", body=f'''
  <p>Lesson 67 ran one job as one graph. Some jobs are big enough that people reach for several agents: a <b>supervisor</b> that splits the job and hands out the parts, and <b>workers</b> that each do one part in a conversation of their own. Frameworks make this a few lines of code, so the question is not whether you can, but when it helps.</p>
  <p>Think of the six drones again. One mechanic can check them all, one after another, with a long notepad. Six mechanics can check one drone each at the same time and hand their notes to a foreman. That is quicker, but six people must each be told what to do, and the foreman must put six notes together. For a job where each bench needs the last bench’s result, six people only stand in a queue.</p>
  <p>We measure both kinds of job with the same stand-in model and count three things: how often the whole job comes out right, how many words the models read in all, and how many steps happen one after another, which is how long you wait.</p>
'''))

STEPS = stepper_html("tsteps", "Worked example: the fleet report, by one agent and by a team",
    "The same job twice. Press Play, or use Back and Next. Watch each conversation grow, and how long the work takes.",
    "Step-through of one agent against a supervisor with six workers on the fleet report", viewbox="0 0 440 290")
S.append(dict(id="patterns", toc="Team shapes", h2="Three ways to make a team", body=f'''
  <ul>
   <li><b><a href="{G}supervisor-agent">Supervisor and workers</a>.</b> One agent, or plain code, splits the job, gives each worker one part with only the instructions it needs, and merges the answers. The workers never talk to each other.</li>
   <li><b>A chain of <a href="{G}handoff">handoffs</a>.</b> Each agent does one stage and passes its result to the next, like benches in a workshop. Good when stages need different tools or permissions, not for speed.</li>
   <li><b>Peers.</b> Agents of equal rank talk to each other, vote or argue a case. Lesson 69 measures voting and auctions.</li>
  </ul>
  <p>Our supervisor is plain code: it splits the job by drone and merges by position. A supervisor that is itself a model can split jobs it has never seen, but it adds its own slips. Start with code, and use a model only for the split that code cannot make.</p>
  {STEPS}
  {quizbox("q1")}
'''))

def frow(k):
    v = FL[k]; return f'<tr><td>{k}</td><td class="num">{pc(v["ok"])}</td><td class="num">{v["read"]:,}</td><td class="num">{v["steps"]:.1f}</td><td class="num">{v["time"]:.1f}</td></tr>'
S.append(dict(id="split", toc="A job that splits", h2="A job that splits: the fleet report", body=f'''
  <p>The fleet report asks three things about each drone: battery cycles left, motor temperature and fault. That is 18 parts and {R["calls"]["fleet"]} tool calls, and no part needs another’s answer. The stand-in model is Stage 10’s, with one change that we state as an assumption, not a fact about any model: its chance of a slip grows with its context, 0.03 plus 0.03 for every 1,000 words it carries. 2,000 runs each:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>who does it</th><th>whole job right</th><th>words read in all</th><th>model steps</th><th>steps in sequence</th></tr></thead><tbody>
   {frow("one agent")}{frow("2 workers")}{frow("6 workers")}
  </tbody></table></div>
  <ul>
   <li><b>Time falls the most.</b> Six workers side by side finish in {FL["6 workers"]["time"]:.1f} steps in sequence against {FL["one agent"]["time"]:.1f}, because no worker waits for another. That assumes enough cores, or enough model servers, to run all six at once; the edge corner measures what happens when there are fewer.</li>
   <li><b>Words fall too.</b> Every step, an agent reads its whole conversation again, so the words read grow like the square of its length. Six short conversations read {FL["6 workers"]["read"]:,} words against one long one’s {FL["one agent"]["read"]:,}.</li>
   <li><b>Being right is mixed.</b> Two workers did best, {pc(FL["2 workers"]["ok"])} against {pc(FL["one agent"]["ok"])}, because their contexts stayed short. Six workers did worse, {pc(FL["6 workers"]["ok"])}: every worker adds its own answer step, and each answer step is one more chance to stop too early.</li>
  </ul>
  <p>How sure are these? With 2,000 runs, a share near 80% has a margin of about ±1.7 points (95%), and the gap between two such shares about ±2.3 points. So two workers’ lead of {(FL["2 workers"]["ok"] - FL["one agent"]["ok"]) * 100:.1f} points is just past the noise, and differences of a point or less, like the ones in the next paragraph, are within it.</p>
  <p>Without the growing slip chance, one agent and two workers came out almost level ({pc(R["fleet"]["0.0"]["one agent"]["ok"])} and {pc(R["fleet"]["0.0"]["2 workers"]["ok"])}), a difference within the noise, so almost all of the gain in being right comes from the assumption. The gain in time does not depend on it.</p>
'''))

def chrow(k):
    v = CH[k]; return f'<tr><td>{k}</td><td class="num">{pc(v["ok"])}</td><td class="num">{v["read"]:,}</td><td class="num">{v["time"]:.1f}</td></tr>'
S.append(dict(id="chain", toc="A job that does not", h2="A job that does not split", body=f'''
  <p>Now a job whose steps depend on each other: find the drone that has flown the most hours, read its model, and say how many parts that model has. That is {R["calls"]["chain"]} calls, and each needs the one before. A team can only pass it along, one worker for each stage:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>who does it</th><th>job right</th><th>words read in all</th><th>steps in sequence</th></tr></thead><tbody>
   {chrow("one agent")}{chrow("3 workers")}
  </tbody></table></div>
  <p>The team was slower ({CH["3 workers"]["time"]:.1f} steps against {CH["one agent"]["time"]:.1f}), read {(CH["3 workers"]["read"] / CH["one agent"]["read"] - 1) * 100:.0f}% more words and was right slightly less often. Nothing could run side by side, every worker paid for its own instructions and its own answer step, and a wrong drone from the first worker made the other two wrong as well.</p>
  <p>This is the rule of thumb the numbers support: split work that divides into independent parts, and keep step-by-step work with one agent. Cemri and others studied traces of multi-agent systems built with seven popular frameworks and grouped 14 kinds of failure into three: how the system was designed, agents not understanding each other, and nobody checking the result (<a href="{MAST}">arXiv 2503.13657</a>). A chain adds handovers, and every handover is a place to misunderstand.</p>
'''))

def prow(pw):
    v = PR[pw]; return f'<tr><td class="num">{int(pw):,}</td><td class="num">{v["one agent"]:,}</td><td class="num">{v["2 workers"]:,}</td><td class="num">{v["6 workers"]:,}</td></tr>'
S.append(dict(id="budget", toc="Words and budgets", h2="Who pays for the instructions?", body=f'''
  <p>Every worker starts with the instructions and the tool list. Ours were 180 words. Real agents often carry far more: long rules, many tools, examples. The same fleet report with longer instructions, 500 runs each, words read in all:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>instruction words</th><th>one agent</th><th>2 workers</th><th>6 workers</th></tr></thead><tbody>
   {prow("180")}{prow("600")}{prow("1500")}
  </tbody></table></div>
  <p>With short instructions the team saves words. At about 600 words the saving is gone: six workers already read a little more than one agent ({PR["600"]["6 workers"]:,} against {PR["600"]["one agent"]:,}). With 1,500 words of instructions six workers read {(PR["1500"]["6 workers"] / PR["1500"]["one agent"] - 1) * 100:.0f}% more than one agent. So give each worker only the instructions and tools for its part. That is also safer, as Lesson 71 shows.</p>
  <p>A budget makes the cost concrete. Allow 8,000 words for the whole fleet report and one agent never finishes inside it; six workers finish right in {pc(BU["8000"]["t6"])} of runs. Allow 10,000 and two workers manage {pc(BU["10000"]["t2"])}, still none for one agent. The step-by-step job fits in 6,000 words either way.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="recorder", toc="Flight recorder", h2="A flight recorder for agents", body=f'''
  <p>When a team gets a job wrong, which agent went wrong? With one agent, Lesson 66’s trace answers that. With several, the messages between them matter as much as each one’s steps. So record everything, as an aircraft’s <a href="{G}flight-recorder">flight recorder</a> does: every call to every model, with who made it, what it was shown and what it said, one JSON line each.</p>
  <p>We recorded {RC["failed_runs"]} fleet reports that the six-worker team got wrong, about {RC["bytes_mean"] / 1000:.1f} kB each. Then we replayed each one with no model at all: the recorder played back what each worker had said, and the tools ran again. All {RC["replayed_identical"]} replays came out exactly as the original, step for step. In {RC["workers_wrong"]["1"]} of them one worker had gone wrong, and in {RC["workers_wrong"].get("2", 0)} two. Most often a worker had answered before it finished.</p>
  <p>Replay matters because a real model with sampling will not make the same mistake twice on demand. With the recording you can rerun a failure as often as you like and step through exactly what each worker saw and said. Replay alone cannot tell you whether a change would have saved the run: change a prompt or an error message and the model sees a new input, so you need a new model answer from that point on. Replay up to the change, then let the model run from there.</p>
'''))

S.append(dict(id="lab", toc="Team lab", h2="Try it: split the fleet report", body='''
  <p>A smaller copy of the notebook’s stand-in in your browser, so its numbers come close to the tables without matching them. Choose the team size, how much a long context hurts, and how long the instructions are, then run 1,000 fleet reports.</p>
  <div class="ctl"><label for="tw">Workers</label><select id="tw"><option value="1">1 (one agent)</option><option value="2" selected>2</option><option value="3">3</option><option value="6">6</option></select>
   <label for="tg">Extra slips per 1,000 words</label><input type="range" id="tg" min="0" max="0.1" step="0.01" value="0.03"><b id="tgv" class="num">0.03</b>
   <label for="tp">Instruction words</label><input type="range" id="tp" min="100" max="2000" step="100" value="200"><b id="tpv" class="num">200</b>
   <button id="tgo" class="pri">Run 1,000 reports</button></div>
  <div class="res" id="tres" aria-live="polite"></div>
  <ol class="try">
   <li>Set the extra slips to 0. Does a team still help, and with what?</li>
   <li>With 2,000 instruction words, which team size reads the fewest words?</li>
   <li>Raise the extra slips to 0.10. Which team size is now right most often?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: side by side on one small machine", body=f'''
  <ul>
   <li><b>Side by side needs cores.</b> Six workers only finish faster if their model calls run at the same time. We ran six calls of fixed arithmetic, {PA["one_call_s"]} s each, on this {PA["cores"]}-core Intel Xeon 2.10 GHz: {PA["1"]:.2f} s one after another, {PA["2"]:.2f} s two at a time, {PA["4"]:.2f} s four at a time and {PA["6"]:.2f} s six at a time. Past the number of cores, more workers gained almost nothing.</li>
   <li><b>One model, many conversations.</b> Six workers do not need six copies of a model. One model server holding several conversations at once saves memory, which a small board has least of. Lesson 35’s cache is kept per conversation, so each worker still costs its own cache.</li>
   <li><b>We did not measure a real model here.</b> A real model is held back by how fast memory feeds the cores, so side by side may gain less than our arithmetic did. Measure on your own board before you plan a team around it.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: every handover is a door", body='''
  <ul>
   <li><b>Least privilege for each worker.</b> A worker that only reads logs gets only the log tool. Then a planted sentence in one drone’s log can make that worker say something wrong, but not order parts or change settings.</li>
   <li><b>A worker’s answer is data, not an order.</b> The supervisor merges answers into fixed places. It never runs a worker’s text as an instruction, because that text may carry words from a log or a web page.</li>
   <li><b>One agent’s mistake spreads.</b> In the chain, a wrong drone from the first worker made the next two wrong. Check each handover against what it should look like: a drone name must be one of d1 to d6, a part count a small whole number.</li>
   <li><b>The recording is sensitive.</b> It holds every reading and every message. Keep it like the logs, inside the air gap, with only the people who investigate failures able to read it.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where teams of agents are used", body='''
  <ul>
   <li><b>Research over many sources.</b> A supervisor sends workers to read different sources at the same time and merges their notes: independent parts, so a team helps.</li>
   <li><b>A survey of many fields.</b> Each drone in a group surveys its own field and reports to a ground station: the same shape as the fleet report.</li>
   <li><b>Writing code.</b> Changing one function, then its tests, then its callers is a chain. Most of it is best done by one agent that keeps the whole change in view.</li>
  </ul>
  <p>Before you build a team, ask whether the parts are independent and whether you need the answer sooner. If both answers are no, one agent will do.</p>
'''))

ROUTE = [("Compare", "Sections 1–2 · one agent or a team, three team shapes", ["why", "patterns"]),
         ("Measure", "Sections 3–5 · a job that splits, one that does not, budgets", ["split", "chain", "budget"]),
         ("Record and try it", "Sections 6–10, the quiz, then the notebook", ["recorder", "lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What does a supervisor do in a team of agents?", ["It runs every tool itself, one call at a time, for each worker", "It splits the job, hands out parts and merges the answers", "It checks each worker’s spelling", "It trains the workers on each other’s answers"], 1, "The workers each do one part in their own conversation.",
   ["Then it would be one agent.", None, "Merging is about answers, not spelling.", "Nothing is trained here."]],
  ["Our supervisor was plain code. When is a model needed for that job?", ["Never: a model is always worse at splitting work than code is", "When the split cannot be written in code ahead of time", "Whenever there are more than two workers", "Only when the workers use different models"], 1, "Code first; a model only for the split code cannot make.",
   ["A model can split jobs it has never seen.", None, "The count of workers does not matter.", "Unrelated."]],
 ],
 "q2": [
  ["Why did six short conversations read fewer words than one long one?", ["Workers skip the instructions altogether", "Each step re-reads the whole conversation, so words grow like the square of its length", "Six workers make fewer mistakes", "The tools send workers shorter results than one agent gets, so far less text comes back each step"], 1, "Short conversations are cheap to re-read.",
   ["Each worker reads them.", None, "Six workers were right less often.", "The results were the same."]],
  ["With 1,500 words of instructions, what happened to the team of six?", ["It read the fewest words of the three ways", "It read the most words of the three", "It could no longer finish the job", "Its answers came out right more often"], 1, "Every worker pays for the instructions again.",
   ["That was with 180 words.", None, "It finished as before.", "Instructions did not change the slips."]],
 ],
 "final": [
  ["Which job gains most from a team of workers working side by side?", ["One whose steps each need the result of the step before them", "One that splits into independent parts", "Any job, as long as there are at least six workers", "A job of a single tool call"], 1, "No worker waits for another.",
   ["That is a chain: nothing runs side by side.", None, "Six workers did worse than two here.", "Nothing to split."]],
  ["For the fleet report, what fell most when six workers did it?", ["The share of jobs done right, which rose by ten points", "The steps in sequence, from 24 to under 6", "The number of tool calls", "The instruction words"], 1, "Time is the dependable gain of a team.",
   ["It fell slightly.", None, "The calls stayed 24; steps rose.", "Each worker needs them."]],
  ["Why did six workers get the fleet report right less often than two?", ["Their contexts were the longest of all three ways of doing the job", "Every worker adds an answer step, one more chance to stop early", "The supervisor merged their answers in the wrong order", "Six workers ran out of words"], 1, "More agents, more places to slip.",
   ["They were the shortest.", None, "The merge is by position.", "There was no budget in that table."]],
  ["In the step-by-step job, the team of three was…", ["faster, but read more words than the single agent did", "slower and read more words", "faster and cheaper", "unable to finish"], 1, "11.8 steps against 9.1, and about a quarter more words.",
   ["Nothing could run side by side.", None, "Neither.", "It finished 92.8% right."]],
  ["The gain in being right for two workers depended on what?", ["Our stated assumption that long contexts cause slips", "The tools being faster for workers", "The workers using a different model", "Nothing: it holds for every model, with or without the assumption"], 0, "Without it the two came out level, within the noise; the gain in time does not depend on it.",
   [None, "The tools are the same.", "Same stand-in.", "It vanished without the assumption."]],
  ["What does a flight recorder for agents keep?", ["Only each agent’s final answer, with the time that it arrived", "Every model call: who, what it was shown and what it said", "The model’s weights", "The supervisor’s code"], 1, "Enough to replay a run with no model.",
   ["Not enough to find who went wrong.", None, "Not needed to replay.", "That is in the repository."]],
  ["Why replay a failed run from the recording instead of running it again?", ["Replay is the only way to run the tools", "A real model may not make the same mistake twice on demand", "Replay makes the answers come out right, so the failure goes away", "Recording changes the model"], 1, "The recording makes a failure repeatable.",
   ["Tools run either way.", None, "It replays the same mistake.", "It only watches."]],
  ["On a 4-core machine, what did running six calls side by side give?", ["Exactly six times faster than running them one after another", "About 3.5 times faster, little gain past four at a time", "No gain at all, because Python runs only one thing", "Slower than one after another"], 1, "Side by side needs cores.",
   ["There are only four cores.", None, "Separate processes ran at once.", "It was faster."]],
 ],
}

STEPSJS = r'''
const TS=[['one','One agent starts the fleet report: instructions and 18 questions, about 300 words.',1,[300],1],
 ['one2','It works through d1 to d6, 24 calls. Each step it re-reads its whole conversation, so the words read keep growing.',1,[300,650],12],
 ['one3','After 25 steps it answers all 18 parts at once: about 11,000 words read in all, 25 steps of waiting.',1,[300,650,1000],25],
 ['sup','Now a supervisor (plain code) splits the job by drone: six workers, each told only about its own drone.',6,[0],0],
 ['work','Each worker starts with the instructions and three questions, about 250 words, and they all run at the same time.',6,[250],1],
 ['work2','Each worker makes 4 calls and answers: 5 steps. Its conversation stays short.',6,[250,330],5],
 ['merge','The supervisor puts the six answers in order. About 7,000 words read in all, and 5 steps of waiting.',6,[250,330],5],
 ['catch','The catch: six answer steps instead of one, and six copies of the instructions. Long instructions or a chain of steps undo the gain.',6,[250,330],5]];
function drawT(st,i){i=Math.max(0,Math.min(i,TS.length-1));const s=TS[i];let h='';
 h+=`<text x="20" y="22" style="font:600 12px var(--f-mono);fill:var(--mute)">${s[2]===1?'ONE AGENT':'SUPERVISOR AND SIX WORKERS'}</text>`;
 if(s[2]===1){const w=s[3][s[3].length-1];h+=`<rect x="20" y="40" width="${Math.min(400,w/2.6)}" height="40" rx="6" style="fill:color-mix(in srgb,var(--acc) 25%,transparent);stroke:var(--acc)"/>`;
  h+=`<text x="26" y="65" style="font:12px var(--f-mono);fill:var(--ink)">context ${w} words</text>`}
 else{h+=`<rect x="170" y="36" width="100" height="26" rx="6" style="fill:var(--bg2);stroke:var(--line2)"/><text x="220" y="54" text-anchor="middle" style="font:12px var(--f-body);fill:var(--ink)">supervisor</text>`;
  for(let k=0;k<6;k++){const x=20+k*70,w=s[3][s[3].length-1];h+=`<line x1="220" y1="62" x2="${x+30}" y2="92" style="stroke:var(--mute)"/>`;
   if(w)h+=`<rect x="${x}" y="92" width="60" height="${Math.max(18,w/6)}" rx="5" style="fill:color-mix(in srgb,var(--hot) 22%,transparent);stroke:var(--hot)"/><text x="${x+30}" y="${108}" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--ink)">d${k+1}</text>`}}
 h+=`<text x="20" y="200" style="font:600 12px var(--f-mono);fill:var(--mute)">STEPS OF WAITING</text>`;
 h+=`<rect x="20" y="210" width="${s[4]*15}" height="16" rx="4" style="fill:var(--acc)"/><text x="${28+s[4]*15}" y="223" style="font:12px var(--f-mono);fill:var(--ink)">${s[4]}</text>`;
 return h}
AM.stepper('tsteps',{steps:TS.map(x=>[x[0],x[1],'']),draw:drawT});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const CALLS=[2,1,1];
function agent(parts,pw,g,R){let ctx=pw+12*parts,read=0,steps=0,ok=true,err=false;
 const need=[];for(let i=0;i<parts;i++)need.push(CALLS[i%3]);const todo=need.reduce((a,b)=>a+b,0)+1;let done=0;
 while(done<todo&&steps<4*todo+4){steps++;read+=ctx;const p=err?0.1:0.03+g*ctx/1000;
  if(R()<p){const r=R();if(r<0.15||(done===todo-1&&r<0.3)){ctx+=4;return{ok:false,read,steps}}err=true;ctx+=22;continue}
  err=false;ctx+=done===todo-1?6*parts:18;done++}
 return{ok:done===todo,read,steps}}
function go(){const W=+$('tw').value,g=+$('tg').value,pw=+$('tp').value;$('tgv').textContent=g.toFixed(2);$('tpv').textContent=pw;
 const N=1000,R=Math.random;let ok=0,read=0,time=0;
 for(let n=0;n<N;n++){const per=18/W;let all=true,rd=0,tm=0;
  for(let w=0;w<W;w++){const r=agent(per,pw,g,R);all=all&&r.ok;rd+=r.read;tm=Math.max(tm,r.steps)}
  if(W>1)rd+=pw+12*18+30;ok+=all;read+=rd;time+=tm}
 $('tres').innerHTML=`<div><span>Whole report right</span><b class="num">${(100*ok/N).toFixed(1)}%</b></div><div><span>Words read in all</span><b class="num">${Math.round(read/N).toLocaleString()}</b></div><div><span>Steps of waiting</span><b class="num">${(time/N).toFixed(1)}</b></div>`}
['tw','tg','tp'].forEach(i=>$(i).oninput=go);$('tgo').onclick=go;go();
'''

LESSON = dict(
    num=68, slug="68-multi-agent-patterns", stage=11, stage_name="Multi-agent systems and framework design", concept="multiagent",
    title="Multi-agent patterns: supervisors and teams", short="Agent teams",
    lede="A supervisor that hands out parts of a job to workers can finish sooner, or only cost more. You will run the same jobs with one agent and with teams, thousands of times, and find which jobs a team helps with, what it costs, and how to find which agent went wrong.",
    minutes=50, needs="needs Lesson 67",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-68-multi-agent-patterns.ipynb",
    nb_note="Sections 1 to 5 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 6 needs several processes, so run it on Colab or your own computer.",
    nb_intro="Now build the team: jobs made of parts, a code supervisor with workers, a chain of handoffs, and a flight recorder that replays a failure without the model.",
    keyterms=[("supervisor-agent", "supervisor"), ("handoff", "handoff"), ("flight-recorder", "flight recorder")],
    prev=("Lesson 67 · State graphs, checkpoints and human approval", "Survive a crash.", "../67-state-graphs/"),
    next=("Lesson 69 · Coordination and negotiation", "Who does which part, and for what.", "../69-coordination/"),
    next_text="Here the supervisor decided who does what. Lesson 69 lets agents decide among themselves: by bidding for tasks, by auction and by vote, and measures when that goes wrong.",
    read='Infante, <i>AI Agents and Applications</i> (Manning, 2026), chapter 12, Multi-agent systems; Poole and Mackworth, <i>Artificial Intelligence: Foundations of Computational Agents</i>, chapter 14, Multiagent Systems; then Cemri and others, <a href="https://arxiv.org/abs/2503.13657">Why Do Multi-Agent LLM Systems Fail?</a>, sections 1 and 3.',
)

CHEAT = dict(
    lede="When a team of agents helps, what it costs, and how to find which agent went wrong. Prints on one sheet.",
    key_aria="split a job among workers only when its parts are independent; give each worker only what its part needs; record every call to replay failures",
    key=[(None, "independent parts", "Split", "side by side"), ("Chain", "keep with one agent", "Record", "every call, then replay")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#supervisor-agent">supervisor</a> splits a job among workers, each in a short conversation of its own. It pays when the parts are independent and you want the answer sooner; a chain of <a href="../../../glossary/#handoff">handoffs</a> only adds cost.</p>'),
     dict(h="Fleet report, 2,000 runs", body='<table><tr><td>one agent</td><td class="eq">82% · 24 steps</td></tr><tr><td>2 workers</td><td class="eq">85% · 14 steps</td></tr><tr><td>6 workers</td><td class="eq">80% · 6 steps</td></tr></table>'),
     dict(h="Step-by-step job", body='<table><tr><td>one agent</td><td class="eq">94% · 9 steps</td></tr><tr><td>3-worker chain</td><td class="eq">93% · 12 steps, +25% words</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Long instructions are paid per worker.</li><li>Each worker adds an answer step.</li><li>Side by side needs cores.</li><li>Merge answers as data, never as orders.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>groups = [parts[i:i + k] for i in range(0, len(parts), k)]            # a code supervisor\nanswers = [run(job(g), fresh_model(), max_steps=...) for g in groups]   # side by side in a real system\nlines.append(json.dumps(dict(who=w, n=n, result=r, out=out)))           # flight recorder: replay later</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 5 are plain Python and run in the browser lab; section 6 needs several processes.")
REF = open(os.path.join(HERE, "l68_ref.py"), encoding="utf-8").read()
PAR = open(os.path.join(HERE, "l68_par_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
SETUP = "import statistics as stt\n" + part("R = {}\n", "N = 2000")
C2 = SETUP + '''
N = 300
mk = lambda seed: LongStandIn(p0=0.03, grow=0.03, seed=seed)
rows = {"one agent": [single(job(FLEET_JOB, "fleet"), mk(i)) for i in range(N)],
        "2 workers": [run_team(FLEET_JOB, 2, lambda w, i=i: mk(1000 * i + w)) for i in range(N)],
        "6 workers": [run_team(FLEET_JOB, 6, lambda w, i=i: mk(1000 * i + w)) for i in range(N)]}
for k, rs in rows.items():
    print(f"{k:<10} right {stt.mean(r['ok'] for r in rs):6.1%}  words read {stt.mean(r['read'] for r in rs):7.0f}  steps in sequence {stt.mean(r['time'] for r in rs):5.1f}")'''
C3 = '''c1 = [single(CHAIN_ONE, mk(i)) for i in range(N)]
c3 = [chain_team(lambda k, i=i: mk(1000 * i + k)) for i in range(N)]
for k, rs in (("one agent", c1), ("3 workers", c3)):
    print(f"{k:<10} right {stt.mean(r['ok'] for r in rs):6.1%}  words read {stt.mean(r['read'] for r in rs):6.0f}  steps in sequence {stt.mean(r['time'] for r in rs):5.1f}")'''
C4 = '''for pw in (180, 600, 1500):
    mkp = lambda seed: LongStandIn(p0=0.03, grow=0.03, prompt_words=pw, seed=seed)
    one = stt.mean(run(job(FLEET_JOB), mkp(i), max_steps=100, prompt_words=pw)["read"] for i in range(100))
    six = stt.mean(run_team(FLEET_JOB, 6, lambda w, i=i: mkp(1000 * i + w), prompt_words=pw)["read"] for i in range(100))
    print(f"instructions {pw:>4} words: one agent reads {one:7.0f}, six workers {six:7.0f}")'''
C5 = '''lines = []
for i in range(200):
    lines = []; r = run_team(FLEET_JOB, 6, lambda w, i=i: LongStandIn(p0=0.03, grow=0.03, seed=77000 + 1000 * i + w), lines=lines)
    if not r["ok"]: break
print("a failed run:", len(lines), "lines,", sum(len(l) + 1 for l in lines), "bytes")
rp = run_team(FLEET_JOB, 6, lambda w: Replay(lines, f"worker {w + 1}"))
print("replay gives the same answers:", rp["answer"] == r["answer"])
for w, x in enumerate(r["runs"]):
    if x["answer"] != rp["runs"][w]["answer"] or not job_ok(job(FLEET_JOB[3 * w:3 * w + 3]), x["answer"]):
        print(f"worker {w + 1} went wrong; its trace:", x["trace"])'''
C6 = PAR.split('"""', 2)[2].lstrip("\n").replace('json.dump(R, open("l68/par.json", "w")); ', "")

NOTEBOOK = [
 ("md", "## 1. The workshop and the Stage 11 kit\n\nThe drone workshop from Stage 10, Lesson 67's graph runtime, and this lesson's additions: `LongStandIn` (slips grow with the context), `job`, `run_team`, `Recorder` and `Replay`."),
 ("code", K.KIT),
 ("md", "## 2. A job that splits: the fleet report\n\nFewer runs than the lesson's 2,000, so the browser stays quick; the numbers come close."),
 ("code", C2),
 ("md", "## 3. A job that does not split: a chain of three stages"),
 ("code", C3),
 ("md", "## 4. Who pays for the instructions?"),
 ("code", C4),
 ("md", "## 5. A flight recorder, and a replay with no model"),
 ("code", C5),
 ("md", "## 6. Side by side on this machine\n\nRun this on Colab or your own computer: the browser lab cannot start processes."),
 ("code", C6),
 ("md", "## Try changing this\n\n- Give the supervisor a slip of its own: with probability 0.02 it merges two answers in the wrong place. How does each team size change?\n- Split the fleet report by question instead of by drone (all the cycles to one worker). Which is better, and why?\n- Record a failed chain run. Replay it up to the first worker's mistake, then give that worker a clearer error message and let the stand-in model run on from there: does the run come out right now?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l68_yt.py"))

F = "../lessons/68-multi-agent-patterns/"
TERMS = [
 dict(id="supervisor-agent", name="Supervisor (of agents)", also="orchestrator, manager agent, orchestrator-worker", defn="The part of a team of agents that splits a job into parts, gives each part to a worker agent with only what it needs, and merges the workers' answers; it can be plain code or a model.",
      phys="Splitting the fleet report among six workers cut the steps of waiting from 24.0 to 5.7, but the share of reports right fell from 82.1% to 79.7%.", first=(F + "#patterns", "Lesson 68 · 2 Three ways to make a team"), rel=["handoff", "agent-loop", "multi-agent-rl"]),
 dict(id="handoff", name="Handoff", also="handover, agent transfer", defn="Passing a job, or its result so far, from one agent to the next, as in a chain where each agent does one stage; every handoff is a place where a result can be misunderstood.",
      phys="A three-stage chain was slower than one agent (11.8 against 9.1 steps) and read 25% more words.", first=(F + "#chain", "Lesson 68 · 4 A job that does not split"), rel=["supervisor-agent"]),
 dict(id="flight-recorder", name="Flight recorder (for agents)", also="replay log, session recording", defn="A record of every model call in a run, with which agent made it, what it was shown and what it said, enough to replay the run exactly with no model and find which agent went wrong.",
      phys="About 4.0 kB a run for the six-worker fleet report; all 200 failed runs recorded replayed identically.", first=(F + "#recorder", "Lesson 68 · 6 A flight recorder for agents"), rel=["agent-trace", "supervisor-agent"]),
]
