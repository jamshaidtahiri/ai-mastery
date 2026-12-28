"""Lesson 64 · Planning: ReAct and plan-and-execute.
Experiment (Intel Xeon 2.80 GHz, plain Python, l64_ref.py with s10_world_ref.py; results l64_results.json): the 26 workshop tasks that need
no search, plus 6 "find" tasks (which model is the drone with the most or fewest hours, cycles or motor temperature: six logs, then a log
chosen by their results). 200 runs a task. ReAct is Lesson 60's loop: one model call a step. Plan-and-execute: one planner call writes every
step (results of earlier steps referred to by place), the program checks and runs them, one call answers; a step that fails sends the rest
back to the planner; find tasks need a second planner call for the last step. Both slip 0.10 a step in Lesson 60's five ways.
All 32 tasks: ReAct 90.1% right, 4.64 model calls, 995 words read a task; plan-and-execute 92.9%, 2.60, 554; without checking the plan
before running it 93.4%, 2.56, 540, and 0.363 tool calls a task run before a bad step was found. With no slips: 4.44 against 2.19 calls,
929 against 450 words. By kind (ReAct / plan-and-execute, right and words): lookup 94.1/96.5%, 414/415; compute 92.0/96.7%, 654/461;
compare 92.0/94.5%, 642/447; aggregate 88.7/89.7%, 1,321/547; find 85.3/87.0%, 1,844/892 (3.80 calls). If a step written blind slips more
often: planner slip 0.10 92.5%, 0.15 87.5%, 0.20 81.7%, 0.25 76.4%, 0.30 69.5%. A STRIPS check of a maintenance plan (Lesson 17):
breadth-first search found land, power_off, swap_battery, power_on, take_off; a plan with swap_battery second fails at step 2 (needs off).
Sources: Yao and others, ReAct: Synergizing Reasoning and Acting in Language Models (arXiv 2210.03629).
Reading: Huyen, AI Engineering (O'Reilly, 2025), chapter 6, RAG and Agents, the agents half (planning); the ReAct paper, sections 1 and 2."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s10common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l64_results.json")))
def pc(v): return f"{v * 100:.1f}%"
BK = R["by_kind"]; AL = R["all"]; CL = R["clean"]; PS = R["planner_slip"]; CS = R["classical"]
REACT = "https://arxiv.org/abs/2210.03629"

S = []
S.append(dict(id="why", toc="Two ways", h2="Decide as you go, or plan first", body=f'''
  <p>Every agent so far chose its next step after seeing the last result. That is one way to plan. The other is to write the whole plan first, run it, and only then answer. A technician fixing one drone works the first way: look, decide, act. A crew servicing a fleet before a mission works the second: write the checklist, then go down it.</p>
  <ul>
   <li><b><a href="{G}react">ReAct</a></b> (<a href="{REACT}">Yao and others, 2022</a>) has the model write a short thought, then one action, then read the observation, and repeat. Each step is decided with everything seen so far. Our Lesson 60 loop is ReAct without the written thought.</li>
   <li><b><a href="{G}plan-and-execute">Plan-and-execute</a></b> has a planner call write every step at once, refer to earlier results by place (“the result of step 1”), and hand the list to a program. The program checks it and runs it with no model calls in between. One last call writes the answer. If a step fails, the rest goes back to the planner.</li>
  </ul>
  <p>This lesson measures the trade on 32 workshop tasks, including six where a step cannot be chosen until earlier results are in. Then it links agent planning back to Lesson 17’s classical planner.</p>
'''))

STEPS = stepper_html("plsteps", "Worked example: the same task, two ways",
    "“What is the total flight hours of drones d1, d2, d3?” Press Play to compare the model calls each way makes.",
    "Step-through comparing ReAct and plan-and-execute model calls", viewbox="0 0 420 300")
S.append(dict(id="calls", toc="Model calls", h2="Where the model is called", body=f'''
  <p>Take a total over three drones. ReAct calls the model five times: three logs, one sum, one answer. Each call re-reads the growing conversation. Plan-and-execute calls it twice: once to write four steps, once to answer. The program runs the four tools in between.</p>
  {STEPS}
  <p>With no slips at all, over all 32 tasks, ReAct made {CL["ReAct"]["calls"]} model calls a task and read {CL["ReAct"]["read"]} words. Plan-and-execute made {CL["plan-and-execute"]["calls"]} calls and read {CL["plan-and-execute"]["read"]}. Both ran the same {CL["ReAct"]["tools"]} tools. Fewer model calls means fewer words read, and it also means fewer chances to slip.</p>
'''))

def krow(k, label):
    a, b = BK[k]["ReAct"], BK[k]["plan-and-execute"]
    return f'<tr><td>{label}</td><td class="num">{pc(a["ok"])}</td><td class="num">{pc(b["ok"])}</td><td class="num">{a["calls"]}</td><td class="num">{b["calls"]}</td><td class="num">{a["read"]:,}</td><td class="num">{b["read"]:,}</td></tr>'
S.append(dict(id="measured", toc="Measured", h2="Measured, with slips", body=f'''
  <p>Both stand-ins slip 0.10 a step, in Lesson 60’s five ways. In plan-and-execute a broken step is refused when the plan is checked and sent back for a new plan. A repeated step costs one extra tool call. A step silently left out is not caught, just as an early guess is not caught in ReAct. 200 runs a task:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>task</th><th>right, ReAct</th><th>right, plan first</th><th>model calls, ReAct</th><th>model calls, plan first</th><th>words read, ReAct</th><th>words read, plan first</th></tr></thead><tbody>
   {krow("lookup", "one lookup")}{krow("compute", "lookup, then a sum")}{krow("compare", "compare two drones")}{krow("aggregate", "total over 2 to 6 drones")}{krow("find", "find, then look up (6 + 1 steps)")}
  </tbody></table></div>
  <p>Over all 32 tasks: ReAct {pc(AL["ReAct"]["ok"])} right at {AL["ReAct"]["read"]} words, plan-and-execute {pc(AL["plan-and-execute"]["ok"])} at {AL["plan-and-execute"]["read"]}. The saving grows with the number of tool calls a task needs: single lookups saved nothing, sums and comparisons about 30%, the find tasks {round(100*(1-BK['find']['plan-and-execute']['read']/BK['find']['ReAct']['read']))}% and totals over several drones {round(100*(1-BK['aggregate']['plan-and-execute']['read']/BK['aggregate']['ReAct']['read']))}%. The find tasks show plan-and-execute’s limit. The planner cannot know which drone to look up until the six logs are back, so it needed a second planning call ({BK["find"]["plan-and-execute"]["calls"]} calls a task, not 2).</p>
  {quizbox("q1")}
'''))

S.append(dict(id="assume", toc="The assumption", h2="The number that decides it", body=f'''
  <p>The table above assumes something that may not be true: that a step written blind, as part of a whole plan, is as likely to be right as one written after seeing the last result. A real model writing seven steps at once has less to go on and more to keep straight. Here is plan-and-execute’s success as its planner slips more often, against ReAct’s {pc(AL["ReAct"]["ok"])} at 0.10. These are fresh runs with their own random seed, so the 0.10 column, {pc(PS["0.1"])}, differs from section 3’s {pc(AL["plan-and-execute"]["ok"])} by run-to-run spread alone:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>planner slip rate a step</th>{"".join(f'<th>{float(k):.2f}</th>' for k in PS)}</tr></thead><tbody>
   <tr><td>plan-and-execute right</td>{"".join(f'<td class="num">{pc(v)}</td>' for v in PS.values())}</tr></tbody></table></div>
  <p>The two break even when blind steps slip about 1.2 times as often as ReAct’s steps. That ratio is a property of your model and your tasks, not of the method, so measure it: run both ways on your own task set (Lesson 66). A common middle way plans first and replans after each result that surprises the planner, which is what our find tasks did.</p>
'''))

S.append(dict(id="check", toc="Check the plan", h2="Check the whole plan before running any of it", body=f'''
  <p>A written plan can be checked before anything runs, which ReAct cannot offer. Our plan-and-execute checks every step against the tool schemas (Lesson 61) first, and sends a plan with a broken step back for a new one. Without that check the success rate was much the same ({pc(AL["plan-and-execute, no check before running"]["ok"])}), but {AL["plan-and-execute, no check before running"]["wasted"]} tool calls a task ran before the broken step was reached, and then the plan stopped halfway. With read-only tools that only wastes time. With tools that change the world, a half-run plan leaves the drone half-serviced.</p>
  <p>Lesson 17 checked plans a stricter way: each action has preconditions that must hold, and facts it adds and removes. Here is battery swapping written that way:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>action</th><th>needs</th><th>adds</th><th>removes</th></tr></thead><tbody>
   <tr><td>land</td><td>–</td><td>landed</td><td>flying</td></tr><tr><td>power_off</td><td>landed</td><td>off</td><td>armed</td></tr>
   <tr><td>swap_battery</td><td>off</td><td>fresh</td><td>–</td></tr><tr><td>power_on</td><td>fresh</td><td>armed</td><td>off</td></tr>
   <tr><td>take_off</td><td>armed, fresh</td><td>flying</td><td>landed</td></tr></tbody></table></div>
  <p>Breadth-first search from “flying, armed” to “flying with a fresh battery” finds {", ".join(CS["found"])}. A plan that swaps the battery second, before powering off, fails the check at step {CS["bad_check"][0] + 1}: swap_battery needs “{CS["bad_check"][1][0]}”. A model is a fast, flexible planner that can be wrong. A precondition check is slow to write but never wrong about the rules it knows. Real systems combine them: the model proposes a plan, the checker refuses an unsafe one before it runs.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Plan lab", h2="Try it: write and check a plan", body='''
  <p>Put the five maintenance actions in an order and press Check. The checker walks the plan from “flying, armed” and stops at the first action whose needs are not met.</p>
  <div class="ctl" id="plsel"></div>
  <div class="ctl"><button id="plgo" class="pri">Check</button><button id="plbfs">Show the planner’s plan</button></div>
  <div class="res" id="plres" aria-live="polite"></div>
  <ol class="try">
   <li>Find a plan that passes but does something pointless. Should a checker refuse it?</li>
   <li>Put take_off first. Does the check stop it, and why?</li>
   <li>Which one rule would you add so that a plan cannot swap a battery in the air?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: fewer calls, fewer words", body=f'''
  <ul>
   <li><b>Model calls are the cost.</b> Over all tasks plan-and-execute made {AL["plan-and-execute"]["calls"]} model calls and read {AL["plan-and-execute"]["read"]} words a task, against ReAct’s {AL["ReAct"]["calls"]} and {AL["ReAct"]["read"]}. On a small board, where each call is seconds of reading, that is close to half the time.</li>
   <li><b>Run independent steps together.</b> The six logs of a find task do not depend on each other. A program running a written plan can run them at once, which ReAct, deciding one at a time, cannot.</li>
   <li><b>A small model may plan worse than it reacts.</b> If writing a long plan blind makes it slip 1.5 times as often, plan-and-execute falls below ReAct (section 4). Measure before choosing.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: approve the plan, not just the step", body='''
  <ul>
   <li><b>A plan can be approved as a whole.</b> Show the person every step before any of them runs, including those that change the world. One approval of a readable plan is often safer than ten approvals of single steps, which people stop reading.</li>
   <li><b>Check plans against rules, not only schemas.</b> A plan for a read-only question must contain no set_param. A plan must not use a tool its task does not need. Refuse the plan, not just the step, when one rule fails.</li>
   <li><b>Watch replanning.</b> A tool result that makes the planner replan can carry instructions (Lesson 61). Check every replanned plan as strictly as the first.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where each is used", body='''
  <ul>
   <li><b>ReAct</b> fits exploration, where each result changes what to do next: debugging, research, answering from search.</li>
   <li><b>Plan-and-execute</b> fits procedures, where the steps are known and the results do not change them: fleet checks, report generation, data pipelines.</li>
   <li><b>Classical planners</b> still run where the rules are exact and safety matters: robot task planning, logistics, spacecraft operations. Language models increasingly write the problem for them, and the planner finds the plan.</li>
  </ul>
'''))

ROUTE = [("Two ways", "Sections 1–3 · ReAct, plan-and-execute, measured", ["why", "calls", "measured"]),
         ("Choose and check", "Sections 4–5 · the assumption, checking plans", ["assume", "check"]),
         ("Try and secure it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["How many model calls does ReAct make for a total over three drones?", ["Two: one call to write the plan and one call to give the final answer", "Five: three logs, one sum, one answer", "One", "Three"], 1, "One call a step.",
   ["That is plan-and-execute.", None, "It needs results first.", "It also sums and answers."]],
  ["Why did find tasks need a second planning call?", ["Because the first plan always contains a broken step that must be refused", "The last step depends on which drone the six logs pick", "The budget ran out", "Search failed"], 1, "A step that depends on results cannot be written blind.",
   ["Only sometimes.", None, "Not the cause.", "No search here."]],
 ],
 "q2": [
  ["What does checking the plan before running it prevent?", ["It prevents every kind of slip, including steps that are silently left out", "Half-run plans: 0.363 tool calls a task ran before a broken step was found", "Repeats", "Slow plans"], 1, "With tools that change things, a half-run plan matters.",
   ["Missing steps pass.", None, "Repeats pass.", "Speed is about the same."]],
  ["Why does swap_battery fail at step 2 of the bad plan?", ["Because the battery has already been swapped once in the step before it", "It needs “off”, and the drone is only landed", "It is not an action", "Search found no plan"], 1, "Preconditions must hold before the action.",
   ["It has not.", None, "It is one of the five.", "Search found one."]],
 ],
 "final": [
  ["What does ReAct interleave?", ["Two different language models, which take turns answering the user’s question", "Reasoning and actions: thought, action, observation, repeat", "Search and generation", "Planning and learning"], 1, "Each step is chosen after seeing the last result.",
   ["One model.", None, "That is RAG.", "No learning."]],
  ["Over all tasks, how did plan-and-execute compare on words read?", ["It read far more words, because it must write out the whole plan first", "554 against 995 words a task", "The same", "Twice as many"], 1, "Fewer model calls, each re-reading less.",
   ["The plan is short.", None, "It saved about 44%.", "Fewer."]],
  ["What did the planner slip table show?", ["That plan-and-execute always wins, whatever the model and the task", "It falls below ReAct once blind steps slip about 1.2 times as often", "Slips do not matter", "ReAct always wins"], 1, "Measure that ratio on your own model.",
   ["Not at 0.15.", None, "They do.", "Not at 0.10."]],
  ["Which kind of task suits plan-and-execute best?", ["Exploration, where each result changes what the agent needs to do next", "Procedures whose steps do not depend on results", "Search tasks", "One-step lookups"], 1, "Totals over six drones read 59% fewer words.",
   ["That suits ReAct.", None, "Search is exploration.", "Little to gain."]],
  ["What can a program do with a written plan that ReAct cannot offer?", ["Make the model’s answers more creative by letting it think for longer", "Check every step, and run independent ones at once, before acting", "Skip the tools", "Remove the budget"], 1, "The plan is data you can inspect.",
   ["Not the point.", None, "It still runs tools.", "Budgets still apply."]],
  ["What does breadth-first search find for the battery swap?", ["Power off first, then land, then swap, then power on, and then take off", "Land, power off, swap, power on, take off", "Swap, then land", "No plan"], 1, "The shortest sequence whose preconditions all hold.",
   ["Power off needs landed.", None, "Swap needs off.", "It finds one."]],
  ["A model plan and a STRIPS check: who does what?", ["The checker writes the plan, and the language model checks that it is safe", "The model proposes; the checker refuses unsafe plans before they run", "Neither", "Both write plans"], 1, "Flexible proposer, exact checker.",
   ["The other way round.", None, "They combine.", "One proposes, one checks."]],
  ["Why approve a plan as a whole?", ["Because the person can then skip reading the steps one at a time later on", "People see every step before any runs, instead of approving one at a time", "It is faster to run", "Required by ReAct"], 1, "One readable approval beats ten unread ones.",
   ["They should read it.", None, "Not the reason.", "No."]],
 ],
}

STEPSJS = r'''
const PS=[['The task','Total flight hours of d1, d2, d3. Left: ReAct. Right: plan-and-execute.',0],
 ['Call 1','ReAct: log d1. Plan first: the planner writes all four steps.',1],['Call 2','ReAct: log d2. Plan first: the program runs log d1, log d2, log d3 and the sum, with no model call.',2],
 ['Call 3','ReAct: log d3.',3],['Call 4','ReAct: calc the sum.',4],['Call 5','ReAct answers 697.5. Plan first answered at its second call.',5]];
function drawP(st){let h='';const L=['log d1','log d2','log d3','calc sum','answer'];const n=PS[Math.max(0,Math.min(st,PS.length-1))][2];
 for(let i=0;i<Math.min(n,5);i++)h+=`<rect x="20" y="${20+i*50}" width="180" height="38" rx="8" style="fill:color-mix(in srgb,var(--acc) 18%,transparent);stroke:var(--acc)"/><text x="32" y="${44+i*50}" style="font:13px var(--f-body);fill:var(--ink)">model call ${i+1}: ${L[i]}</text>`;
 if(n>=1)h+=`<rect x="220" y="20" width="180" height="38" rx="8" style="fill:color-mix(in srgb,var(--acc) 18%,transparent);stroke:var(--acc)"/><text x="232" y="44" style="font:13px var(--f-body);fill:var(--ink)">model call 1: plan</text>`;
 if(n>=2){h+=`<rect x="220" y="70" width="180" height="88" rx="8" style="fill:color-mix(in srgb,var(--ok) 15%,transparent);stroke:var(--ok)"/><text x="232" y="92" style="font:12.5px var(--f-mono);fill:var(--ink)">program runs:</text><text x="232" y="112" style="font:12.5px var(--f-mono);fill:var(--ink)">log d1, d2, d3</text><text x="232" y="132" style="font:12.5px var(--f-mono);fill:var(--ink)">calc 212.5 + 388 + 97</text>`;
  h+=`<rect x="220" y="170" width="180" height="38" rx="8" style="fill:color-mix(in srgb,var(--acc) 18%,transparent);stroke:var(--acc)"/><text x="232" y="194" style="font:13px var(--f-body);fill:var(--ink)">model call 2: answer</text>`}
 return h}
AM.stepper('plsteps',{steps:PS.map(x=>[x[0],x[1],'']),draw:drawP});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const A={land:[[],['landed'],['flying']],power_off:[['landed'],['off'],['armed']],swap_battery:[['off'],['fresh'],[]],power_on:[['fresh'],['armed'],['off']],take_off:[['armed','fresh'],['flying'],['landed']]};
const NAMES=Object.keys(A),START=['flying','armed'],GOAL=['flying','fresh'];
const init=['land','swap_battery','power_off','power_on','take_off'];
init.forEach((v,i)=>{const s=document.createElement('select');s.id='pl'+i;s.setAttribute('aria-label','Step '+(i+1));NAMES.forEach(n=>{const o=document.createElement('option');o.value=n;o.textContent=(i+1)+'. '+n;if(n===v)o.selected=true;s.appendChild(o)});$('plsel').appendChild(s)});
function check(plan){let s=new Set(START);for(let i=0;i<plan.length;i++){const[pre,add,del]=A[plan[i]];const miss=pre.filter(x=>!s.has(x));if(miss.length)return{i,miss,s:[...s]};del.forEach(x=>s.delete(x));add.forEach(x=>s.add(x))}return{i:-1,s:[...s]}}
function bfs(){const key=s=>[...s].sort().join(',');const q=[[new Set(START),[]]],seen=new Set([key(START)]);while(q.length){const[s,p]=q.shift();if(p.length&&GOAL.every(g=>s.has(g)))return p;for(const n of NAMES){const[pre,add,del]=A[n];if(pre.every(x=>s.has(x))){const t=new Set(s);del.forEach(x=>t.delete(x));add.forEach(x=>t.add(x));if(!seen.has(key(t))){seen.add(key(t));q.push([t,p.concat([n])])}}}}}
function show(plan){const r=check(plan);const goal=r.i<0&&GOAL.every(g=>r.s.includes(g));
 $('plres').innerHTML=r.i>=0?`<div><span>Stops at step ${r.i+1}</span><b>${plan[r.i]} needs ${r.miss.join(', ')}</b></div><div><span>True then</span><b>${r.s.join(', ')||'nothing'}</b></div>`:`<div><span>All steps allowed</span><b>ends ${r.s.join(', ')}</b></div><div><span>Goal (flying, fresh battery)</span><b>${goal?'reached':'not reached'}</b></div>`}
$('plgo').onclick=()=>show(init.map((_,i)=>$('pl'+i).value));
$('plbfs').onclick=()=>{const p=bfs();p.forEach((v,i)=>$('pl'+i).value=v);show(p)};
show(init);
'''

LESSON = dict(
    num=64, slug="64-planning", stage=10, stage_name="Single agents: loops, tools and memory", concept="planning",
    title="Planning: ReAct and plan-and-execute", short="Planning",
    lede="An agent can decide each step after seeing the last result, or write the whole plan first and run it. You will measure both on 32 workshop tasks, find the one number that decides between them, and check a plan the way Lesson 17’s classical planner does.",
    minutes=45, needs="needs Lessons 17 and 60",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-64-planning.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build both planners: ReAct from Lesson 60, plan-and-execute with a checked plan, the comparison by kind of task, the planner slip rate that decides it, and a STRIPS check of a maintenance plan.",
    keyterms=[("react", "ReAct"), ("plan-and-execute", "plan-and-execute"), ("strips", "STRIPS"), ("classical-planning", "classical planning")],
    prev=("Lesson 63 · Agent memory", "What an agent keeps between runs.", "../63-memory/"),
    next=("Lesson 65 · Reflection, Self-RAG and CRAG", "Check the work, and the sources.", "../65-reflection/"),
    next_text="Plans and actions can still go wrong quietly. Lesson 65 gives the agent a second look: grading what search returned before using it, retrying with other words when it is poor, and checking an answer against its sources.",
    read=f'Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 6, RAG and Agents, the agents half, on planning; then the <a href="{REACT}">ReAct paper</a>, sections 1 and 2.',
)

CHEAT = dict(
    lede="ReAct against plan-and-execute, the number that decides, and checking a plan. Prints on one sheet.",
    key_aria="ReAct calls the model each step; plan-and-execute writes the plan once, a program checks and runs it, and one call answers",
    key=[(None, "think → act → observe, repeat", "ReAct", "one call a step"), ("Plan first", "plan → check → run → answer", "Plan-and-execute", "2 calls + replans")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#react">ReAct</a> decides each step after the last result. <a href="../../../glossary/#plan-and-execute">Plan-and-execute</a> writes every step first, so a program can check and run them; it replans when a step fails or depends on results.</p>'),
     dict(h="32 tasks, slip 0.10", body='<table><tr><td>ReAct</td><td class="eq">90.1%, 4.64 calls, 995 words</td></tr><tr><td>plan first</td><td class="eq">92.9%, 2.60 calls, 554 words</td></tr><tr><td>totals over drones</td><td class="eq">59% fewer words</td></tr></table>'),
     dict(h="What decides it", body='<table><tr><td>planner slip 0.10</td><td class="eq">92.5%</td></tr><tr><td>0.15</td><td class="eq">87.5%</td></tr><tr><td>0.20</td><td class="eq">81.7%</td></tr></table><p>Break-even: blind steps slip about 1.2× as often.</p>'),
     dict(h="Check the plan", body='<ul><li>Schemas for every step before any runs.</li><li>Preconditions (STRIPS) for the rules you know.</li><li>Approve the whole plan.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>plan = planner(task)                                     # one call, every step\nif any(check(s) for s in plan): plan = planner(task)     # refuse before running\nresults = [TOOLS[n](**args(results)) for n, args in plan]\nanswer = model(task, results)                            # one call</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab.")
REF = open(os.path.join(HERE, "l64_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
TASKS_C = "import random, statistics as st\n" + part('R = {}\n', 'R["tasks"] =').replace("make_tasks()", "make_tasks(Q)")
PLAN_C = part('def W(x): return len(str(x).split())\n', 'REPS = 200')
SUM_C = part('REPS = 200\n', 'R["by_kind"] = {}')
CLASS_C = part('# ---------- a classical plan check: steps with preconditions, as in Lesson 17\n', 'R["classical"] = dict(')
C2 = TASKS_C + '\nprint(len(T), "tasks:", dict(Counter(t["kind"] for t in T)))\nprint(TASKS_BY := [t["text"] for t in T if t["kind"] == "find"][:2])'
C3 = "def W(x): return len(str(x).split())\n" + PLAN_C + "\nREPS = 200\n" + SUM_C + '''
print(f"{'task':<10}{'ReAct right':>12}{'plan right':>12}{'ReAct calls':>12}{'plan calls':>12}{'ReAct words':>12}{'plan words':>12}")
for kind in ("lookup", "compute", "compare", "aggregate", "find"):
    ts = [t for t in T if t["kind"] == kind]
    m = StandIn(p_slip=0.10, seed=64); a = summarise([react(t, m) for t in ts for _ in range(REPS)])
    rng = random.Random(64); b = summarise([plan_exec(t, rng) for t in ts for _ in range(REPS)])
    print(f"{kind:<10}{a['ok']:>12.3f}{b['ok']:>12.3f}{a['calls']:>12}{b['calls']:>12}{a['read']:>12,}{b['read']:>12,}")'''
C4 = '''for p in (0.10, 0.15, 0.20, 0.25, 0.30):
    g = random.Random(66); print(f"planner slip {p:.2f}: plan-and-execute right {summarise([plan_exec(t, g, p=p) for t in T for _ in range(REPS)])['ok']:.3f}  (ReAct at 0.10: 0.901)")'''
C5 = CLASS_C + '''
print("planner's plan:", bfs(GOAL))
print("check of the planner's plan:", valid(bfs(GOAL)))
print("check of land, swap_battery, power_off, power_on, take_off:", valid(["land", "swap_battery", "power_off", "power_on", "take_off"]))'''

NOTEBOOK = [
 ("md", "## 1. The workshop from Lesson 60"),
 ("code", K.KIT),
 ("md", "## 2. The tasks, with six whose last step depends on results"),
 ("code", C2),
 ("md", "## 3. ReAct against plan-and-execute, by kind of task"),
 ("code", C3),
 ("md", "## 4. The number that decides: how often a blind step slips"),
 ("code", C4),
 ("md", "## 5. A classical check of a maintenance plan (Lesson 17)"),
 ("code", C5),
 ("md", "## Try changing this\n\n- In `plan_exec`, run the find tasks' six logs as one stage and the last step as a guess (`DS[0]`), with no second planner call. How often is the guess right?\n- Give `ACTIONS` a `charge_battery` action and a goal that needs it. Does `bfs` still find the plan?\n- Make the planner slip twice as often for steps after the third. Who wins now on the totals over six drones?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l64_yt.py"))

F = "../lessons/64-planning/"
TERMS = [
 dict(id="react", name="ReAct", also="reason and act", defn="An agent pattern in which the model writes a short thought, then one action, reads the result, and repeats, so each step is chosen with everything seen so far (Yao and others, 2022).",
      phys="On 32 workshop tasks ReAct made 4.64 model calls and read 995 words a task, 90.1% right at a slip rate of 0.10.", first=(F + "#why", "Lesson 64 · 1 Decide as you go, or plan first"), rel=["agent-loop", "plan-and-execute"]),
 dict(id="plan-and-execute", name="Plan-and-execute", also="plan first, planner–executor", defn="An agent pattern in which one model call writes every step, a program checks and runs them without further model calls, one call answers, and the planner is called again only when a step fails or depends on results.",
      phys="On the same tasks: 2.60 model calls and 554 words a task, 92.9% right, falling below ReAct once blind steps slip about 1.2 times as often.", first=(F + "#why", "Lesson 64 · 1 Decide as you go, or plan first"), rel=["react", "classical-planning"]),
]
