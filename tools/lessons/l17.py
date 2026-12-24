"""Lesson 17 · Classical planning with STRIPS and PDDL. Every number recomputed in the notebook; the JS planner was checked against Python on 40 states.
Drone, places depot / clinic / school, parcels med and kit at the depot. Goal: med at the clinic, kit at the school.
18 useful ground actions, 45 reachable states, best plan 7 actions.
Expanded: no heuristic 35, goal count 30, add-up relaxed costs (h_add) 12 (h at start 6, true 7).
Bigger: 5 places, 4 parcels: 60 actions, 5,625 states, plan 15 actions; expanded 4,385 / 2,838 / 33."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
DOMAIN = """(define (domain delivery)
  (:requirements :strips :typing)
  (:types place parcel)
  (:predicates (drone-at ?l - place) (at ?p - parcel ?l - place)
               (holding ?p - parcel) (empty))
  (:action fly
    :parameters (?from ?to - place)
    :precondition (drone-at ?from)
    :effect (and (drone-at ?to) (not (drone-at ?from))))
  (:action pick
    :parameters (?p - parcel ?l - place)
    :precondition (and (drone-at ?l) (at ?p ?l) (empty))
    :effect (and (holding ?p) (not (at ?p ?l)) (not (empty))))
  (:action drop
    :parameters (?p - parcel ?l - place)
    :precondition (and (drone-at ?l) (holding ?p))
    :effect (and (at ?p ?l) (empty) (not (holding ?p)))))"""
PROBLEM = """(define (problem two-parcels)
  (:domain delivery)
  (:objects depot clinic school - place  med kit - parcel)
  (:init (drone-at depot) (at med depot) (at kit depot) (empty))
  (:goal (and (at med clinic) (at kit school))))"""

S = []
S.append(dict(id="facts", toc="States as facts", h2="A state as a list of true facts", body=f'''
  <p>A drone at the depot must take a box of medicine to the clinic and a first-aid kit to the school. It carries one parcel at a time. In Lesson 14 we wrote states by hand. A planner instead describes the world with short <b>facts</b> that are either true or false, and a state is simply the set of facts that are true now:</p>
  <div class="eq">drone-at depot · at med depot · at kit depot · empty</div>
  <p>“empty” means the drone’s hook holds nothing. Anything not on the list is false: the drone is not at the school, it is not holding the kit. The <b>goal</b> is a list of facts that must be true at the end, and it says nothing about the rest:</p>
  <div class="eq">at med clinic · at kit school</div>
  <p>Where the drone ends up does not matter, so any of several final states counts as reaching the goal.</p>'''))

S.append(dict(id="strips", toc="Actions in STRIPS", h2="Actions: what they need, what they add, what they remove", body=f'''
  <p>Each action is written once, in three parts. This way of writing actions is called <a href="{G}strips">STRIPS</a>, after the 1971 planner built for the Shakey robot, the same project that gave us A*.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>action</th><th>needs (precondition)</th><th>adds</th><th>removes</th></tr></thead><tbody>
   <tr><td>fly from A to B</td><td>drone-at A</td><td>drone-at B</td><td>drone-at A</td></tr>
   <tr><td>pick parcel P at L</td><td>drone-at L, at P L, empty</td><td>holding P</td><td>at P L, empty</td></tr>
   <tr><td>drop parcel P at L</td><td>drone-at L, holding P</td><td>at P L, empty</td><td>holding P</td></tr>
  </tbody></table></div>
  <h3>Worked example: one action</h3>
  <p>In the start state, can the drone <b>pick med at depot</b>? It needs drone-at depot, at med depot and empty. All three are on the list, so yes. Apply it: take away “at med depot” and “empty”, add “holding med”. The new state is</p>
  <div class="eq">drone-at depot · at kit depot · holding med</div>
  <p>Now “pick kit at depot” is not allowed: it needs “empty”, which has just gone. The one-parcel rule was never written as a special case; it falls out of the facts. With three places and two parcels these three action types become 18 concrete actions, and the drone can be in 45 different states.</p>
  {quizbox("q1")}'''))

STEP = stepper_html("plsteps", "Worked example: the seven-step plan",
    "Each step checks the action’s needs against the state, removes its facts (struck out) and adds new ones (marked). Press Play, or use Back and Next.",
    "Step-through of the delivery plan, showing the true facts after each action", "0 0 440 230")
S.append(dict(id="search", toc="Planning is search", h2="Planning is search over these states", body=f'''
  <p>A <a href="{G}classical-planning">classical planner</a> is the search of Lesson 14 with states made of facts. From a state, the moves are the actions whose needs are met, and the goal test asks whether every goal fact is true. Breadth-first search returns the shortest plan, seven actions:</p>
  {STEP}
  <p>Breadth-first expands 35 of the 45 states to prove nothing shorter exists. The planner was never told how to deliver parcels. It was told what each action needs and does, and the order fell out of the search, including the flight back to the depot that a quick human plan might forget.</p>'''))

S.append(dict(id="pddl", toc="PDDL", h2="Writing it down for any planner: PDDL", body=f'''
  <p>Planners share one language, <a href="{G}pddl">PDDL</a> (Planning Domain Definition Language), used by the International Planning Competition since 1998. A problem is two files. The <b>domain</b> describes the kinds of things and the actions, with variables marked by ?:</p>
  <pre><code>{DOMAIN}</code></pre>
  <p>The <b>problem</b> lists the actual objects, the start facts and the goal:</p>
  <pre><code>{PROBLEM}</code></pre>
  <p>The split matters: the same domain file serves every delivery job, with any number of places and parcels. Open planners such as Fast Downward read these two files and print a plan, entirely offline. The notebook writes both files and solves them with a short planner of its own.</p>
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The planning lab", h2="Try it: plan by hand, then ask the planner", body=f'''
  <p>The buttons show only the actions whose needs are met in the current state. Build a plan by hand, watch the facts change, and see when the goal is reached. At any point, ask the planner to finish from where you are.</p>
  <div class="lab2">
   <div><div class="res" id="plstate" aria-live="polite"></div><div class="btns" id="placts" role="group" aria-label="Actions allowed now"></div></div>
   <div>
    <div class="res" id="plres" aria-live="polite"></div>
    <div class="btns"><button id="plsolve" class="pri">Plan from here</button><button id="plundo">Undo</button><button id="plreset">Start again</button></div>
    <p class="small" id="plplan"></p>
   </div>
  </div>
  <p>Try picking the kit first, or flying to the school empty-handed. The planner from that state still finds the shortest way to finish, and you can compare its length with your own.</p>'''))

S.append(dict(id="heuristic", toc="Planning heuristics", h2="Heuristics for free: pretend nothing is ever removed", body=f'''
  <p>For bigger jobs, breadth-first is too slow. With five places and four parcels there are 5,625 states and the best plan has 15 actions. Lesson 15 said: estimate the cost to go by solving an easier problem.</p>
  <p>Planners use a famous one, the <a href="{G}delete-relaxation">delete relaxation</a>: pretend actions only add facts and never remove them. A drone that has been at the depot stays “at the depot” even after it flies away, and dropping a parcel does not stop you holding it.</p>
  <h3>Worked example: the estimate at the start</h3>
  <ol class="work">
   <li>holding med costs 1 (pick, whose needs are all true now). drone-at clinic costs 1 (fly).</li>
   <li>at med clinic needs both of those: 1 + 1 + 1 = 3. In the same way at kit school costs 3.</li>
   <li>Add the goal facts: 3 + 3 = <b>6</b>. The true answer is 7.</li>
  </ol>
  <p>Here it came out below the truth, but adding up can count shared steps twice, so it can overestimate. Planners accept that: like weighted A*, they trade the guarantee for speed.</p>
  <div class="scroll-x"><table class="wtab" style="max-width:560px"><thead><tr><th>A* with…</th><th>2 parcels: states expanded</th><th>4 parcels: states expanded</th></tr></thead><tbody>
   <tr><td>no estimate (breadth-first)</td><td>35</td><td>4,385</td></tr>
   <tr><td>number of goal facts still false</td><td>30</td><td>2,838</td></tr>
   <tr><td>delete relaxation, added up</td><td><b>12</b></td><td><b>33</b></td></tr>
  </tbody></table></div>
  <p>All three found the best plans here, 7 and 15 actions, but the relaxed estimate looked at 33 states instead of 4,385. Estimates like this are why modern planners handle problems with millions of states in seconds.</p>
  {quizbox("q3")}'''))

S.append(dict(id="htn", toc="Task networks", h2="Planning top-down: hierarchical task networks", body=f'''
  <p>People rarely plan by searching over facts. They split a job into smaller jobs they already know how to do. A <a href="{G}htn">hierarchical task network</a> (HTN) planner works that way. It is given <b>methods</b>, recipes that break a task into subtasks:</p>
  <div class="ex">
   <div><h3>deliver(parcel, place)</h3><p>go to where the parcel is → pick it → go to the place → drop it</p></div>
   <div><h3>go to(place)</h3><p>if already there: nothing · otherwise: fly from here to the place</p></div>
  </div>
  <p>Ask for “deliver med to the clinic, then deliver kit to the school”. The methods unfold into exactly the seven actions of the stepper, with almost no search, because the recipes already contain the know-how. The price: someone must write good methods, and the planner can only find plans the recipes allow.</p>
  <p>Industrial and game planners often use HTNs for this reason: they are fast and predictable, and an engineer can read why each step is there. The same top-down idea returns in Stage 10, where an LLM agent breaks a goal into steps before acting.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where planners run", body=f'''
  <div class="ex">
   <div><h3>Space missions</h3><p>NASA’s Remote Agent planned and ran a spacecraft, Deep Space 1, on its own in 1999. Rover and satellite operations planning still uses planners.</p></div>
   <div><h3>Logistics and factories</h3><p>Moving parcels, containers and parts between machines is this lesson’s problem with thousands of objects.</p></div>
   <div><h3>Game characters</h3><p>The shooter F.E.A.R. (2005) gave enemies a STRIPS-style planner, so they found their own ways to cover and flank; many games since use the same approach.</p></div>
   <div><h3>Robots</h3><p>A robot task planner chooses the steps (open the door, pick the cup); the motion planner of Stage 8 decides how each step moves.</p></div>
   <div><h3>AI agents</h3><p>An agent that calls tools is choosing actions with preconditions and effects. Writing tools that way lets a classical planner check, or even make, the agent’s plan (Stage 10).</p></div>
  </div>'''))

S.append(dict(id="regress", toc="Planning backwards", num=False, fold=True, h2="Planning backwards from the goal", body='''
  <p>Instead of starting from the start state, a <b>regression</b> planner starts from the goal and asks which action could make a goal fact true. “at kit school” can be made by “drop kit at school”, so the subgoal becomes that action’s needs: drone-at school and holding kit, plus the other goal facts. It continues until every remaining fact is true at the start.</p>
  <p>Regression only looks at actions that are relevant to the goal, which helps when there are thousands of actions but few matter, for example a big warehouse where the goal mentions two parcels. Partial-order planners go further and leave the order of independent steps open until the end.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · facts, then actions in STRIPS", ["facts", "strips"]),
         ("Plan it", "Sections 3–5 · planning as search, PDDL, the lab", ["search", "pddl", "lab"]),
         ("Plan faster", "Sections 6–7 · relaxed heuristics, task networks", ["heuristic", "htn"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["The drone holds the med at the depot. Why can it not pick up the kit?", ["The kit is waiting at the school", "Picking needs “empty”, now gone", "Only one action is allowed per place", "The kit is too heavy for the drone"], 1, "“pick” needs the fact “empty”, which picking the med removed: the one-parcel rule falls out of the facts.",
   ["The kit is at the depot.", None, "There is no such rule.", "Weight is not part of the model."]],
  ["Which facts does “drop med at clinic” add?", ["holding med, still on the hook", "drone-at clinic", "at med clinic, empty", "at med depot, where it started"], 2, "Dropping puts the parcel at the place and frees the hook.",
   ["That one is removed.", "That must already be true (a need).", None, "The med is dropped where the drone is."]],
 ],
 "q2": [
  ["In PDDL, the domain file holds…", ["the objects and start facts", "the types, predicates, actions", "the plan the planner found", "the goal, and nothing else"], 1, "The domain holds the kinds of things, the predicates and the actions, and is reusable; the problem file names the objects, start and goal.",
   ["That is the problem file.", None, "The planner produces the plan.", "The goal is in the problem file."]],
  ["Breadth-first search returned a 7-action plan after expanding 35 states. Why expand so many for a short plan?", ["To prove no shorter plan exists", "It ran out of memory on the way", "PDDL requires every state be seen", "It expands every state twice"], 0, "It must look at everything up to depth 6 first.",
   [None, "45 states fit easily.", "PDDL does not choose the search.", "Each state is expanded once."]],
 ],
 "q3": [
  ["The delete relaxation estimates cost by pretending that…", ["every action costs nothing", "actions never remove facts", "the goal is already true at the start", "the drone can carry every parcel"], 1, "Actions only add facts and never remove them, so nothing is ever undone and the easier problem is quick to solve.",
   ["Each action still costs 1.", None, "Then the estimate would be 0.", "That is a consequence for “holding”, not the definition."]],
  ["With four parcels, the relaxed estimate expanded 33 states, breadth-first 4,385. What did it give up?", ["Nothing at all", "The shortest-plan promise", "The ability to find any plan", "The PDDL files it started from"], 1, "Adding up relaxed costs can overestimate; here the plan was still the best, but that is no longer promised.",
   ["The sum is not always below the truth.", None, "It still finds plans.", "The files are unchanged."]],
 ],
 "final": [
  ["In classical planning, a state is…", ["a set of true facts", "a single number", "a probability distribution", "a picture of the world"], 0, "Anything not listed is false.",
   [None, "States are lists of facts, not single numbers.", "Classical planning has no uncertainty.", "Facts, not pixels."]],
  ["A STRIPS action is described by…", ["its cost, and nothing else", "needs, facts added, facts removed", "the plan that happens to use it", "a probability table over results"], 1, "Its preconditions, the facts it adds and the facts it removes: three lists are enough to apply it to any state.",
   ["Cost alone cannot say what it does.", None, "Actions exist before any plan.", "That would be uncertain planning."]],
  ["An action may be applied in a state when…", ["its add list is still false", "all its preconditions hold", "the goal is already true", "it was used once before"], 1, "Needs first; then remove and add.",
   ["Add facts may already be true.", None, "The goal is irrelevant to applicability.", "History does not matter."]],
  ["The goal in planning usually…", ["lists every fact of the final state", "lists only the facts that must hold", "is the same as the start state", "is a fixed number of steps"], 1, "It ignores the rest, so many final states can satisfy it.",
   ["The rest can be anything.", None, "The start is given separately.", "Plan length is what we minimise, not the goal."]],
  ["Why are domain and problem kept in separate PDDL files?", ["Planners cannot read one file", "The same domain serves many problems", "It makes plans shorter", "It hides the goal"], 1, "Write the actions once; change only objects, start and goal.",
   ["They can, but reuse is the point.", None, "File layout does not change plans.", "The goal is in the problem file."]],
  ["The delete relaxation estimate at the start was 6, the true cost 7. This estimate…", ["is always exactly right", "can overestimate, though not here", "always overestimates the cost", "counts the states, not the actions"], 1, "It was below the truth here, but adding up costs can overestimate, because shared steps can be counted twice.",
   ["It is an estimate of an easier problem.", None, "Here it was lower.", "It counts actions, not states."]],
  ["A hierarchical task network planner…", ["searches over pixels of a map", "splits tasks with given recipes", "learns from rewards over time", "needs no knowledge at all"], 1, "It breaks tasks into subtasks using given methods: recipes like deliver → go, pick, go, drop.",
   ["It plans over tasks.", None, "That is reinforcement learning, Stage 7.", "Its methods are the knowledge."]],
  ["An AI agent’s tool “send_report” needs a finished report and adds “report sent”. This is…", ["a STRIPS-style action", "a constraint on its values", "a heuristic for the agent", "a quiz for the planner"], 0, "It has a precondition and an effect; describing tools this way lets a planner check the agent’s plan.",
   [None, "A constraint limits values; this changes the state.", "A heuristic estimates cost.", "It is an action."]],
 ],
}

CORE = open(os.path.join(os.path.dirname(__file__), "plan_core.js")).read()
JS_STEP = r'''
const PLAN=['start','pick med depot','fly depot clinic','drop med clinic','fly clinic depot','pick kit depot','fly depot school','drop kit school'];
const A0=plGround(['depot','clinic','school'],['med','kit']);
const ST=[new Set(['drone-at depot','at med depot','at kit depot','empty'])];
for(let i=1;i<PLAN.length;i++)ST.push(plApply(ST[i-1],A0.find(a=>a[0]===PLAN[i])));
const SS=PLAN.map((p,i)=>i===0?['Start','The drone, the med and the kit are at the depot.','4 facts true']:[`${i}. ${p}`,'Needs met, so apply it.',i===7?'<mark>goal reached: at med clinic · at kit school</mark>':`${ST[i].size} facts true`]);
function draw(st){const cur=ST[st],prev=st?ST[st-1]:cur,all=[...new Set([...prev,...cur])].sort();let h='';
 all.forEach((f,i)=>{const y=24+i*28,added=st&&!prev.has(f),gone=!cur.has(f),goal=f==='at med clinic'||f==='at kit school';
  h+=`<rect x="20" y="${y-17}" width="400" height="24" rx="6" style="fill:${added?'var(--hot)':'var(--bg2)'};opacity:${added?0.18:gone?0.4:1}"/>`;
  h+=`<text x="34" y="${y}" style="font:600 14px var(--f-mono);fill:${gone?'var(--mute)':'var(--ink)'};${gone?'text-decoration:line-through':''}">${f}${goal&&!gone?'  ★ goal':''}</text>`;
  if(added)h+=`<text x="410" y="${y}" text-anchor="end" style="font:700 12px var(--f-body);fill:var(--hot)">added</text>`;
  if(gone)h+=`<text x="410" y="${y}" text-anchor="end" style="font:700 12px var(--f-body);fill:var(--mute)">removed</text>`});
 return h}
AM.stepper('plsteps',{steps:SS,draw});
'''
JS_STEP = CORE + JS_STEP
JS_LAB = CORE + r'''
const $=id=>document.getElementById(id),A=plGround(['depot','clinic','school'],['med','kit']),GOAL=['at med clinic','at kit school'];
const S0=new Set(['drone-at depot','at med depot','at kit depot','empty']);let hist=[S0],done=[],note='',plan='';
function draw(){const s=hist[hist.length-1],ok=GOAL.every(f=>s.has(f));
 $('plstate').innerHTML=`<div><span>True facts now</span><b class="num">${[...s].sort().join(' · ')}</b></div>`;
 const app=A.filter(a=>a[1].every(f=>s.has(f)));
 $('placts').innerHTML=app.map(a=>`<button data-a="${a[0]}">${a[0]}</button>`).join('');
 $('placts').querySelectorAll('button').forEach(b=>b.onclick=()=>{hist.push(plApply(s,A.find(a=>a[0]===b.dataset.a)));done.push(b.dataset.a);note='';plan='';draw()});
 $('plres').innerHTML=`<div><span>Your plan so far</span><b class="big">${done.length}</b></div><div><span>Goal</span><b class="num">${ok?'reached':'not yet'}</b></div>`+(note?`<div><span>Planner</span><b class="num">${note}</b></div>`:'');
 $('plplan').textContent=plan||(done.length?'Your steps: '+done.join(' → '):'');
}
$('plsolve').onclick=()=>{const r=plBFS(hist[hist.length-1],GOAL,A);if(!r.plan){note='no plan';plan=''}else if(!r.plan.length){note='already at the goal';plan=''}else{note=`${r.plan.length} more actions, ${r.exp} states expanded`;plan='Planner from here: '+r.plan.join(' → ')}draw()};
$('plundo').onclick=()=>{if(hist.length>1){hist.pop();done.pop();note='';plan='';draw()}};
$('plreset').onclick=()=>{hist=[S0];done=[];note='';plan='';draw()};
draw();
'''

LESSON = dict(
    num=17, slug="17-classical-planning", stage=3, stage_name="Search and classical planning", concept="pddl",
    title="Classical planning with STRIPS and PDDL", short="Classical planning",
    lede="Tell a planner what each action needs and what it changes, and it works out the order by itself. You will describe a delivery drone in facts and actions, let search find the plan, write it in the standard PDDL language, speed it up with a relaxed estimate, and see planning top-down with task networks.",
    minutes=50, needs="needs Lessons 15 and 16",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB],
    notebook="lesson-17-classical-planning.ipynb",
    nb_intro="Now type it yourself. The notebook grounds the delivery domain into 18 actions, counts the 45 states, finds the 7-action plan, compares three heuristics on a bigger job, writes the two PDDL files, and runs a small task-network planner.",
    keyterms=[("classical-planning", "classical planning"), ("strips", "STRIPS"), ("pddl", "PDDL"), ("delete-relaxation", "delete relaxation"), ("htn", "hierarchical task network")],
    prev=("Lesson 16 · Constraint satisfaction", "Variables, domains, rules and propagation.", "../16-constraints/"),
    next=("Lesson 18 · Game search and MCTS", "Planning when an opponent moves too.", "../18-game-search-mcts/"),
    next_text="Next, Lesson 18: game search, where someone else moves between your actions: minimax, alpha-beta pruning and Monte Carlo tree search.",
    read='<a href="../../sources/#src-poole">Poole &amp; Mackworth</a>, chapter 6, sections 6.1 to 6.3 (representing states, actions and goals; forward planning; regression planning), and 6.4 (planning as a CSP) to see Lesson 16 return. Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Facts, STRIPS actions, planning as search, PDDL, the delete relaxation and task networks on one page. Prints on one sheet.",
    key_aria="the next state is the current state minus the removed facts plus the added facts",
    key=[(None, "s′", "Next state", "after the action"), ("=", "(s − del)", "Remove", "facts it deletes"), ("∪", "add", "Add", "facts it adds")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>In <a href="../../../glossary/#classical-planning">classical planning</a> a state is a set of true facts. A <a href="../../../glossary/#strips">STRIPS</a> action needs some facts, adds some and removes some. A planner searches for actions that make every goal fact true. <a href="../../../glossary/#pddl">PDDL</a> writes it down for any planner.</p>'),
     dict(h="Delivery drone", body='<table><tr><td>Actions</td><td>fly, pick, drop → 18 concrete</td></tr><tr><td>States</td><td class="eq">45 reachable</td></tr><tr><td>Best plan</td><td class="eq">7 actions</td></tr><tr><td>Relaxed estimate</td><td class="eq">6 at the start</td></tr></table>'),
     dict(h="States expanded", body='<table><tr><td></td><td>2 parcels</td><td>4 parcels</td></tr><tr><td>breadth-first</td><td class="eq">35</td><td class="eq">4,385</td></tr><tr><td>goal count</td><td class="eq">30</td><td class="eq">2,838</td></tr><tr><td>delete relaxation</td><td class="eq">12</td><td class="eq">33</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>A precondition is what must be true to act: you must be at the shelf to pick from it.</li><li>The <a href="../../../glossary/#delete-relaxation">delete relaxation</a> is a world where nothing is ever used up.</li><li>An <a href="../../../glossary/#htn">HTN</a> is a recipe book of how to do tasks.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Untyped PDDL can ground nonsense like fly(med, kit): use types.</li><li>Adding up relaxed costs can overestimate.</li><li>HTNs find only the plans their methods allow.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>applicable = [a for a in actions if a.needs &lt;= state]\nnext_state = (state - a.removes) | a.adds\ngoal_reached = goal &lt;= state          # every goal fact is true</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: facts and actions, planning as search, "
          "three heuristics on a bigger job, the PDDL files and a small task-network planner. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Facts and actions\n\nEvery concrete action is (name, needs, adds, removes). The drone carries one parcel at a time."),
 ("code", "import itertools, heapq\nfrom collections import deque\n\ndef ground(places, parcels):\n    acts = []\n    for a, b in itertools.permutations(places, 2):\n        acts.append((f\"fly {a} {b}\", {f\"drone-at {a}\"}, {f\"drone-at {b}\"}, {f\"drone-at {a}\"}))\n    for p in parcels:\n        for l in places:\n            acts.append((f\"pick {p} {l}\", {f\"drone-at {l}\", f\"at {p} {l}\", \"empty\"}, {f\"holding {p}\"}, {f\"at {p} {l}\", \"empty\"}))\n            acts.append((f\"drop {p} {l}\", {f\"drone-at {l}\", f\"holding {p}\"}, {f\"at {p} {l}\", \"empty\"}, {f\"holding {p}\"}))\n    return acts\n\nPLACES, PARCELS = [\"depot\", \"clinic\", \"school\"], [\"med\", \"kit\"]\nACTS = ground(PLACES, PARCELS)\nSTART = frozenset({\"drone-at depot\", \"at med depot\", \"at kit depot\", \"empty\"})\nGOAL = {\"at med clinic\", \"at kit school\"}\napply = lambda s, a: frozenset((s - a[3]) | a[2])\n\nprint(len(ACTS), \"concrete actions\")\nprint(\"allowed at the start:\", [a[0] for a in ACTS if a[1] <= START])\ns = apply(START, next(a for a in ACTS if a[0] == \"pick med depot\"))\nprint(\"after pick med depot:\", sorted(s))\nprint(\"allowed now:\", [a[0] for a in ACTS if a[1] <= s])\n\nseen = {START}; q = deque([START])\nwhile q:\n    s = q.popleft()\n    for a in ACTS:\n        if a[1] <= s and apply(s, a) not in seen:\n            seen.add(apply(s, a)); q.append(apply(s, a))\nprint(len(seen), \"reachable states\")"),
 ("md", "## 2. Planning is search\n\nA* over states of facts. With no estimate (h = 0) it is breadth-first, because every action costs 1."),
 ("code", "def plan(start, goal, acts, h=lambda s: 0):\n    tie = itertools.count(); pq = [(h(start), next(tie), 0, start)]\n    par, best, done = {start: None}, {start: 0}, set()\n    while pq:\n        f, _, g, s = heapq.heappop(pq)\n        if s in done: continue\n        done.add(s)\n        if goal <= s:\n            steps = []\n            while par[s]: steps.insert(0, par[s][1]); s = par[s][0]\n            return steps, len(done)\n        for a in acts:\n            if a[1] <= s:\n                t = apply(s, a)\n                if t not in best or g + 1 < best[t]:\n                    best[t] = g + 1; par[t] = (s, a[0]); heapq.heappush(pq, (g + 1 + h(t), next(tie), g + 1, t))\n    return None, len(done)\n\nsteps, expanded = plan(START, GOAL, ACTS)\nfor i, a in enumerate(steps, 1):\n    print(f\"{i}. {a}\")\nprint(\"states expanded:\", expanded)"),
 ("md", "## 3. Three heuristics, on a small and a bigger job\n\nGoal count: how many goal facts are still false. Delete relaxation, added up: pretend nothing is ever removed, give each fact the cost of the cheapest way to make it, and add the goal facts’ costs."),
 ("code", "def goal_count(goal):\n    return lambda s: len(goal - s)\n\ndef relaxed_add(goal, acts):\n    def h(s):\n        cost = {f: 0 for f in s}; changed = True\n        while changed:\n            changed = False\n            for name, needs, adds, removes in acts:          # removes are ignored: the relaxation\n                if all(n in cost for n in needs):\n                    c = 1 + sum(cost[n] for n in needs)\n                    for f in adds:\n                        if f not in cost or c < cost[f]:\n                            cost[f] = c; changed = True\n        return sum(cost.get(g, 10 ** 6) for g in goal)\n    return h\n\nprint(\"relaxed estimate at the start:\", relaxed_add(GOAL, ACTS)(START))\nP2, K2 = [\"depot\", \"clinic\", \"school\", \"farm\", \"market\"], [\"med\", \"kit\", \"food\", \"parts\"]\nA2 = ground(P2, K2)\nS2 = frozenset({\"drone-at depot\", \"empty\"} | {f\"at {k} depot\" for k in K2})\nG2 = {\"at med clinic\", \"at kit school\", \"at food farm\", \"at parts market\"}\nfor job, (s0, g0, acts) in {\"2 parcels\": (START, GOAL, ACTS), \"4 parcels\": (S2, G2, A2)}.items():\n    for name, h in [(\"breadth-first\", lambda s: 0), (\"goal count\", goal_count(g0)), (\"delete relaxation\", relaxed_add(g0, acts))]:\n        steps, expanded = plan(s0, g0, acts, h)\n        print(f\"{job} | {name:<18} plan {len(steps):>2} actions | {expanded:>5,} states expanded\")"),
 ("md", "## 4. The PDDL files\n\nWrite the domain and problem as files. An open planner such as Fast Downward reads them offline and prints a plan (install it separately if you want to try; this notebook does not need it)."),
 ("code", "DOMAIN = \"\"\"" + DOMAIN + "\"\"\"\nPROBLEM = \"\"\"" + PROBLEM + "\"\"\"\nopen(\"delivery-domain.pddl\", \"w\").write(DOMAIN)\nopen(\"delivery-problem.pddl\", \"w\").write(PROBLEM)\nprint(PROBLEM)\nprint(\"\\nwrote delivery-domain.pddl and delivery-problem.pddl\")"),
 ("md", "## 5. A small task-network planner\n\nMethods break tasks into subtasks until only real actions are left. The planner tracks where the drone and the parcels are as it goes."),
 ("code", "def go_to(world, place):\n    here = world[\"drone\"]\n    return [] if here == place else [(\"fly\", here, place)]\n\ndef deliver(world, parcel, place):\n    return [(\"go_to\", world[parcel]), (\"pick\", parcel), (\"go_to\", place), (\"drop\", parcel)]\n\nMETHODS = {\"go_to\": go_to, \"deliver\": deliver}\n\ndef run_action(world, act):\n    kind = act[0]\n    if kind == \"fly\":\n        world[\"drone\"] = act[2]; return f\"fly {act[1]} {act[2]}\"\n    if kind == \"pick\":\n        world[act[1]] = \"drone\"; return f\"pick {act[1]} {world['drone']}\"\n    if kind == \"drop\":\n        world[act[1]] = world[\"drone\"]; return f\"drop {act[1]} {world['drone']}\"\n\ndef htn(world, tasks, depth=0):\n    out = []\n    for t in tasks:\n        if t[0] in METHODS:\n            sub = METHODS[t[0]](world, *t[1:])\n            print(\"  \" * depth + f\"{t[0]}{t[1:]} -> {[s[0] for s in sub] or 'nothing to do'}\")\n            out += htn(world, sub, depth + 1)\n        else:\n            out.append(run_action(world, t))\n    return out\n\nworld = {\"drone\": \"depot\", \"med\": \"depot\", \"kit\": \"depot\"}\nsteps = htn(world, [(\"deliver\", \"med\", \"clinic\"), (\"deliver\", \"kit\", \"school\")])\nprint(\"\\nplan:\", \" -> \".join(steps), f\"({len(steps)} actions)\")"),
 ("md", "## Try changing this\n\n- Let the drone carry two parcels: replace “empty” with two hook facts. How long is the best plan now, and how many states are there?\n- Put the kit at the clinic at the start. Does the HTN planner still give the best plan? Does A*?\n- Add a battery: flying needs “charged” and removes it, and a new action “charge” at the depot adds it. How does the plan change?"),
]

F = "../lessons/17-classical-planning/"
TERMS = [
 dict(id="classical-planning", name="Classical planning", also="automated planning, AI planning", defn="Finding a sequence of actions that turns a start state into one where all goal facts are true, in a world that is fully known and changes only by the agent’s actions.",
      phys="A drone working out pick, fly, drop, fly back, pick, fly, drop to deliver two parcels.", first=(F + "#search", "Lesson 17 · 3 Planning is search"), rel=["strips", "pddl", "state-space"]),
 dict(id="strips", name="STRIPS", also="precondition–add–delete actions", defn="A way of writing actions by their preconditions (facts that must be true), add list (facts made true) and delete list (facts made false). Named after the 1971 Stanford Research Institute Problem Solver.",
      phys="“pick med at depot” needs the drone at the depot, the med there and an empty hook; it adds “holding med” and removes the other two.", first=(F + "#strips", "Lesson 17 · 2 Actions in STRIPS"), rel=["classical-planning", "pddl"]),
 dict(id="pddl", name="PDDL", also="Planning Domain Definition Language", defn="The standard text language for planning problems: a domain file with types, predicates and actions, and a problem file with objects, start facts and goal.",
      phys="Two short files that any open planner can read offline to plan the drone’s deliveries.", first=(F + "#pddl", "Lesson 17 · 4 PDDL"), rel=["strips", "classical-planning"]),
 dict(id="delete-relaxation", name="Delete relaxation", also="ignoring delete lists, h_add, h_max", defn="An easier version of a planning problem in which actions only add facts and never remove them. Costs computed in it give fast heuristics for planners.",
      phys="A drone that stays “at the depot” after flying away: the estimate of 6 actions for a job that needs 7.", first=(F + "#heuristic", "Lesson 17 · 6 Planning heuristics"), rel=["relaxed-problem", "heuristic", "classical-planning"]),
 dict(id="htn", name="Hierarchical task network", also="HTN planning", defn="Planning by breaking tasks into subtasks with given methods (recipes) until only primitive actions remain.",
      phys="deliver(med, clinic) becomes go to the med, pick it, go to the clinic, drop it.", first=(F + "#htn", "Lesson 17 · 7 Task networks"), rel=["classical-planning", "strips"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l17_yt.py"))
