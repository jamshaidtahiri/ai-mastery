"""Lesson 16 · Constraint satisfaction. Every number recomputed in the notebook; the JS solver was checked against Python on 450 random graphs.
Seven drones A to G, channels 1 to 3, neighbours that interfere must differ.
Edges: A-D A-F B-C B-D B-G C-F C-G D-E D-F D-G E-G F-G (12). 3^7 = 2,187 assignments, 6 valid.
Plain backtracking (order A..G, values 1, 2, 3): 95 values tried, 27 undone. Forward checking: 23, 16. Forward checking + fewest channels left first: 7, 0.
Propagation with A = 1 and E = 2 alone gives A1 B2 C3 D3 E2 F2 G1.
Sudoku: 36 clues solved by propagation alone; 24 clues needs 38 guesses."""
import sys, os, math, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
ORDER = "ADEGBCF"   # circle order with only two crossing links
POS = {v: (round(220 + 100 * math.cos(-math.pi / 2 + 2 * math.pi * i / 7)), round(130 + 100 * math.sin(-math.pi / 2 + 2 * math.pi * i / 7))) for i, v in enumerate(ORDER)}
EDGES = [("A", "D"), ("A", "F"), ("B", "C"), ("B", "D"), ("B", "G"), ("C", "F"), ("C", "G"), ("D", "E"), ("D", "F"), ("D", "G"), ("E", "G"), ("F", "G")]


def graph_svg():
    h = [f'<line x1="{POS[a][0]}" y1="{POS[a][1]}" x2="{POS[b][0]}" y2="{POS[b][1]}" style="stroke:var(--line);stroke-width:2.5"/>' for a, b in EDGES]
    for k, (x, y) in POS.items():
        h.append(f'<circle cx="{x}" cy="{y}" r="18" style="fill:var(--bg2);stroke:var(--ink);stroke-width:1.5"/><text x="{x}" y="{y + 5}" text-anchor="middle" style="font:700 14px var(--f-body);fill:var(--ink)">{k}</text>')
    return "".join(h)


S = []
S.append(dict(id="csp", toc="Variables and rules", h2="A puzzle made of choices and rules", body=f'''
  <p>Seven survey drones, A to G, each need a radio channel, and there are three channels: 1, 2 and 3. Drones that fly close together interfere if they share a channel. The lines below join the pairs that fly close together.</p>
  <svg class="fig2" viewBox="0 0 440 260" role="img" aria-label="Seven drones with twelve links: A–D, A–F, B–C, B–D, B–G, C–F, C–G, D–E, D–F, D–G, E–G, F–G" style="max-width:460px">{graph_svg()}</svg>
  <p>This is a <a href="{G}constraint-satisfaction">constraint satisfaction problem</a> (CSP), written in three parts:</p>
  <div class="ex">
   <div><h3>Variables</h3><p>The things to decide: the channel of each drone, A to G.</p></div>
   <div><h3>Domains</h3><p>The values each variable may take: {{1, 2, 3}} for every drone.</p></div>
   <div><h3>Constraints</h3><p>Rules on the values: for every line, the two drones get different channels. Twelve rules.</p></div>
  </div>
  <p>Unlike Lessons 14 and 15, the path does not matter here, only the final answer. You could list every assignment: 3 choices for 7 drones is 3<sup>7</sup> = <b>2,187</b>, and only <b>6</b> of them break no rule. Checking all of them is fine for 7 drones, but 30 drones would mean 3<sup>30</sup>, about 200 trillion. A smarter search rules out whole groups of bad assignments at once.</p>
  {quizbox("q1")}'''))

S.append(dict(id="backtrack", toc="Backtracking", h2="Backtracking: choose, check, undo", body=f'''
  <p><a href="{G}backtracking">Backtracking</a> is depth-first search (Lesson 14) where a state is a partial assignment. Give the drones channels one at a time, A first. Try channel 1, then 2, then 3. Before keeping a value, check it against the neighbours already given a channel. If no value fits, undo the last choice and try that drone’s next value.</p>
  <h3>The first few moves</h3>
  <ol class="work">
   <li>A = 1. B = 1 (B is not linked to A). C = 1 clashes with B, C = 2 fits.</li>
   <li>D: 1 clashes with A and B, 2 fits. E: 1 fits.</li>
   <li>F: 1 clashes with A, 2 with C and D, 3 fits. G: 1 clashes with B, 2 with C, 3 with F.</li>
   <li>G has no channel left. Go back to F: it has no other channel either, so go back to E, try its next channel, and carry on.</li>
  </ol>
  <p>The mistake was made early. With A = 1, B = 1 and C = 2, drone G can only take 3 (its links to B and C), and drone F can also only take 3 (its links to A and C), but F and G are linked.</p>
  <p>Plain backtracking only finds this out at G, and then undoes the most recent choices first, so it takes many tries to get back to B. In total it tries <b>95</b> values and undoes <b>27</b> choices before it finds A1, B2, C3, D3, E2, F2, G1.</p>'''))

STEP = stepper_html("fcsteps", "Worked example: forward checking, fewest channels first",
    "Under each drone: the channels it could still take. Each step picks the drone with the fewest left, gives it the first one, and crosses that channel off its neighbours. Press Play, or use Back and Next.",
    "Step-through of forward checking on the seven drones", "0 0 440 270")
S.append(dict(id="forward", toc="Look ahead", h2="Look ahead: forward checking and fewest choices first", body=f'''
  <p>Two cheap ideas fix most of that waste.</p>
  <div class="ex">
   <div><h3><a href="{G}forward-checking">Forward checking</a></h3><p>When a drone gets a channel, cross that channel off each neighbour’s list at once. If any list becomes empty, the choice is already a dead end: undo it now, not seven moves later.</p></div>
   <div><h3>Fewest choices first</h3><p>Choose next the drone with the fewest channels left (the “minimum remaining values” rule). A drone with one choice left must take it; doing it first exposes trouble early.</p></div>
  </div>
  {STEP}
  <div class="scroll-x"><table class="wtab" style="max-width:520px"><thead><tr><th>method</th><th>values tried</th><th>choices undone</th></tr></thead><tbody>
   <tr><td>plain backtracking, A to G</td><td>95</td><td>27</td></tr>
   <tr><td>+ forward checking</td><td>23</td><td>16</td></tr>
   <tr><td>+ fewest choices first</td><td><b>7</b></td><td><b>0</b></td></tr>
  </tbody></table></div>
  <p>With both ideas, every value is right first time on this problem. That is not luck: after A = 1, drones D and F each have only two channels left, and after D = 2, drone F has only one. The rule follows the squeeze.</p>
  {quizbox("q2")}'''))

S.append(dict(id="propagate", toc="Propagation", h2="Propagation: let the rules do the work", body=f'''
  <p>Sometimes no search is needed at all. Suppose two facts are fixed: drone A has an old radio that only does channel 1, and drone E must use channel 2. Follow the rules outwards:</p>
  <ol class="work">
   <li>D is linked to A (1) and E (2), so <b>D = 3</b>.</li>
   <li>F is linked to A (1) and D (3), so <b>F = 2</b>.</li>
   <li>G is linked to D (3), E (2) and F (2), so <b>G = 1</b>.</li>
   <li>B is linked to D (3) and G (1), so <b>B = 2</b>.</li>
   <li>C is linked to B (2), F (2) and G (1), so <b>C = 3</b>.</li>
  </ol>
  <p>Every drone is decided, and not a single guess was made. Each step removed values that had no partner left on the other side of a rule. A link X–Y is <a href="{G}arc-consistency">arc consistent</a> when every value still in X’s list has at least one value in Y’s list that works with it. The algorithm <b>AC-3</b> keeps a to-do list of links, removes unsupported values, and re-checks the links of any drone whose list shrank, until nothing changes.</p>
  <div class="eq">keep x in X’s list only if some y in Y’s list satisfies the rule between X and Y</div>
  <p>Real solvers mix the two: propagate as far as possible, guess one value (fewest choices first), propagate again, and undo if a list empties. Sudoku shows it well. In the notebook, a puzzle with 36 given digits is solved by propagation alone, while one with 24 given digits needs 38 guesses on top.</p>'''))

S.append(dict(id="lab", toc="The channel lab", h2="Try it: give the drones channels", body=f'''
  <p>Tap a drone to cycle its channel: none, 1, 2, 3. After every change the lab propagates the rules: under each free drone you see the channels it could still take. A red line is two linked drones on the same channel. When a drone has nothing left, that partial assignment cannot be finished.</p>
  <div class="lab2">
   <svg id="cl" class="fig2" viewBox="0 0 440 270" role="img" aria-label="Seven linked drones; each shows its channel or the channels it could still take"></svg>
   <div>
    <div class="res" id="clres" aria-live="polite"></div>
    <div class="btns"><button id="clfin" class="pri">Finish with search</button><button id="clclr">Clear all</button></div>
    <p class="small">Try A = 1 and E = 2 first, and watch propagation fill in the rest. Then try A = 1 and G = 1: allowed by A and G alone, since they are not linked.</p>
   </div>
  </div>
  {quizbox("q3")}'''))

S.append(dict(id="meaning", toc="Real world", h2="Where constraint solvers work every day", body=f'''
  <div class="ex">
   <div><h3>Radio frequencies</h3><p>Assigning frequencies to transmitters, cells or radios so that neighbours do not interfere is this lesson’s problem at the scale of a whole network.</p></div>
   <div><h3>Timetables and rosters</h3><p>Exams with shared students in different slots, nurses’ shifts with rest rules, classes in rooms that fit them.</p></div>
   <div><h3>Configuration</h3><p>Which parts can go together in a machine, a car or a software install: package managers resolve version rules with the same search.</p></div>
   <div><h3>Layout</h3><p>Placing parts on a circuit board or boxes in a container, without overlaps and within limits.</p></div>
   <div><h3>Planning</h3><p>Lesson 17 can turn a planning problem into a CSP: one variable per fact per time step. Open solvers such as OR-Tools CP-SAT run offline on a laptop.</p></div>
  </div>'''))

S.append(dict(id="local", toc="Local search", num=False, fold=True, h2="Local search: start anywhere, repair conflicts", body='''
  <p>For huge problems, give every variable a value at random, then repeat: pick a variable that breaks a rule and change it to the value that breaks the fewest rules.</p>
  <p>This <b>min-conflicts</b> method keeps no search tree at all, so it uses almost no memory, and it often solves very large scheduling problems in a few hundred repairs. It cannot prove that no solution exists, which backtracking can: if every channel list empties at the top level, the problem has no answer.</p>
  <p>The notebook runs min-conflicts on the seven drones from five random starts: four finish within 14 repairs and one goes round in circles, which is why real versions restart from a fresh random plan or add a little randomness.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · variables, domains, rules, then backtracking", ["csp", "backtrack"]),
         ("Smarter search", "Sections 3–4 · forward checking and propagation", ["forward", "propagate"]),
         ("Try it", "Section 5 · the channel lab", ["lab"]),
         ("Use it and prove it", "Section 6, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In the drone problem, the domain of drone C is…", ["the drones linked to C in the graph", "the channels C could use", "the rule that C must differ from B", "the channel C ends up with"], 1, "A domain is the set of values a variable may take: here {1, 2, 3}.",
   ["Those are C’s neighbours in the constraint graph.", None, "That is a constraint.", "The answer is one value from the domain."]],
  ["Three channels and seven drones give how many assignments to check by brute force?", ["21", "343", "2,187", "5,040"], 2, "3 × 3 × … seven times: 3⁷ = 2,187.",
   ["That is 3 × 7.", "That is 7³.", None, "That is 7!, the number of orderings."]],
 ],
 "q2": [
  ["Forward checking helps because it…", ["tries every value of every drone", "spots a dead end at once", "orders the values at random", "removes the constraints that clash"], 1, "It spots a dead end as soon as a neighbour’s list is empty: at the choice that caused it, not several moves later.",
   ["That is brute force.", None, "Order is not the point.", "The rules stay."]],
  ["After A = 1, which drone does “fewest choices first” pick next?", ["B, the next letter after A", "a drone linked to A", "G, which has the most links", "the last drone in the alphabet"], 1, "D and F, linked to A, lost channel 1 and have only two channels left; the first of them, D, goes next.",
   ["B still has all three.", None, "Links are a common tie-breaker, but the rule counts channels left.", "The rule ignores names."]],
 ],
 "q3": [
  ["A = 1 and E = 2 lead to a full answer with no guesses because…", ["the problem has only one solution", "each step forces a neighbour", "the lab quietly cheats here", "E has no links to the others"], 1, "Each step leaves some drone with exactly one channel, which forces its neighbours, until every drone is decided.",
   ["It has six solutions in all.", None, "It is the same rules applied by hand.", "E is linked to D and G."]],
  ["A link X–Y is arc consistent when…", ["X and Y have the same value", "X has more values left than Y", "each X value has a Y value that works", "Y has already been assigned"], 2, "Every value left for X has a value left for Y that works with it; unsupported values are removed until this holds everywhere.",
   ["The rule here says they must differ.", "List sizes do not matter.", None, "Y can still have several values."]],
 ],
 "final": [
  ["A constraint satisfaction problem has…", ["states and a goal path to find", "variables, domains, constraints", "weights and a loss to lower", "a transition and emission table"], 1, "Decide each variable from its domain without breaking a constraint.",
   ["That is a search problem where the path matters, Lesson 14.", None, "That is learning, Stage 2.", "That is an HMM."]],
  ["Backtracking is…", ["breadth-first search over full answers", "depth-first, undoing on failure", "random guessing until it works", "gradient descent on the rules"], 1, "It assigns one variable at a time, dives down one partial assignment and backs up at a dead end.",
   ["It works on partial assignments, depth first.", None, "It is systematic.", "Nothing is differentiated."]],
  ["On the seven drones, forward checking with fewest choices first tried 7 values. Plain backtracking tried…", ["7", "23", "95", "2,187"], 2, "Plain backtracking discovers dead ends late.",
   ["That is the smart version.", "That is forward checking alone.", None, "That is brute force over every assignment."]],
  ["Choosing the variable with the fewest values left first is a good idea because…", ["it goes in alphabetical order", "it fails early, forced choices first", "it uses much less memory", "it never needs to undo a choice"], 1, "Tight variables expose dead ends at once, and forced choices are made first.",
   ["Names do not matter.", None, "Memory is about the same.", "It can still undo on harder problems."]],
  ["AC-3 removes a value from X’s list when…", ["no value of a linked Y fits it", "it is the largest value in the list", "X has more than two values left", "Y has not been assigned yet"], 0, "That value can never be part of a solution.",
   [None, "Size is irrelevant.", "Count is irrelevant.", "It also works with Y unassigned."]],
  ["A Sudoku is a CSP with…", ["81 cells, 1 to 9, all-different groups", "9 variables, one per row, and one rule", "a path from the start to a goal grid", "one variable per digit from 1 to 9"], 0, "81 variables with domains 1 to 9; 27 groups (rows, columns, boxes) must each contain different digits.",
   [None, "Every cell is a variable.", "Only the final grid matters.", "Cells are the variables; digits are the values."]],
  ["Min-conflicts local search…", ["can prove there is no solution", "repairs a full random answer", "is the same as AC-3 underneath", "needs a heuristic h(n) to the goal"], 1, "It starts from a full random assignment and repairs broken rules one at a time; it keeps no search tree, so it scales to huge problems.",
   ["Only systematic search can prove that.", None, "AC-3 removes values; it does not repair.", "It counts broken rules, not distance to a goal."]],
  ["Which of these is naturally a constraint problem?", ["sorting a list of exam marks", "finding the cheapest flight route", "an exam timetable with no clashes", "predicting next term’s exam scores"], 2, "Variables: exam slots. Rules: exams that share students must differ.",
   ["There is a direct algorithm.", "That is a path problem, Lesson 14.", None, "That is regression, Lesson 7."]],
 ],
}

CORE = open(os.path.join(os.path.dirname(__file__), "csp_core.js")).read()
DATA = f"const POS={json.dumps(POS)},CE={json.dumps([list(e) for e in EDGES])},CV=[...'ABCDEFG'];\n"
DRAW = r'''
const CH=['','var(--hot)','var(--acc)','var(--ink)'];
function gdraw(dom,asg,bad,live){let h='';
 for(const[a,b]of CE){const[x1,y1]=POS[a],[x2,y2]=POS[b],r=bad&&bad.has(a+b);h+=`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" style="stroke:${r?'var(--hot)':'var(--line)'};stroke-width:${r?5:2.5}"/>`}
 for(const v of CV){const[x,y]=POS[v],c=asg[v];
  h+=`<circle ${live?`data-v="${v}" tabindex="0"`:''} cx="${x}" cy="${y}" r="18" style="fill:${c?CH[c]:'var(--bg2)'};stroke:var(--ink);stroke-width:1.5;cursor:${live?'pointer':'default'}"><title>drone ${v}</title></circle><text x="${x}" y="${y+5}" text-anchor="middle" style="font:700 14px var(--f-body);fill:${c?'var(--bg)':'var(--ink)'};pointer-events:none">${v}</text>`;
  const left=x<200,lab=c?'ch '+c:(dom[v].length?'{'+dom[v].join(' ')+'}':'none!');
  h+=`<text x="${left?x-26:x+26}" y="${y+5}" text-anchor="${left?'end':'start'}" style="font:700 13px var(--f-mono);fill:${!c&&!dom[v].length?'var(--hot)':c?CH[c]:'var(--mute)'}">${lab}</text>`}
 return h}
'''
JS_STEP = DATA + DRAW + r'''
const SS=[
 ['Start','Every drone could take any channel.','all lists {1 2 3}',{}, {A:'123',B:'123',C:'123',D:'123',E:'123',F:'123',G:'123'}],
 ['A = 1','All lists are equal, so take A. Cross 1 off D and F.','D {2 3} · F {2 3}',{A:1},{A:'1',B:'123',C:'123',D:'23',E:'123',F:'23',G:'123'}],
 ['D = 2','D and F have two left; D comes first. Cross 2 off B, E, F, G.','F has only {3} left',{A:1,D:2},{A:'1',B:'13',C:'123',D:'2',E:'13',F:'3',G:'13'}],
 ['F = 3','F has one choice. Cross 3 off C and G.','G has only {1} left',{A:1,D:2,F:3},{A:'1',B:'13',C:'12',D:'2',E:'13',F:'3',G:'1'}],
 ['G = 1','Forced. Cross 1 off B, C and E.','B {3} · C {2} · E {3}',{A:1,D:2,F:3,G:1},{A:'1',B:'3',C:'2',D:'2',E:'3',F:'3',G:'1'}],
 ['B = 3','Forced.','C {2} · E {3}',{A:1,D:2,F:3,G:1,B:3},{A:'1',B:'3',C:'2',D:'2',E:'3',F:'3',G:'1'}],
 ['C = 2','Forced.','E {3}',{A:1,D:2,F:3,G:1,B:3,C:2},{A:'1',B:'3',C:'2',D:'2',E:'3',F:'3',G:'1'}],
 ['E = 3','Forced. Every drone has a channel; no link shares one.','<mark>7 values tried, none undone</mark>',{A:1,D:2,F:3,G:1,B:3,C:2,E:3},{A:'1',B:'3',C:'2',D:'2',E:'3',F:'3',G:'1'}],
];
function draw(st){const s=SS[st],dom={};for(const v of CV)dom[v]=s[4][v].split('').map(Number);return gdraw(dom,s[3],null,false)}
AM.stepper('fcsteps',{steps:SS.map(s=>[s[0],s[1],s[2]]),draw});
'''
JS_LAB = DATA + CORE + DRAW + r'''
const $=id=>document.getElementById(id);let asg={},note='';
function draw(){
 const bad=new Set();CE.forEach(([a,b])=>{if(asg[a]&&asg[a]===asg[b])bad.add(a+b)});
 const d0={};CV.forEach(v=>d0[v]=asg[v]?[asg[v]]:[1,2,3]);
 const pr=bad.size?{D:d0,dead:null}:cspAC3(CV,CE,d0);
 const shown={};CV.forEach(v=>shown[v]=pr.D[v]);
 $('cl').innerHTML=gdraw(shown,asg,bad,true);
 $('cl').querySelectorAll('circle[data-v]').forEach(el=>{const go=()=>{const v=el.dataset.v;asg[v]=((asg[v]||0)+1)%4;if(!asg[v])delete asg[v];note='';draw()};el.onclick=go;el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}});
 const n=Object.keys(asg).length,forced=CV.filter(v=>!asg[v]&&pr.D[v].length===1).length;
 let st=bad.size?`${bad.size} clash${bad.size>1?'es':''}`:pr.dead?`dead end: drone ${pr.dead} has no channel left`:n===7?'all seven set, no clashes':`${forced} drone${forced===1?'':'s'} forced by propagation`;
 $('clres').innerHTML=`<div><span>Drones set by you</span><b class="big">${n}</b></div><div><span>State</span><b class="num">${st}</b></div>`+(note?`<div><span>Search</span><b class="num">${note}</b></div>`:'');
}
$('clfin').onclick=()=>{const bad=CE.some(([a,b])=>asg[a]&&asg[a]===asg[b]);if(bad){note='fix the clashes first';draw();return}
 const r=cspSolve(CV,CE,[1,2,3],'mrv',asg);if(r.sol){asg=r.sol;note=`finished, ${r.nodes} values tried`}else note=`no way to finish (${r.nodes} values tried)`;draw()};
$('clclr').onclick=()=>{asg={};note='';draw()};
draw();
'''

LESSON = dict(
    num=16, slug="16-constraints", stage=3, stage_name="Search and classical planning", concept="csp",
    title="Constraint satisfaction: propagation and backtracking", short="Constraint satisfaction",
    lede="Seven drones, three radio channels, and neighbours must not share. You will write the puzzle as variables, domains and rules, solve it by choosing and undoing, cut the work from 95 tries to 7 by looking ahead, and watch the rules solve it with no guessing at all.",
    minutes=45, needs="needs Lesson 14",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB],
    notebook="lesson-16-constraints.ipynb",
    nb_intro="Now type it yourself. The notebook counts all 2,187 channel plans, runs plain backtracking, forward checking and fewest-choices-first, propagates A = 1 and E = 2 with AC-3, solves two Sudokus, and repairs random plans with min-conflicts.",
    keyterms=[("constraint-satisfaction", "constraint satisfaction problem"), ("backtracking", "backtracking"), ("forward-checking", "forward checking"), ("arc-consistency", "arc consistency")],
    prev=("Lesson 15 · A* and heuristics", "Searching with a sense of direction.", "../15-a-star/"),
    next=("Lesson 17 · Classical planning", "Actions with preconditions and effects, in PDDL.", "../17-classical-planning/"),
    next_text="Next, Lesson 17: classical planning, where actions are described by what they need and what they change, and a planner searches for the sequence that reaches a goal.",
    read='<a href="../../sources/#src-poole">Poole &amp; Mackworth</a>, chapter 4, sections 4.1 to 4.4 (variables and constraints, solving CSPs by searching, consistency algorithms, domain splitting), and section 4.6 (local search). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Variables, domains and constraints; backtracking, forward checking, fewest-choices-first and arc consistency on one page. Prints on one sheet.",
    key_aria="keep x in the list of X only if some y in the list of Y satisfies the rule between X and Y",
    key=[(None, "x ∈ X", "Keep this value", "of X"), ("only if", "∃ y ∈ Y", "Some partner", "left in Y"), ("with", "rule(x, y)", "Rule holds", "e.g. x ≠ y")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#constraint-satisfaction">CSP</a> asks for a value for every variable, from its domain, that breaks no constraint. <a href="../../../glossary/#backtracking">Backtracking</a> assigns one at a time and undoes on failure; <a href="../../../glossary/#forward-checking">forward checking</a> and <a href="../../../glossary/#arc-consistency">propagation</a> remove impossible values early.</p>'),
     dict(h="Seven drones, three channels", body='<table><tr><td>Brute force</td><td class="eq">3⁷ = 2,187 plans, 6 valid</td></tr><tr><td>Backtracking</td><td class="eq">95 tried, 27 undone</td></tr><tr><td>+ forward checking</td><td class="eq">23 tried, 16 undone</td></tr><tr><td>+ fewest choices first</td><td class="eq">7 tried, 0 undone</td></tr><tr><td>A = 1, E = 2</td><td>propagation alone solves it</td></tr></table>'),
     dict(h="The loop", body='<ol><li>Propagate: remove values with no partner.</li><li>If a list is empty, undo.</li><li>If all are single, done.</li><li>Pick the variable with fewest values; try one.</li></ol>'),
     dict(h="What it means physically", body='<ul><li>A constraint is a law of the situation: interference, a shared student, a part that does not fit.</li><li>Propagation is reasoning; search is guessing. Reason first.</li><li>Sudoku: 81 variables, 27 all-different rules.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Brute force grows as dᵛ: hopeless beyond a few dozen variables.</li><li>Choose tight variables first.</li><li>Local search is fast but cannot prove “no solution”.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def backtrack(assigned, domains):\n    if len(assigned) == len(domains): return assigned\n    v = min((x for x in domains if x not in assigned), key=lambda x: len(domains[x]))\n    for val in domains[v]:\n        new = forward_check(domains, v, val)      # cross val off v\'s neighbours\n        if new and (ans := backtrack({**assigned, v: val}, new)): return ans\n    return None</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: brute force, three kinds of backtracking, "
          "propagation with AC-3, two Sudokus and min-conflicts repair. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The problem, and brute force\n\nSeven drones, channels 1 to 3, and twelve pairs that must differ."),
 ("code", "import itertools, random\nV = list(\"ABCDEFG\")\nE = [(\"A\", \"D\"), (\"A\", \"F\"), (\"B\", \"C\"), (\"B\", \"D\"), (\"B\", \"G\"), (\"C\", \"F\"), (\"C\", \"G\"), (\"D\", \"E\"), (\"D\", \"F\"), (\"D\", \"G\"), (\"E\", \"G\"), (\"F\", \"G\")]\nNB = {v: set() for v in V}\nfor a, b in E:\n    NB[a].add(b); NB[b].add(a)\n\nvalid = [dict(zip(V, vals)) for vals in itertools.product([1, 2, 3], repeat=len(V))\n         if all(vals[V.index(a)] != vals[V.index(b)] for a, b in E)]\nprint(\"plans checked:\", 3 ** len(V), \"| valid:\", len(valid))\nfor p in valid:\n    print(\" \", \" \".join(f\"{v}{p[v]}\" for v in V))"),
 ("md", "## 2. Three kinds of backtracking\n\nCount every value tried and every choice undone."),
 ("code", "def solve(method):\n    stats = {\"tried\": 0, \"undone\": 0}\n    def rec(assigned, domains):\n        if len(assigned) == len(V):\n            return dict(assigned)\n        free = [v for v in V if v not in assigned]\n        var = min(free, key=lambda v: len(domains[v])) if method == \"fewest first\" else free[0]\n        for val in domains[var]:\n            stats[\"tried\"] += 1\n            if method == \"plain\" and any(assigned.get(n) == val for n in NB[var]):\n                continue                                  # clashes with a neighbour already set\n            assigned[var] = val\n            if method == \"plain\":\n                new = domains\n            else:                                         # forward checking: cross val off the free neighbours\n                new = {v: ([x for x in domains[v] if not (v in NB[var] and x == val)] if v not in assigned else domains[v]) for v in V}\n                new[var] = [val]\n                if any(not new[v] for v in V if v not in assigned):\n                    del assigned[var]; stats[\"undone\"] += 1; continue\n            ans = rec(assigned, new)\n            if ans:\n                return ans\n            del assigned[var]; stats[\"undone\"] += 1\n        return None\n    ans = rec({}, {v: [1, 2, 3] for v in V})\n    return ans, stats\n\nfor method in (\"plain\", \"forward checking\", \"fewest first\"):\n    ans, s = solve(method)\n    print(f\"{method:<17} tried {s['tried']:>3} | undone {s['undone']:>2} | answer {' '.join(f'{v}{ans[v]}' for v in V)}\")"),
 ("md", "## 3. Propagation with AC-3\n\nFix A = 1 and E = 2, then remove every value that has no partner across a link, until nothing changes."),
 ("code", "def ac3(domains):\n    D = {v: set(d) for v, d in domains.items()}\n    todo = [(x, y) for x in V for y in NB[x]]\n    while todo:\n        x, y = todo.pop(0)\n        removed = {a for a in D[x] if not any(a != b for b in D[y])}   # the rule here is a != b\n        if removed:\n            D[x] -= removed\n            print(f\"  {x}: remove {sorted(removed)} (no partner in {y}) -> {sorted(D[x])}\")\n            if not D[x]:\n                return None\n            todo += [(z, x) for z in NB[x] if z != y]\n    return D\n\nstart = {v: {1, 2, 3} for v in V}\nstart[\"A\"], start[\"E\"] = {1}, {2}\nD = ac3(start)\nprint(\"result:\", \" \".join(f\"{v}{sorted(D[v])}\" for v in V))"),
 ("md", "## 4. Sudoku: propagation, then search\n\n81 cells, digits 1 to 9, and every row, column and 3 × 3 box all different. `0` is an empty cell. Both puzzles were made from the same finished grid by removing digits, keeping exactly one solution."),
 ("code", "PEERS = {}\nfor r in range(9):\n    for c in range(9):\n        p = {(r, k) for k in range(9)} | {(k, c) for k in range(9)} | {(r // 3 * 3 + i, c // 3 * 3 + j) for i in range(3) for j in range(3)}\n        p.discard((r, c)); PEERS[(r, c)] = p\n\ndef propagate(D):\n    todo = [(x, y) for x in D for y in PEERS[x]]\n    while todo:\n        x, y = todo.pop()\n        if len(D[y]) == 1 and next(iter(D[y])) in D[x]:\n            D[x] = D[x] - D[y]\n            if not D[x]: return False\n            todo += [(z, x) for z in PEERS[x] if z != y]\n    return True\n\ndef sudoku(text):\n    guesses = 0\n    def rec(D):\n        nonlocal guesses\n        if not propagate(D): return None\n        if all(len(s) == 1 for s in D.values()): return D\n        cell = min((x for x in D if len(D[x]) > 1), key=lambda x: (len(D[x]), x))\n        for val in sorted(D[cell]):\n            guesses += 1\n            ans = rec({**{k: set(s) for k, s in D.items()}, cell: {val}})\n            if ans: return ans\n        return None\n    D = {(i // 9, i % 9): ({int(ch)} if ch != \"0\" else set(range(1, 10))) for i, ch in enumerate(text)}\n    return rec(D), guesses\n\nfor name, text in [(\"36 given digits\", \"304000078129060400700040010000024890400000507010750243097000104563000009200070050\"),\n                   (\"24 given digits\", \"050200000009007030086003900600020000400100560000050003007035004060000000201000000\")]:\n    ans, guesses = sudoku(text)\n    print(f\"{name}: solved with {guesses} guesses\")\n    for r in range(9):\n        print(\"  \" + \" \".join(str(next(iter(ans[(r, c)]))) for c in range(9)))"),
 ("md", "## 5. Min-conflicts: repair a random plan\n\nStart with random channels. Repeatedly pick a drone in a clash and give it the channel with the fewest clashes."),
 ("code", "def min_conflicts(seed, max_steps=100):\n    rng = random.Random(seed)\n    plan = {v: rng.choice([1, 2, 3]) for v in V}\n    clashes = lambda v, c: sum(plan[n] == c for n in NB[v])\n    for step in range(max_steps):\n        bad = [v for v in V if clashes(v, plan[v])]\n        if not bad:\n            return plan, step\n        v = rng.choice(bad)\n        best = min(clashes(v, c) for c in (1, 2, 3))\n        plan[v] = rng.choice([c for c in (1, 2, 3) if clashes(v, c) == best])\n    return None, max_steps\n\nfor seed in range(5):\n    plan, steps = min_conflicts(seed)\n    print(f\"start {seed}: \" + (f\"solved in {steps} repair{'s' if steps != 1 else ''}: \" + \" \".join(f\"{v}{plan[v]}\" for v in V) if plan else \"stuck after 100 repairs\"))"),
 ("md", "## Try changing this\n\n- Add a link between A and G. How many valid plans are left? What does each method do?\n- Give the drones only two channels. Does any plan exist? How many values does each method try before it gives up?\n- In the 24-digit Sudoku, choose the cell with the most values left instead of the fewest. Count the guesses."),
]

F = "../lessons/16-constraints/"
TERMS = [
 dict(id="constraint-satisfaction", name="Constraint satisfaction problem", also="CSP", defn="A problem given as variables, a domain of possible values for each, and constraints on which combinations are allowed. A solution gives every variable a value that breaks no constraint.",
      phys="Seven drones, three radio channels, and close neighbours must not share one.", first=(F + "#csp", "Lesson 16 · 1 Variables and rules"), rel=["backtracking", "arc-consistency", "state-space"]),
 dict(id="backtracking", name="Backtracking", also="backtracking search", defn="Depth-first search for a CSP: assign one variable at a time, check the constraints, and undo the last choice when no value fits.",
      phys="Give drone after drone a channel, and step back when one has nothing left.", first=(F + "#backtrack", "Lesson 16 · 2 Backtracking"), rel=["depth-first-search", "forward-checking", "constraint-satisfaction"]),
 dict(id="forward-checking", name="Forward checking", also="look-ahead", defn="After each assignment, remove the chosen value from the domains of the variables it constrains, and undo at once if any domain becomes empty.",
      phys="Drone A takes channel 1, so 1 is crossed off its neighbours D and F straight away.", first=(F + "#forward", "Lesson 16 · 3 Look ahead"), rel=["backtracking", "arc-consistency"]),
 dict(id="arc-consistency", name="Arc consistency", also="constraint propagation, AC-3", defn="A constraint between X and Y is arc consistent when every value left for X has some value left for Y that satisfies it. AC-3 removes unsupported values until every constraint is arc consistent.",
      phys="Fix A = 1 and E = 2, and the rules alone decide the other five drones.", first=(F + "#propagate", "Lesson 16 · 4 Propagation"), rel=["forward-checking", "constraint-satisfaction"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l16_yt.py"))
