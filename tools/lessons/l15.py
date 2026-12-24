"""Lesson 15 · A* and heuristics. Every number recomputed in the notebook.
Drone map from Lesson 14 with straight-line estimates to the Clinic: D 7, B 6, M 6, F 3, H 2, C 0 (true: 9, 7, 8, 3, 2, 0).
Greedy: D B H C, path D-B-H-C 11 min. A*: D B F H C, path 9 min, Market never expanded (f = 11).
Overestimate F = 10: A* returns D-B-H-C, 11 min.
Grid lab (searchcore.ROWS): UCS 76 / 18 / 18, greedy 19 / 14 / 22, A* 65 / 18 / 18, weighted A* (w = 2) 32 / 14 / 22.
Open field: UCS 74, greedy 11, A* 20, all 10 steps.
8-puzzle 156/428/37_: 18 moves; UCS 19,498 expanded, misplaced tiles 1,365, Manhattan 238; 181,440 reachable states."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons.searchcore import lab_html, lab_js
from lessons.l14 import map_svg

G = "../../glossary/#"
S = []
S.append(dict(id="direction", toc="A sense of direction", h2="A search that knows roughly where the goal is", body=f'''
  <p>In Lesson 14, uniform-cost search found the 9-minute route from Depot to Clinic, but it spread out in every direction: it even expanded the Market, which lies off to one side. A person with a map would not do that. They would glance at how far each place still is from the Clinic.</p>
  <p>Give the planner that glance. It knows how far each place is from the Clinic in a straight line, and the drone’s top speed. Flying straight at top speed is the fastest anything could possibly go, so this gives a guess of the minutes still to fly that can only be too low, never too high:</p>
  <svg class="fig2" viewBox="0 0 450 250" role="img" aria-label="The drone map again, with straight-line estimates to the Clinic: Depot 7, Bridge 6, Market 6, Farm 3, Hill 2, Clinic 0" style="max-width:560px">{map_svg()}
   <g style="font:700 12px var(--f-mono);fill:var(--acc)"><text x="40" y="160" text-anchor="middle">h 7</text><text x="150" y="80" text-anchor="middle">h 6</text><text x="150" y="240" text-anchor="middle">h 6</text><text x="285" y="80" text-anchor="middle">h 3</text><text x="315" y="175" text-anchor="middle">h 2</text><text x="410" y="160" text-anchor="middle">h 0</text></g></svg>
  <p class="small">Blue h: the estimate of minutes still to fly, from straight-line distance at top speed. The true cheapest times are 9, 7, 8, 3, 2 and 0.</p>
  <p>Such a guess is called a <a href="{G}heuristic">heuristic</a>, written h(n). The simplest way to use it is to always fly towards the place that looks closest to the goal. That is <b>greedy best-first search</b>:</p>
  <ol class="work">
   <li>At D: B looks 6 away, M looks 6 away. Tie, take B (it was added first).</li>
   <li>At B: F looks 3 away, H looks 2 away. Take H.</li>
   <li>At H: the Clinic looks 0 away. Take it. Done after looking at only four places.</li>
  </ol>
  <p>Path: D → B → H → C, 2 + 7 + 2 = <b>11 minutes</b>. Fast to find, but 2 minutes slower than the best route. Greedy looks only ahead and forgets that the Bridge to Hill flight itself is long.</p>
  {quizbox("q1")}'''))

STEP = stepper_html("assteps", "Worked example: A* on the drone map",
    "Each place on the frontier has f = g + h: minutes flown so far plus the estimate still to go. Take the lowest f each time. Solid red: done. Outlined: on the frontier, labelled with f. Press Play, or use Back and Next.",
    "Step-through of A* search from Depot to Clinic", "0 0 450 250")
S.append(dict(id="astar", toc="A*", h2="A*: cost so far plus the estimate still to go", body=f'''
  <p>Uniform cost looks only backwards (minutes already flown, g). Greedy looks only forwards (minutes still to go, h). <a href="{G}a-star">A*</a>, published in 1968 for the robot Shakey, adds the two. Work out one entry first: the Bridge is 2 minutes from the Depot and looks 6 from the Clinic, so any route through the Bridge looks like at least 2 + 6 = 8 minutes in total.</p>
  <div class="eq">f(n) = g(n) + h(n)</div>
  <p>f is the best total a route through n could possibly have. A* is uniform-cost search with the frontier ordered by f instead of g.</p>
  {STEP}
  <p>A* returns <b>D → B → F → H → C, 9 minutes</b>, the best route, and takes 5 places off the frontier where uniform cost took 6. The Market sits on the frontier with f = 5 + 6 = 11 the whole time.</p>
  <p>Since the goal was reached at 9, no route through the Market can win, and A* never looks beyond it. On a real road map with thousands of side streets, that is most of the work saved.</p>'''))

S.append(dict(id="admissible", toc="Never overestimate", h2="The one rule: never overestimate", body=f'''
  <p>Why did A* find the best route here and greedy did not? Because each estimate was never more than the true minutes left. A heuristic with that property is <a href="{G}admissible-heuristic">admissible</a>, and then A* always returns a cheapest path.</p>
  <p>See what happens when one guess is too high. Suppose the Farm’s estimate were 10 instead of 3, though the Clinic is really 3 minutes from it. Then every route through the Farm looks like at least 6 + 10 = 16 minutes, worse than going Bridge → Hill → Clinic (f = 11). A* takes that, and returns <b>11 minutes</b>. An optimistic guess only wastes a little time; a pessimistic one can hide the best route.</p>
  <div class="note"><p><b>Why optimism is safe.</b> While a cheaper route to the goal exists, some place on that route is on the frontier. Its f is at most the route’s true cost, because h never overestimates. So it would come off the frontier before the goal could come off with a higher cost. The goal is therefore taken only at the cheapest cost.</p></div>
  <p>A slightly stronger property, <b>consistency</b>, says the estimate never drops by more than the cost of one step: h(n) ≤ cost(n, m) + h(m) for every step from n to m. Straight-line distance has it, like every real distance. With it, a place’s first time off the frontier is its final time, as in uniform cost, so nothing is ever reopened.</p>
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The A* lab", h2="Try it: four searches on the grid", body=f'''
  <p>The same robot grid as Lesson 14. The heuristic is the <b>Manhattan distance</b>: rows apart plus columns apart. A robot that moves only up, down, left and right, each move costing at least 1, can never reach the goal in fewer, so it never overestimates. Weighted A* (w = 2) uses f = g + 2h: it trusts the estimate twice as much.</p>
  {lab_html("al", "Grid map; the chosen search shades expanded cells and marks the path", clear=True)}
  <ul class="work">
   <li>Uniform cost: 76 expanded, cost 18.</li>
   <li>Greedy: only 19 expanded, but it wades into the mud: cost <b>22</b>.</li>
   <li>A*: 65 expanded, cost <b>18</b>, the best.</li>
   <li>Weighted A*: 32 expanded, cost 22.</li>
  </ul>
  <p>A* saved only 11 cells here because the mud fools the estimate: Manhattan distance assumes every cell costs 1. Press <b>Open field</b> to remove walls and mud: uniform cost now expands 74 cells, A* only <b>20</b>, both finding the 10-step path. The closer h is to the truth, the less A* explores.</p>'''))

S.append(dict(id="design", toc="Inventing heuristics", h2="Where good estimates come from: relax the rules", body=f'''
  <p>The 8-puzzle slides tiles into the gap until they read 1 to 8. A good heuristic comes from solving an <b>easier version</b> of the problem, with a rule removed. The easier answer can never be longer than the real one, so it is admissible:</p>
  <div class="ex">
   <div><h3>Misplaced tiles</h3><p>Rule removed: a tile may jump anywhere. Then each misplaced tile needs one move. Count them.</p></div>
   <div><h3>Manhattan distance</h3><p>Rule removed: a tile may slide over others. Then each tile needs as many moves as rows plus columns it is from home. Add them up.</p></div>
  </div>
  <h3>Worked example</h3>
  <div class="mathrow"><span>1 5 6<br>4 2 8<br>3 7 _</span><span>→</span><span>1 2 3<br>4 5 6<br>7 8 _</span></div>
  <p>Six tiles are out of place (5, 6, 2, 8, 3, 7), so misplaced tiles gives 6. Their Manhattan distances are 1, 1, 1, 2, 4 and 1, so Manhattan gives 10. The true answer is 18 moves. Both are below 18, so both are admissible, and Manhattan is closer. The notebook solves it three ways:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:460px"><thead><tr><th>method</th><th>estimate at the start</th><th>states expanded</th></tr></thead><tbody>
   <tr><td>uniform cost (h = 0)</td><td>0</td><td>19,498</td></tr>
   <tr><td>A*, misplaced tiles</td><td>6</td><td>1,365</td></tr>
   <tr><td>A*, Manhattan</td><td>10</td><td><b>238</b></td></tr>
  </tbody></table></div>
  <p>All three find the 18-move solution. Manhattan is never below misplaced tiles for any position (it <b>dominates</b>), so it never expands more. The same trick runs through AI: the straight line ignores roads, Manhattan ignores other tiles, and in Lesson 17 a planner ignores the bad side effects of its actions.</p>
  {quizbox("q3")}'''))

S.append(dict(id="trade", toc="Speed against quality", h2="Trading quality for speed, and memory for time", body=f'''
  <p><b>Weighted A*</b> multiplies the estimate: f = g + w·h with w above 1. It heads for the goal more eagerly and expands fewer states, and its path is guaranteed to cost at most w times the best. In the lab, w = 2 expanded 32 cells instead of 65 and returned cost 22, within the promise of 2 × 18 = 36. Planners for games and robots use this when an answer is needed within a few milliseconds.</p>
  <p>A* keeps every state it has seen in memory. On a small board or a flight controller that runs out. <b>Iterative deepening A*</b> (IDA*) repeats a depth-first search with a limit on f, raising the limit each round, exactly as iterative deepening did for depth in Lesson 14. It needs memory for only one route.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where A* works every day", body=f'''
  <div class="ex">
   <div><h3>Game characters</h3><p>Units in strategy games and characters in open worlds find their way with A* on a grid or a mesh of walkable areas, many times a second.</p></div>
   <div><h3>Robots and drones</h3><p>Warehouse robots and drone planners search grids and maps with A*. The open robot navigation stack used in Stage 8 offers it as a planner.</p></div>
   <div><h3>Route planners</h3><p>Phone and car navigation search road graphs with A*-style guidance, adding precomputed shortcuts to answer in milliseconds.</p></div>
   <div><h3>Puzzles and scheduling</h3><p>Solvers for sliding puzzles, Rubik’s cubes and job sequences use A* or IDA* with relaxed-problem estimates.</p></div>
   <div><h3>AI planners</h3><p>The planners of Lesson 17, and the plan-then-act agents of Stage 10, search their state spaces with heuristics built the same way.</p></div>
  </div>'''))

S.append(dict(id="proof", toc="Why it works", num=False, fold=True, h2="Why A* with an admissible estimate finds the cheapest path", body='''
  <p>Let C* be the cost of the cheapest path to the goal. Suppose A* were about to take the goal off the frontier with a path that costs more than C*. Look at the cheapest path. Its first place that A* has not yet expanded, call it n, must be on the frontier, reached along the cheapest path, so g(n) is its true cost from the start.</p>
  <p>Because h never overestimates, f(n) = g(n) + h(n) is at most the true cost of the cheapest path through n, which is C*. The goal’s entry has f = its path cost + 0, which is more than C*.</p>
  <p>A* always takes the lowest f, so it would take n first, then the next place on the cheapest path, and so on, until it reaches the goal along the cheapest path. So the first time the goal comes off the frontier, its cost is C*.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · a heuristic, greedy search, then A*", ["direction", "astar"]),
         ("Why it works", "Sections 3–4 · never overestimate, then the lab", ["admissible", "lab"]),
         ("Make it better", "Sections 5–6 · inventing heuristics, trading speed for quality", ["design", "trade"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A heuristic h(n) is…", ["the cost already paid to reach n", "a quick guess of the cost left", "the number of neighbours of n", "the exact best cost from n onward"], 1, "An estimate of the cost still to go from n to the goal, computed quickly.",
   ["That is g(n).", None, "That is the branching factor.", "If we knew it exactly, there would be nothing to search."]],
  ["Greedy best-first returned 11 minutes on the drone map. What went wrong?", ["It ignored the minutes already flown", "Its estimates were all too high", "It used a plain first-in queue", "The map has a loop that fooled it"], 0, "Greedy looks only at h, never at g, so it took the long Bridge to Hill flight.",
   [None, "Every estimate was below the truth.", "It uses the estimate to order the frontier.", "Loops do not change its choice here."]],
 ],
 "q2": [
  ["A* takes off the frontier the place with the lowest…", ["g", "h", "g + h", "number of steps"], 2, "f = cost so far + estimate still to go.",
   ["That is uniform cost.", "That is greedy.", None, "That is BFS."]],
  ["If one estimate is too high (Farm guessed at 10, truly 3), A*…", ["finds the best route anyway", "may return a worse route", "runs forever on this map", "turns into breadth-first search"], 1, "The best route looked too expensive, so A* finished on a worse one first: here 11 minutes.",
   ["Only an estimate that never overestimates guarantees that.", None, "It still finishes on a finite map.", "It still uses f, just with a bad h."]],
 ],
 "q3": [
  ["Manhattan distance for the 8-puzzle comes from relaxing which rule?", ["tiles move only into the gap", "the board is 3 by 3 squares", "every tile must carry a number", "the gap must end bottom right"], 0, "If tiles could slide over each other, each would need its rows plus columns in moves.",
   [None, "The board size stays.", "Numbers name the tiles; they are not a rule of movement.", "That is the goal, not a movement rule."]],
  ["Both 8-puzzle estimates are admissible, but Manhattan expanded 238 states and misplaced tiles 1,365. Why?", ["Manhattan is never lower: closer", "Manhattan is not admissible", "Misplaced tiles overestimates", "Luck in how ties were broken"], 0, "Manhattan is never lower than misplaced tiles, so it is closer to the truth, and a larger admissible estimate rules out more states.",
   [None, "It never overestimates: tiles really need at least that many moves.", "Each misplaced tile needs at least one move.", "The gap is far too large to be luck."]],
 ],
 "final": [
  ["A* orders its frontier by…", ["h(n) only", "g(n) only", "the depth of n", "g(n) + h(n)"], 3, "Cost so far plus estimate still to go.",
   ["That is greedy best-first.", "That is uniform cost.", "That is BFS.", None]],
  ["An admissible heuristic…", ["never overestimates the cost left", "is always exactly right", "never underestimates the cost left", "must be zero at the start state"], 0, "Optimistic estimates keep A*’s answer the cheapest.",
   [None, "Exact would be ideal but is rarely possible.", "That is the dangerous direction.", "It is zero at the goal, not the start."]],
  ["With h = 0 everywhere, A* becomes…", ["greedy best-first search", "uniform-cost search", "depth-first search", "a random search"], 1, "f = g + 0 = g.",
   ["Greedy would be f = h = 0 for everything.", None, "The frontier is still ordered by cost.", "It is still systematic."]],
  ["Why is straight-line distance admissible for a drone’s flying time?", ["It is always exactly right", "It is the longest possible route", "No route beats a straight line", "It ignores where the goal is"], 2, "No route can be shorter than a straight line at top speed: it describes a relaxed problem, flying through everything.",
   ["Real routes are usually longer.", "It is the shortest possible.", None, "It measures distance to the goal."]],
  ["On the open field, uniform cost expanded 74 cells and A* 20. On the mud map, 76 and 65. Why is the saving smaller with mud?", ["Mud makes Manhattan overestimate", "The estimate counts 1 per cell", "A* switches itself off on mud", "Mud cells cannot be expanded"], 1, "The estimate assumes cost 1 per cell, so it falls further below the true cost on mud, and a looser estimate gives less direction.",
   ["Manhattan still never overestimates.", None, "A* runs the same way.", "Mud cells are expanded, just dearer."]],
  ["Weighted A* with w = 2 returns a path that costs…", ["exactly the best", "at most twice the best", "always worse than greedy", "nothing: it fails"], 1, "The bound is w times the best; in the lab 22 against a best of 18.",
   ["That needs w = 1.", None, "It is usually better than greedy.", "It still finds a path."]],
  ["A good way to invent an admissible heuristic is to…", ["guess high, to be safe", "solve a version with a rule removed", "use the total number of states", "copy g(n), the cost so far"], 1, "Relaxed problems never take longer than the real one.",
   ["High guesses can hide the best path.", None, "That says nothing about distance to the goal.", "g is the past, not the future."]],
  ["On a flight controller with little memory, which variant fits best?", ["IDA*, which keeps only one route", "A* with a larger frontier", "breadth-first search", "storing every state ever seen"], 0, "Depth-first rounds with an f limit need little memory.",
   [None, "A larger frontier needs more memory.", "BFS keeps a whole ring of states.", "That is exactly what runs out."]],
 ],
}

JS_STEP = r'''
const POS={D:[40,125],B:[150,45],M:[150,205],F:[285,45],H:[315,140],C:[410,125]},HH={D:7,B:6,M:6,F:3,H:2,C:0};
const EDGES=[['D','B',2],['D','M',5],['B','F',4],['B','H',7],['M','C',8],['F','H',1],['H','C',2],['F','C',6]];
const SS=[
 ['Start','D: g = 0, h = 7, so f = 7.','frontier: D 7',{},{D:7},[]],
 ['Take D (f 7)','B: g 2 + h 6 = 8. M: g 5 + h 6 = 11.','frontier: B 8 · M 11',{D:7},{B:8,M:11},[]],
 ['Take B (f 8)','F: g 6 + h 3 = 9. H: g 9 + h 2 = 11.','frontier: F 9 · M 11 · H 11',{D:7,B:8},{F:9,M:11,H:11},[]],
 ['Take F (f 9)','H improves: g 7 + h 2 = 9. C: g 12 + h 0 = 12.','frontier: H <mark>9</mark> · M 11 · C 12',{D:7,B:8,F:9},{H:9,M:11,C:12},[]],
 ['Take H (f 9)','C improves: g 9 + h 0 = 9.','frontier: C <mark>9</mark> · M 11',{D:7,B:8,F:9,H:9},{C:9,M:11},[]],
 ['Take C (f 9): goal','The Market never came off the frontier: its f of 11 is above 9.','<mark>D → B → F → H → C, 9 minutes, 5 places expanded</mark>',{D:7,B:8,F:9,H:9,C:9},{M:11},['D','B','F','H','C']],
];
function draw(st){const [, , ,done,fr,path]=SS[st];let h='';
 const onp=(a,b)=>path.some((p,i)=>i&&((path[i-1]===a&&p===b)||(path[i-1]===b&&p===a)));
 for(const[a,b,w]of EDGES){const[x1,y1]=POS[a],[x2,y2]=POS[b],mx=(x1+x2)/2,my=(y1+y2)/2;
  h+=`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" style="stroke:${onp(a,b)?'var(--hot)':'var(--line)'};stroke-width:${onp(a,b)?5:2.5}"/><circle cx="${mx}" cy="${my}" r="10" style="fill:var(--bg)"/><text x="${mx}" y="${my+4}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--mute)">${w}</text>`}
 for(const k in POS){const[x,y]=POS[k],d=k in done,f=k in fr;
  h+=`<circle cx="${x}" cy="${y}" r="19" style="fill:${d?'var(--hot)':'var(--bg2)'};stroke:${f?'var(--acc)':'var(--ink)'};stroke-width:${f?3.5:1.5}"/><text x="${x}" y="${y+5}" text-anchor="middle" style="font:700 14px var(--f-body);fill:${d?'#fff':'var(--ink)'}">${k}</text>`;
  h+=`<text x="${x}" y="${y+35}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--mute)">h ${HH[k]}</text>`;
  const v=d?done[k]:f?fr[k]:null;if(v!==null)h+=`<text x="${x}" y="${y-25}" text-anchor="middle" style="font:700 12px var(--f-mono);fill:${d?'var(--hot)':'var(--acc)'}">f ${v}</text>`}
 return h}
AM.stepper('assteps',{steps:SS.map(s=>[s[0],s[1],s[2]]),draw});
'''

JS_LAB = lab_js("al", [["ucs", "Uniform cost"], ["greedy", "Greedy"], ["astar", "A*"], ["wastar", "Weighted A*"]], "astar")

LESSON = dict(
    num=15, slug="15-a-star", stage=3, stage_name="Search and classical planning", concept="astar",
    title="A* and heuristics: searching with a sense of direction", short="A* and heuristics",
    lede="A good guess of the distance left turns a blind search into a directed one. You will see greedy search go wrong, add cost so far to the estimate to get A*, learn the one rule that keeps its answer the best, and invent estimates by relaxing a puzzle’s rules.",
    minutes=45, needs="needs Lesson 14",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB],
    notebook="lesson-15-a-star.ipynb",
    nb_intro="Now type it yourself. The notebook runs greedy search and A* on the drone map, breaks A* with one estimate that is too high, compares four searches on the grid and the open field, and solves the 8-puzzle with two heuristics, counting the states each one expands.",
    keyterms=[("heuristic", "heuristic"), ("a-star", "A*"), ("admissible-heuristic", "admissible heuristic"), ("relaxed-problem", "relaxed problem")],
    prev=("Lesson 14 · State-space search", "Breadth-first, depth-first and uniform cost.", "../14-state-space-search/"),
    next=("Lesson 16 · Constraint satisfaction", "Searching for an assignment that breaks no rule.", "../16-constraints/"),
    next_text="Next, Lesson 16: constraint satisfaction, where the search fills in variables, such as radio channels for a team of drones, and prunes every choice that breaks a rule.",
    read='<a href="../../sources/#src-poole">Poole &amp; Mackworth</a>, chapter 3, sections 3.6 and 3.7 (informed heuristic search, pruning the search space), and <a href="../../sources/#src-lavalle">LaValle, Planning Algorithms</a>, chapter 2, Discrete Planning (the same search written as planning). Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Heuristics, greedy best-first search, A*, admissible estimates and how to invent them, on one page. Prints on one sheet.",
    key_aria="f of n equals g of n plus h of n",
    key=[(None, "f(n)", "Best possible total", "through n"), ("=", "g(n)", "Cost so far", "start to n"), ("+", "h(n)", "Estimate still to go", "never too high")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#heuristic">heuristic</a> h(n) estimates the cost still to go. <a href="../../../glossary/#a-star">A*</a> takes the lowest g + h off the frontier. If h is <a href="../../../glossary/#admissible-heuristic">admissible</a> (never too high), the first path to the goal is the cheapest.</p>'),
     dict(h="Four searches", body='<table><tr><td>Uniform cost</td><td>order by g: best, but blind</td></tr><tr><td>Greedy</td><td>order by h: fast, can be wrong</td></tr><tr><td>A*</td><td>order by g + h: best, directed</td></tr><tr><td>Weighted A*</td><td>g + w·h: at most w × best</td></tr></table>'),
     dict(h="Worked numbers", body='<table><tr><td>Drone, greedy</td><td class="eq">D B H C · 11 min</td></tr><tr><td>Drone, A*</td><td class="eq">9 min, 5 places</td></tr><tr><td>Grid UCS / A*</td><td class="eq">76 / 65 cells</td></tr><tr><td>Open field</td><td class="eq">74 / 20 cells</td></tr><tr><td>8-puzzle, 18 moves</td><td class="eq">19,498 · 1,365 · 238</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>h is the crow’s-flight distance, at top speed.</li><li>f is the best total a route through n could have.</li><li>A <a href="../../../glossary/#relaxed-problem">relaxed problem</a> drops a rule: fly through walls, slide tiles over each other.</li></ul>'),
     dict(h="Watch out", body='<ul><li>An estimate that is too high can hide the best path.</li><li>The closer h is to the truth, the less A* explores.</li><li>A* keeps every state; use IDA* when memory is small.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>import heapq, itertools\ntie = itertools.count(); frontier = [(h(start), next(tie), 0, start)]; done = set()\nwhile frontier:\n    f, _, g, s = heapq.heappop(frontier)\n    if s in done: continue\n    done.add(s)\n    if s == goal: break\n    for t, c in neighbours(s):\n        heapq.heappush(frontier, (g + c + h(t), next(tie), g + c, t))</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: greedy search and A* on the drone map, "
          "an estimate that is too high, four searches on the grid, and the 8-puzzle with two heuristics. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Greedy, uniform cost and A* on the drone map\n\nThe Lesson 14 map, with straight-line estimates h of the minutes still to fly to the Clinic."),
 ("code", "import heapq, itertools\nE = {(\"D\", \"B\"): 2, (\"D\", \"M\"): 5, (\"B\", \"F\"): 4, (\"B\", \"H\"): 7, (\"M\", \"C\"): 8, (\"F\", \"H\"): 1, (\"H\", \"C\"): 2, (\"F\", \"C\"): 6}\nG = {}\nfor (u, v), w in E.items():\n    G.setdefault(u, []).append((v, w)); G.setdefault(v, []).append((u, w))\nfor k in G:\n    G[k].sort()\nH = {\"D\": 7, \"B\": 6, \"M\": 6, \"F\": 3, \"H\": 2, \"C\": 0}\n\ndef best_first(h, order_by):\n    tie = itertools.count(); start_key = 0 if order_by == \"ucs\" else h[\"D\"]\n    pq = [(start_key, next(tie), 0, \"D\", None)]; par, taken = {}, []\n    while pq:\n        f, _, g, u, p = heapq.heappop(pq)\n        if u in par: continue\n        par[u] = p; taken.append(f\"{u}({f})\")\n        if u == \"C\": break\n        for v, w in G[u]:\n            if v not in par:\n                g2 = g + w\n                key = {\"ucs\": g2, \"greedy\": h[v], \"astar\": g2 + h[v]}[order_by]\n                heapq.heappush(pq, (key, next(tie), g2, v, u))\n    path = [\"C\"]\n    while par[path[0]]: path.insert(0, par[path[0]])\n    return taken, path, g\n\nfor kind in (\"ucs\", \"greedy\", \"astar\"):\n    taken, path, g = best_first(H, kind)\n    print(f\"{kind:>6}: taken {' '.join(taken)} | path {' -> '.join(path)} | {g} minutes\")\n\n# check the estimates: true cheapest minutes from each place to the Clinic (uniform cost run from the Clinic)\ntie = itertools.count(); pq = [(0, next(tie), \"C\")]; true = {}\nwhile pq:\n    g, _, u = heapq.heappop(pq)\n    if u in true: continue\n    true[u] = g\n    for v, w in G[u]:\n        if v not in true: heapq.heappush(pq, (g + w, next(tie), v))\nprint(\"true minutes to the Clinic:\", true)\nprint(\"estimate never too high:\", all(H[k] <= true[k] for k in H))"),
 ("md", "## 2. One estimate too high\n\nGuess the Farm at 10 minutes from the Clinic, though it is really 3."),
 ("code", "bad = {**H, \"F\": 10}\ntaken, path, g = best_first(bad, \"astar\")\nprint(f\"A* with the bad estimate: taken {' '.join(taken)} | path {' -> '.join(path)} | {g} minutes\")"),
 ("md", "## 3. Four searches on the grid\n\nThe lesson’s grid: `#` wall, `~` mud (costs 5), `.` free (costs 1). The heuristic is the Manhattan distance."),
 ("code", "ROWS = [\".......~~...\",\n        \"...#...~~...\",\n        \".S.#...~~...\",\n        \"...#...~~.G.\",\n        \"...#...~~...\",\n        \".......~~...\",\n        \"...####~~...\",\n        \"............\"]\n\ndef grid_search(rows, order_by, w=1):\n    grid = [list(r) for r in rows]\n    find = lambda ch: next((r, c) for r, row in enumerate(grid) for c, x in enumerate(row) if x == ch)\n    S, Gl = find(\"S\"), find(\"G\")\n    cost = lambda v: 5 if grid[v[0]][v[1]] == \"~\" else 1\n    h = lambda v: abs(v[0] - Gl[0]) + abs(v[1] - Gl[1])\n    key = {\"ucs\": lambda g, v: g, \"greedy\": lambda g, v: h(v), \"astar\": lambda g, v: g + w * h(v)}[order_by]\n    tie = itertools.count(); pq = [(key(0, S), next(tie), 0, S, None)]; par = {}\n    while pq:\n        _, _, g, u, p = heapq.heappop(pq)\n        if u in par: continue\n        par[u] = p\n        if u == Gl: break\n        for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:\n            v = (u[0] + dr, u[1] + dc)\n            if 0 <= v[0] < len(grid) and 0 <= v[1] < len(grid[0]) and grid[v[0]][v[1]] != \"#\" and v not in par:\n                heapq.heappush(pq, (key(g + cost(v), v), next(tie), g + cost(v), v, u))\n    path = [Gl]\n    while par[path[0]] is not None: path.insert(0, par[path[0]])\n    return len(par), len(path) - 1, sum(cost(v) for v in path[1:])\n\nopen_field = [r.replace(\"#\", \".\").replace(\"~\", \".\") for r in ROWS]\nfor name, rows in [(\"mud map\", ROWS), (\"open field\", open_field)]:\n    for kind, w in [(\"ucs\", 1), (\"greedy\", 1), (\"astar\", 1), (\"astar\", 2)]:\n        n, steps, c = grid_search(rows, kind, w)\n        label = kind if w == 1 else f\"weighted A* w={w}\"\n        print(f\"{name:>10} | {label:<16} expanded {n:>3} | {steps} steps | cost {c}\")"),
 ("md", "## 4. The 8-puzzle with two heuristics\n\n0 is the gap. The start below needs 18 moves. Uniform cost (h = 0), misplaced tiles and Manhattan distance all find an 18-move solution; count what each one expands. (In the browser lab this cell takes a little longer.)"),
 ("code", "GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)\nSTART = (1, 5, 6, 4, 2, 8, 3, 7, 0)\n\ndef slides(s):\n    i = s.index(0); r, c = divmod(i, 3)\n    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:\n        if 0 <= r + dr < 3 and 0 <= c + dc < 3:\n            j = (r + dr) * 3 + c + dc; t = list(s); t[i], t[j] = t[j], t[i]\n            yield tuple(t)\n\nmisplaced = lambda s: sum(1 for i, v in enumerate(s) if v and v != GOAL[i])\nmanhattan = lambda s: sum(abs(i // 3 - (v - 1) // 3) + abs(i % 3 - (v - 1) % 3) for i, v in enumerate(s) if v)\n\ndef solve(h):\n    tie = itertools.count(); pq = [(h(START), next(tie), 0, START)]; done = set()\n    while pq:\n        f, _, g, s = heapq.heappop(pq)\n        if s in done: continue\n        done.add(s)\n        if s == GOAL: return g, len(done)\n        for t in slides(s):\n            if t not in done: heapq.heappush(pq, (g + 1 + h(t), next(tie), g + 1, t))\n\nprint(\"estimates at the start: misplaced\", misplaced(START), \"| Manhattan\", manhattan(START))\nfor name, h in [(\"uniform cost (h = 0)\", lambda s: 0), (\"A*, misplaced tiles\", misplaced), (\"A*, Manhattan\", manhattan)]:\n    moves, expanded = solve(h)\n    print(f\"{name:<22} {moves} moves | {expanded:>6,} states expanded\")"),
 ("code", "# how many arrangements can the gap reach at all? (half of 9! = 181,440)\nfrom collections import deque\nseen = {GOAL}; q = deque([GOAL])\nwhile q:\n    s = q.popleft()\n    for t in slides(s):\n        if t not in seen: seen.add(t); q.append(t)\nprint(f\"{len(seen):,} reachable arrangements\")"),
 ("md", "## Try changing this\n\n- Give the drone map an estimate that is too low everywhere, h = 0. Which search does A* turn into?\n- Try weights w = 1.5, 3 and 5 on the grid. How do expanded cells and path cost change?\n- Make the 8-puzzle heuristic `max(misplaced(s), manhattan(s))`. Why is the maximum of two admissible estimates still admissible?"),
]

F = "../lessons/15-a-star/"
TERMS = [
 dict(id="heuristic", name="Heuristic", also="h(n), estimate of cost to go", defn="A quick estimate of the cost still to go from a state to the goal, used to steer a search towards the goal.",
      phys="Straight-line flying time to the Clinic at top speed; rows plus columns to the goal on a grid.", first=(F + "#direction", "Lesson 15 · 1 A sense of direction"), rel=["a-star", "admissible-heuristic", "relaxed-problem"]),
 dict(id="a-star", name="A*", also="A-star search", defn="Best-first search that takes the state with the lowest f = g + h off the frontier: cost so far plus estimated cost still to go. With an admissible heuristic it returns a cheapest path.",
      phys="The 9-minute drone route found without ever looking beyond the Market.", first=(F + "#astar", "Lesson 15 · 2 A*"), rel=["heuristic", "admissible-heuristic", "uniform-cost-search"]),
 dict(id="admissible-heuristic", name="Admissible heuristic", also="optimistic estimate", defn="A heuristic that never overestimates the true cost to the goal. A* with an admissible heuristic always finds a cheapest path.",
      phys="No drone can beat a straight line at top speed, so that estimate is admissible; guessing the Farm at 10 minutes instead of 3 is not.", first=(F + "#admissible", "Lesson 15 · 3 Never overestimate"), rel=["heuristic", "a-star", "relaxed-problem"]),
 dict(id="relaxed-problem", name="Relaxed problem", also="relaxation", defn="An easier version of a problem with a rule removed. Its exact solution cost is an admissible heuristic for the real problem.",
      phys="Let 8-puzzle tiles slide over each other and you get the Manhattan distance heuristic.", first=(F + "#design", "Lesson 15 · 5 Inventing heuristics"), rel=["heuristic", "admissible-heuristic"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l15_yt.py"))
