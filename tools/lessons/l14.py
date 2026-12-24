"""Lesson 14 · State-space search: BFS, DFS and uniform cost. Every number recomputed in the notebook.
Water jugs 3 L and 5 L, goal 4 L in the big jug: BFS finds 6 moves, 16 reachable states, 14 expanded.
Drone map (minutes): D-B 2, D-M 5, B-F 4, B-H 7, M-C 8, F-H 1, H-C 2, F-C 6.
BFS: order D B M F H C, path D-M-C, 13 min. DFS: order D B F C, path D-B-F-C, 12 min. UCS: D-B-F-H-C, 9 min.
Grid lab (searchcore.ROWS): BFS 83 expanded, 14 steps, cost 22; DFS 25, 24, 32; UCS 76, 18, 18."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons.searchcore import lab_html, lab_js

G = "../../glossary/#"

# drone map, drawn once for the page and again by the stepper
POS = {"D": (40, 125), "B": (150, 45), "M": (150, 205), "F": (285, 45), "H": (315, 140), "C": (410, 125)}
EDGES = [("D", "B", 2), ("D", "M", 5), ("B", "F", 4), ("B", "H", 7), ("M", "C", 8), ("F", "H", 1), ("H", "C", 2), ("F", "C", 6)]
NAMES = {"D": "Depot", "B": "Bridge", "M": "Market", "F": "Farm", "H": "Hill", "C": "Clinic"}


def map_svg():
    h = []
    for a, b, w in EDGES:
        (x1, y1), (x2, y2) = POS[a], POS[b]
        h.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" style="stroke:var(--line);stroke-width:2.5"/>')
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        h.append(f'<circle cx="{mx}" cy="{my}" r="10" style="fill:var(--bg)"/><text x="{mx}" y="{my + 4}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--mute)">{w}</text>')
    for k, (x, y) in POS.items():
        h.append(f'<circle cx="{x}" cy="{y}" r="19" style="fill:var(--bg2);stroke:var(--ink);stroke-width:1.5"/><text x="{x}" y="{y + 5}" text-anchor="middle" style="font:700 14px var(--f-body);fill:var(--ink)">{k}</text>')
    return "".join(h)


S = []
S.append(dict(id="problem", toc="A search problem", h2="Turning a puzzle into states and actions", body=f'''
  <p>You have two unmarked jugs, one holding 3 litres and one holding 5 litres, and a tap. You need exactly 4 litres in the big jug, say for a fuel mix or a medicine dose. Nobody can see the answer at once, but a computer can find it by trying moves in an orderly way. First it needs the puzzle written down in four parts:</p>
  <div class="ex">
   <div><h3>State</h3><p>Everything that matters right now, and nothing else: the pair (small jug, big jug). (0, 0) means both empty. There are only 16 states the jugs can ever reach.</p></div>
   <div><h3>Actions</h3><p>What can be done in a state: fill a jug, empty a jug, or pour one into the other until it is empty or the other is full.</p></div>
   <div><h3>Start and goal</h3><p>Start at (0, 0). Any state with 4 litres in the big jug, (a, 4), is a goal. A <b>goal test</b> checks a state.</p></div>
   <div><h3>Cost</h3><p>Each action costs something: here 1 per move. On a map it would be minutes or kilometres.</p></div>
  </div>
  <p>Together these four parts define a <a href="{G}state-space">state space</a>: a graph whose dots are states and whose arrows are actions. Solving the puzzle means finding a path from the start to a goal. Here is the shortest one, six moves:</p>
  <ol class="work">
   <li>Fill the big jug: (0, 5)</li><li>Pour big into small: (3, 2)</li><li>Empty the small jug: (0, 2)</li>
   <li>Pour big into small: (2, 0)</li><li>Fill the big jug: (2, 5)</li><li>Pour big into small until it is full, 1 litre moves: <b>(3, 4)</b></li>
  </ol>
  <p>Notice that the states were never places. A state can be the jugs, the tiles of a puzzle, the settings of a machine or the packages a drone carries. Anything that can be written as states and actions can be searched in the same way, and that is why search sits underneath planning (Lesson 17), games (Lesson 18) and many AI agents.</p>
  {quizbox("q1")}'''))

S.append(dict(id="frontier", toc="The frontier", h2="One loop for every search: the frontier", body=f'''
  <p>Now a map. A delivery drone at the <b>Depot</b> must reach the <b>Clinic</b>. Each line is a flight it can make, labelled with minutes.</p>
  <svg class="fig2" viewBox="0 0 450 250" role="img" aria-label="Map: Depot to Bridge 2 minutes, Depot to Market 5, Bridge to Farm 4, Bridge to Hill 7, Market to Clinic 8, Farm to Hill 1, Hill to Clinic 2, Farm to Clinic 6" style="max-width:560px">{map_svg()}</svg>
  <p class="small">D Depot · B Bridge · M Market · F Farm · H Hill · C Clinic. Numbers are flying minutes.</p>
  <p>Every search method on this page runs the same loop. Keep a list of places you have reached but not yet looked beyond, called the <a href="{G}frontier">frontier</a>. Start with only the Depot on it. Then repeat:</p>
  <ol class="work">
   <li>Take one place off the frontier. If it is the goal, stop: follow the notes back to get the path.</li>
   <li>Otherwise <b>expand</b> it: put each neighbour you have not dealt with yet on the frontier, with a note of where you came from.</li>
  </ol>
  <p>Remembering what you have already dealt with stops the search going round in circles, D to B to D to B forever. The methods differ in only one thing: <b>which place they take off the frontier next</b>. That single choice decides whether the path found is the shortest, the cheapest or just any path.</p>'''))

S.append(dict(id="bfs", toc="Breadth-first", h2="Breadth-first: closest first", body=f'''
  <p><a href="{G}breadth-first-search">Breadth-first search</a> (BFS) takes the place that has waited longest. The frontier is a queue, like a line at a ticket counter: first in, first out. So it looks at everything one flight away, then everything two flights away, and so on, in rings.</p>
  <h3>Worked through on the map</h3>
  <ol class="work">
   <li>Take D. Add its neighbours B and M. Queue: B, M.</li>
   <li>Take B. Add F and H (D is done). Queue: M, F, H.</li>
   <li>Take M. Add C, reached from M. Queue: F, H, C.</li>
   <li>Take F, then H: their other neighbours are already on the list.</li>
   <li>Take C: the goal. Follow the notes back: C came from M, M from D.</li>
  </ol>
  <p>Path: <b>D → M → C</b>, two flights, 5 + 8 = <b>13 minutes</b>. BFS always finds the path with the <b>fewest steps</b>, which is exactly right for the jugs, where every move costs the same. But on this map fewer flights is not faster: a four-flight route takes 9 minutes.</p>'''))

S.append(dict(id="dfs", toc="Depth-first", h2="Depth-first: dive, then back up", body=f'''
  <p><a href="{G}depth-first-search">Depth-first search</a> (DFS) takes the place added most recently. The frontier is a stack, like a pile of plates: last in, first out. It follows one route as deep as it goes and only backs up at a dead end.</p>
  <h3>Worked through on the map</h3>
  <ol class="work">
   <li>Take D. Push M and B, so B is on top.</li>
   <li>Take B. Push H and F, so F is on top.</li>
   <li>Take F. Push H and C, so C is on top.</li>
   <li>Take C: the goal, after looking at only four places.</li>
  </ol>
  <p>Path: <b>D → B → F → C</b>, 2 + 4 + 6 = <b>12 minutes</b>. DFS found an answer fast and kept only one route in memory, but it is neither the fewest flights nor the fastest. On a huge or endless space DFS can dive forever down a wrong branch, which is why it usually gets a depth limit.</p>
  <div class="note"><p><b>Physical picture.</b> BFS is a ripple spreading out from a stone dropped in a pond: it reaches near things first. DFS is a person in a maze who keeps a hand on one wall: they go deep, and turn back only when blocked.</p></div>
  {quizbox("q2")}'''))

STEP = stepper_html("ucsteps", "Worked example: uniform-cost search on the drone map",
    "The frontier is kept in order of minutes flown so far. Each step takes the cheapest place off it. Solid red: done. Outlined: on the frontier, with its best time so far. Press Play, or use Back and Next.",
    "Step-through of uniform-cost search from Depot to Clinic", "0 0 450 250")
S.append(dict(id="ucs", toc="Uniform cost", h2="Uniform-cost: cheapest first", body=f'''
  <p><a href="{G}uniform-cost-search">Uniform-cost search</a> (UCS) takes the place that is cheapest to reach so far. Each entry on the frontier carries its cost from the start, written g. When a place is expanded, each neighbour gets</p>
  <div class="eq">g(neighbour) = g(place) + cost of the flight between them</div>
  <p>Before any formula is needed, just watch it work. A place can sit on the frontier with a poor time, then get a better one later: the Clinic first appears at 13 minutes (via Market), then 12 (via Farm), then 9 (via Hill). Because the cheapest entry is always taken first, by the time the Clinic comes off the frontier no cheaper route to it can exist.</p>
  {STEP}
  <p>Path: <b>D → B → F → H → C</b>, 2 + 4 + 1 + 2 = <b>9 minutes</b>, the fastest there is. With every cost equal to 1, UCS takes places in the same order as BFS. On a road map it is the famous <b>Dijkstra’s algorithm</b>, published in 1959: the same idea, stopped once the goal is reached.</p>
  <p>Its limit: costs must not be negative. A flight that gave time back would let a later, “cheaper” route undercut a place already finished.</p>'''))

S.append(dict(id="lab", toc="The grid lab", h2="Try it: three searches on one map", body=f'''
  <p>A ground robot on a 12 × 8 grid moves up, down, left or right. Dark cells are walls. Blue cells are mud: entering one costs 5 instead of 1. Pick a method and watch which cells it expands (pale squares) and the path it returns (dots). Then build your own walls and mud.</p>
  {lab_html("gl", "Grid map with start, goal, walls and mud; the chosen search shades expanded cells and marks the path")}
  <p>On the starting map: BFS expands 83 cells and returns a 14-step path that wades through mud, cost <b>22</b>. DFS expands only 25 but wanders: 24 steps, cost 32. UCS expands 76 and walks round the mud: 18 steps, cost <b>18</b>, the cheapest. Notice that none of them looks towards the goal: all three spread out in every direction. Lesson 15 gives the search a sense of direction.</p>
  {quizbox("q3")}'''))

S.append(dict(id="compare", toc="Which one when", h2="Choosing a method, and why search gets hard", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>BFS</th><th>DFS</th><th>Uniform cost</th></tr></thead><tbody>
   <tr><th>Frontier</th><td>queue</td><td>stack</td><td>ordered by cost so far</td></tr>
   <tr><th>Always finds a path if one exists?</th><td>yes</td><td>yes on a finite map; not on an endless one</td><td>yes, with positive costs</td></tr>
   <tr><th>Best path?</th><td>fewest steps</td><td>no</td><td>cheapest</td></tr>
   <tr><th>Memory</th><td>a whole ring of places</td><td>one route</td><td>everything cheaper than the goal</td></tr>
  </tbody></table></div>
  <p>Search becomes hard because of the <a href="{G}branching-factor">branching factor</a> b, the number of moves from a typical state. Looking d moves ahead means about b<sup>d</sup> states. Suppose a computer checks a million states a second and each takes 100 bytes:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:520px"><thead><tr><th>b = 10, depth</th><th>states</th><th>time</th><th>memory</th></tr></thead><tbody>
   <tr><td>6</td><td>1 million</td><td>1 second</td><td>100 MB</td></tr>
   <tr><td>8</td><td>100 million</td><td>under 2 minutes</td><td>10 GB</td></tr>
   <tr><td>10</td><td>10 billion</td><td>about 2.8 hours</td><td>1 TB</td></tr>
  </tbody></table></div>
  <p>Memory runs out before patience does. That is why real searches use a good estimate of the distance left (Lesson 15), prune states that cannot help (Lessons 16 and 18) or sample instead of listing everything (Lesson 18).</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where these searches run every day", body=f'''
  <div class="ex">
   <div><h3>Internet routing</h3><p>Routers inside a large network share a map of their links and run Dijkstra’s algorithm to pick the cheapest route for traffic (the OSPF protocol).</p></div>
   <div><h3>Maps and robots</h3><p>A warehouse robot or a drone plans on a grid or road graph. Uniform cost is the safe baseline; Lesson 15 and Stage 8 make it fast.</p></div>
   <div><h3>Web crawlers</h3><p>A crawler reads a page, adds its links to a queue and takes the oldest first: breadth-first over the web, closest pages first.</p></div>
   <div><h3>Memory clean-up</h3><p>A program’s garbage collector starts from the variables in use and visits everything they point to. What it never reaches is freed.</p></div>
   <div><h3>Puzzles and agents</h3><p>The jugs, sliding tiles, a Rubik’s cube, and an AI agent choosing a sequence of tool calls are all paths through a state space.</p></div>
  </div>'''))

S.append(dict(id="ids", toc="Iterative deepening", num=False, fold=True, h2="Iterative deepening: DFS memory, BFS answers", body='''
  <p>Run DFS with a depth limit of 0, then 1, then 2, and so on, until the goal turns up. Each round keeps only one route in memory, like DFS, yet the first goal found is at the smallest depth, like BFS. It is called <b>iterative deepening</b>.</p>
  <p>Repeating the shallow levels sounds wasteful, but they are tiny. With b = 10 and the goal at depth 5, BFS generates 1 + 10 + 100 + 1,000 + 10,000 + 100,000 = 111,111 states.</p>
  <p>Iterative deepening generates the top level 6 times, the next 5 times, and so on: 6 + 50 + 400 + 3,000 + 20,000 + 100,000 = 123,456. That is about 11% more work for a huge saving in memory, which is why it is the usual choice when memory is tight, as on a small board.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · states, actions and the frontier", ["problem", "frontier"]),
         ("Three ways to choose", "Sections 3–5 · breadth-first, depth-first, uniform cost", ["bfs", "dfs", "ucs"]),
         ("Try it", "Sections 6–7 · the grid lab, then choosing a method", ["lab", "compare"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In the jug puzzle, the state (3, 2) means…", ["3 moves made so far, 2 still to go", "3 litres in the small jug, 2 in the big", "pour 3 litres into the 2-litre jug", "the goal, reached in 5 moves"], 1, "A state records everything that matters now: how much is in each jug.",
   ["A state holds no count of moves.", None, "That is an action, not a state.", "The goal needs 4 litres in the big jug."]],
  ["Which of these is an action in the jug puzzle?", ["(0, 5): small jug empty, big jug full", "4 litres in the big jug", "pour the big jug into the small one", "the tap that fills the jugs"], 2, "Actions change one state into another.",
   ["That is a state.", "That is part of the goal.", None, "The tap is part of the world, not a move."]],
 ],
 "q2": [
  ["BFS takes from the frontier the place that…", ["is cheapest so far", "was added most recently", "is nearest the goal", "was added earliest"], 3, "A queue: first in, first out, so it searches in rings.",
   ["That is uniform-cost search.", "That is depth-first search.", "BFS has no idea where the goal is.", None]],
  ["On the drone map, BFS returned a 13-minute route although a 9-minute one exists. Why?", ["BFS counts flights, not minutes", "BFS made an arithmetic mistake", "The 9-minute route has a loop in it", "BFS stopped before reaching the goal"], 0, "BFS finds the fewest flights: D → M → C has two flights; the 9-minute route has four.",
   [None, "It counts flights correctly; it ignores minutes.", "D → B → F → H → C visits each place once.", "It stopped at the goal, as it should."]],
 ],
 "q3": [
  ["Uniform-cost search expands next the place with the lowest…", ["number of unvisited neighbours", "cost from the start so far", "estimated distance to the goal", "letter of the alphabet in its name"], 1, "g, the cost so far. That is why the first time it takes the goal off the frontier, the path is the cheapest.",
   ["Neighbours do not decide the order.", None, "It has no estimate of the distance left (that is Lesson 15).", "Names do not matter."]],
  ["In the lab, BFS returns 14 steps but cost 22, UCS 18 steps but cost 18. What explains it?", ["UCS is broken on this map", "Walls block the cheap route for BFS", "BFS counts steps, not mud cost", "DFS changed the map between runs"], 2, "The short path crosses two mud cells that cost 5 each instead of 1: 14 + 8 = 22.",
   ["UCS found the cheapest path, as it should.", "Walls affect both the same way.", None, "Each method runs on the same map."]],
 ],
 "final": [
  ["A search problem is defined by…", ["states, actions, start, goal test, costs", "a weight vector and a loss to lower", "a training set and a test set", "a transition and an emission table"], 0, "Those parts make a state space you can search.",
   [None, "That is a learning problem.", "That is evaluation, Lesson 9.", "That is an HMM, Lesson 13."]],
  ["The frontier is…", ["the goal state the search wants", "every state in the whole space", "states reached, not yet expanded", "the path found so far, step by step"], 2, "The search always takes its next state from the frontier.",
   ["The goal is what we are looking for.", "Most states are never reached.", None, "The path is rebuilt from notes at the end."]],
  ["Which method returns the fewest steps when all moves cost the same?", ["DFS", "BFS", "a random walk", "the first move tried"], 1, "BFS looks one step out, then two, so the first goal it takes is the closest.",
   ["DFS can return a long, wandering path.", None, "Random walks have no guarantee.", "That is not a search method."]],
  ["DFS uses little memory because…", ["it keeps one route and its side branches", "it skips the goal test to save space", "it is the same as BFS underneath", "it ignores walls, so it stores less"], 0, "It goes deep along one route and backs up, storing only that route and its untried side branches.",
   [None, "It still tests each state.", "BFS keeps a whole ring of places.", "It obeys the same moves."]],
  ["Uniform-cost search on a road map is also known as…", ["k-means", "gradient descent", "the Viterbi algorithm", "Dijkstra’s algorithm"], 3, "Cheapest-first expansion of a weighted graph.",
   ["k-means groups points, Lesson 11.", "That trains models, Lesson 4.", "Viterbi decodes HMMs, Lesson 13, though it shares the dynamic-programming idea.", None]],
  ["In uniform-cost search, the Clinic first appears at 13 minutes, then 12, then 9. When is its time final?", ["the first time it appears", "when taken off the frontier", "after every place has been expanded", "never: it can always improve"], 1, "Everything cheaper was taken first, so no cheaper route can turn up later.",
   ["A cheaper route may still be found.", None, "It can stop at the goal.", "Its time is final the moment it is taken."]],
  ["With branching factor 10, looking 10 moves ahead means roughly…", ["100 states (10 × 10)", "1,000 states", "10 billion states", "1 million states, 10⁶"], 2, "10¹⁰: hours of time and a terabyte of memory at a million states a second.",
   ["That is 10 × 10.", "That is 10³.", None, "That is depth 6."]],
  ["Iterative deepening repeats the shallow levels, yet costs only about 11% more than BFS for b = 10. Why?", ["Most states sit at the deepest level", "It skips the deepest level each round", "It uses a heuristic to cut rounds", "It runs its rounds in parallel"], 0, "100,000 of the 111,111 states are at depth 5, so repeating the rest is cheap.",
   [None, "It must reach the goal’s depth.", "It uses no estimate of the distance.", "It runs one round after another."]],
 ],
}

JS_STEP = r'''
const POS={D:[40,125],B:[150,45],M:[150,205],F:[285,45],H:[315,140],C:[410,125]};
const EDGES=[['D','B',2],['D','M',5],['B','F',4],['B','H',7],['M','C',8],['F','H',1],['H','C',2],['F','C',6]];
const SS=[
 ['Start','Only the Depot is on the frontier, at 0 minutes.','frontier: D 0',{},{D:0},[]],
 ['Take D (0)','Cheapest on the frontier. Add B at 0 + 2 and M at 0 + 5.','frontier: B 2 · M 5',{D:0},{B:2,M:5},[]],
 ['Take B (2)','Add F at 2 + 4 = 6 and H at 2 + 7 = 9.','frontier: M 5 · F 6 · H 9',{D:0,B:2},{M:5,F:6,H:9},[]],
 ['Take M (5)','Add C at 5 + 8 = 13.','frontier: F 6 · H 9 · C 13',{D:0,B:2,M:5},{F:6,H:9,C:13},[]],
 ['Take F (6)','H improves to 6 + 1 = 7; C improves to 6 + 6 = 12.','frontier: H <mark>7</mark> · C <mark>12</mark>',{D:0,B:2,M:5,F:6},{H:7,C:12},[]],
 ['Take H (7)','C improves again to 7 + 2 = 9.','frontier: C <mark>9</mark>',{D:0,B:2,M:5,F:6,H:7},{C:9},[]],
 ['Take C (9): goal','Follow the notes back: C from H, H from F, F from B, B from D.','<mark>D → B → F → H → C, 9 minutes</mark>',{D:0,B:2,M:5,F:6,H:7,C:9},{},['D','B','F','H','C']],
];
function draw(st){const [, , ,done,fr,path]=SS[st];let h='';
 const onp=(a,b)=>path.some((p,i)=>i&&((path[i-1]===a&&p===b)||(path[i-1]===b&&p===a)));
 for(const[a,b,w]of EDGES){const[x1,y1]=POS[a],[x2,y2]=POS[b],mx=(x1+x2)/2,my=(y1+y2)/2;
  h+=`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" style="stroke:${onp(a,b)?'var(--hot)':'var(--line)'};stroke-width:${onp(a,b)?5:2.5}"/><circle cx="${mx}" cy="${my}" r="10" style="fill:var(--bg)"/><text x="${mx}" y="${my+4}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--mute)">${w}</text>`}
 for(const k in POS){const[x,y]=POS[k],d=k in done,f=k in fr;
  h+=`<circle cx="${x}" cy="${y}" r="19" style="fill:${d?'var(--hot)':'var(--bg2)'};stroke:${f?'var(--acc)':'var(--ink)'};stroke-width:${f?3.5:1.5}"/><text x="${x}" y="${y+5}" text-anchor="middle" style="font:700 14px var(--f-body);fill:${d?'#fff':'var(--ink)'}">${k}</text>`;
  const v=d?done[k]:f?fr[k]:null;if(v!==null)h+=`<text x="${x}" y="${y-25}" text-anchor="middle" style="font:700 12px var(--f-mono);fill:${d?'var(--hot)':'var(--acc)'}">${v}</text>`}
 return h}
AM.stepper('ucsteps',{steps:SS.map(s=>[s[0],s[1],s[2]]),draw});
'''

JS_LAB = lab_js("gl", [["bfs", "Breadth-first"], ["dfs", "Depth-first"], ["ucs", "Uniform cost"]], "bfs")

LESSON = dict(
    num=14, slug="14-state-space-search", stage=3, stage_name="Search and classical planning", concept="search",
    title="State-space search: breadth-first, depth-first and uniform cost", short="State-space search",
    lede="How does a machine find a route, or the moves that solve a puzzle? You will write problems as states and actions, then search them three ways: in rings, by diving deep, and cheapest first, and see which path each one returns.",
    minutes=45, needs="needs only school maths",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB],
    notebook="lesson-14-state-space-search.ipynb",
    nb_intro="Now type it yourself. The notebook solves the jug puzzle with BFS and lists all 16 reachable states, runs BFS, DFS and uniform cost on the drone map, repeats the grid lab in Python, and measures how fast the number of states grows.",
    keyterms=[("state-space", "state space"), ("frontier", "frontier"), ("breadth-first-search", "breadth-first search"), ("depth-first-search", "depth-first search"), ("uniform-cost-search", "uniform-cost search"), ("branching-factor", "branching factor")],
    prev=("Lesson 13 · Hidden Markov models", "Stage 2’s last lesson; Viterbi already reused best partial answers.", "../13-hmm/"),
    next=("Lesson 15 · A* and heuristics", "Give the search a sense of direction.", "../15-a-star/"),
    next_text="Next, Lesson 15: A*, which adds an estimate of the distance still to go, so the search heads for the goal instead of spreading in every direction.",
    read='<a href="../../sources/#src-poole">Poole &amp; Mackworth, Artificial Intelligence: Foundations of Computational Agents</a>, chapter 3, sections 3.1 to 3.5 (problem solving as search, state spaces, graph searching, a generic searching algorithm, uninformed search strategies). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="States, actions and the frontier, then breadth-first, depth-first and uniform-cost search on one page. Prints on one sheet.",
    key_aria="the cost of reaching a neighbour is the cost of reaching this place plus the cost of the step",
    key=[(None, "g(neighbour)", "Cost so far", "of the neighbour"), ("=", "g(place)", "Cost so far", "of this place"), ("+", "cost(step)", "One step", "minutes, km, 1 per move")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Write a problem as a <a href="../../../glossary/#state-space">state space</a>: states, actions, a start, a goal test and costs. Every search keeps a <a href="../../../glossary/#frontier">frontier</a> and repeats: take one state off, stop if it is the goal, otherwise add its neighbours. The method is only <b>which state comes off next</b>.</p>'),
     dict(h="Three choices", body='<table><tr><td>BFS</td><td>queue: oldest first → fewest steps</td></tr><tr><td>DFS</td><td>stack: newest first → little memory, any path</td></tr><tr><td>Uniform cost</td><td>cheapest g first → cheapest path (Dijkstra)</td></tr></table>'),
     dict(h="Drone map, Depot to Clinic", body='<table><tr><td>BFS</td><td class="eq">D M C · 13 min</td></tr><tr><td>DFS</td><td class="eq">D B F C · 12 min</td></tr><tr><td>Uniform cost</td><td class="eq">D B F H C · 9 min</td></tr><tr><td>Jugs 3 L, 5 L</td><td>4 L in 6 moves, 16 states</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>BFS is a ripple from a stone in a pond.</li><li>DFS is a hand on one wall of a maze.</li><li>Uniform cost floods outward by travel time.</li><li>A state can be anything: jugs, tiles, packages, a plan.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Remember what you have done, or you go in circles.</li><li>About b<sup>d</sup> states for depth d: memory runs out first.</li><li>Uniform cost needs costs that are never negative.</li><li>Give DFS a depth limit on endless spaces.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>from collections import deque\nfrontier, came_from = deque([start]), {start: None}\nwhile frontier:\n    s = frontier.popleft()            # .pop() for DFS; heapq by cost for uniform cost\n    if s == goal: break\n    for t in neighbours(s):\n        if t not in came_from: came_from[t] = s; frontier.append(t)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the jug puzzle, "
          "three searches on the drone map, the grid lab in Python, and how fast search spaces grow. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The jug puzzle as a search problem\n\nA state is (small jug, big jug); the small jug holds 3 litres, the big one 5. The goal is 4 litres in the big jug."),
 ("code", "from collections import deque\n\ndef moves(s):\n    a, b = s\n    out = [(\"fill small\", (3, b)), (\"fill big\", (a, 5)), (\"empty small\", (0, b)), (\"empty big\", (a, 0))]\n    t = min(a, 5 - b); out.append((\"pour small into big\", (a - t, b + t)))\n    t = min(b, 3 - a); out.append((\"pour big into small\", (a + t, b - t)))\n    return [(name, t) for name, t in out if t != s]\n\nstart = (0, 0)\ncame_from = {start: None}\nqueue = deque([start]); expanded = 0\nwhile queue:\n    s = queue.popleft(); expanded += 1\n    if s[1] == 4:\n        break\n    for name, t in moves(s):\n        if t not in came_from:\n            came_from[t] = (s, name); queue.append(t)\n\nsteps = []\nwhile came_from[s]:\n    prev, name = came_from[s]; steps.insert(0, (name, s)); s = prev\nfor i, (name, s) in enumerate(steps, 1):\n    print(f\"{i}. {name:<20} -> {s}\")\nprint(\"states expanded:\", expanded)"),
 ("code", "# every state the jugs can reach\nseen = {start}; queue = deque([start])\nwhile queue:\n    s = queue.popleft()\n    for _, t in moves(s):\n        if t not in seen:\n            seen.add(t); queue.append(t)\nprint(len(seen), \"reachable states:\", sorted(seen))"),
 ("md", "## 2. Three searches on the drone map\n\nFlying minutes between places. Each search takes a different state off the frontier next."),
 ("code", "import heapq, itertools\nE = {(\"D\", \"B\"): 2, (\"D\", \"M\"): 5, (\"B\", \"F\"): 4, (\"B\", \"H\"): 7, (\"M\", \"C\"): 8, (\"F\", \"H\"): 1, (\"H\", \"C\"): 2, (\"F\", \"C\"): 6}\nG = {}\nfor (u, v), w in E.items():\n    G.setdefault(u, []).append((v, w)); G.setdefault(v, []).append((u, w))\nfor k in G:\n    G[k].sort()                                   # neighbours in alphabetical order\n\ndef bfs(s, goal):\n    par, q, order = {s: None}, deque([s]), []\n    while q:\n        u = q.popleft(); order.append(u)\n        if u == goal: break\n        for v, w in G[u]:\n            if v not in par: par[v] = u; q.append(v)\n    return order, par\n\ndef dfs(s, goal):\n    par, stack, order, done = {s: None}, [s], [], set()\n    while stack:\n        u = stack.pop()\n        if u in done: continue\n        done.add(u); order.append(u)\n        if u == goal: break\n        for v, w in reversed(G[u]):               # push in reverse so the first neighbour is on top\n            if v not in done: par[v] = u; stack.append(v)\n    return order, par\n\ndef ucs(s, goal):\n    tie = itertools.count(); pq = [(0, next(tie), s, None)]; par, order = {}, []\n    while pq:\n        g, _, u, p = heapq.heappop(pq)\n        if u in par: continue                     # an older, dearer entry for a place already done\n        par[u] = p; order.append(f\"{u}({g})\")\n        if u == goal: break\n        for v, w in G[u]:\n            if v not in par: heapq.heappush(pq, (g + w, next(tie), v, u))\n    return order, par\n\ndef path(par, goal):\n    p = [goal]\n    while par[p[0]] is not None: p.insert(0, par[p[0]])\n    return p\nminutes = lambda p: sum(E.get((a, b), E.get((b, a))) for a, b in zip(p, p[1:]))\n\nfor f in (bfs, dfs, ucs):\n    order, par = f(\"D\", \"C\"); p = path(par, \"C\")\n    print(f\"{f.__name__}: taken {' '.join(order)} | path {' -> '.join(p)} | {minutes(p)} minutes\")"),
 ("md", "## 3. The grid lab in Python\n\nThe same map as the lesson page: `#` wall, `~` mud (costs 5 to enter), `.` free (costs 1). Neighbours are tried up, right, down, left."),
 ("code", "ROWS = [\".......~~...\",\n        \"...#...~~...\",\n        \".S.#...~~...\",\n        \"...#...~~.G.\",\n        \"...#...~~...\",\n        \".......~~...\",\n        \"...####~~...\",\n        \"............\"]\ngrid = [list(r) for r in ROWS]\nfind = lambda ch: next((r, c) for r, row in enumerate(grid) for c, x in enumerate(row) if x == ch)\nSTART, GOAL = find(\"S\"), find(\"G\")\nstep_cost = lambda v: 5 if grid[v[0]][v[1]] == \"~\" else 1\n\ndef nbrs(u):\n    for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:\n        r, c = u[0] + dr, u[1] + dc\n        if 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] != \"#\":\n            yield (r, c)\n\ndef grid_search(kind):\n    tie = itertools.count(); expanded = 0\n    if kind == \"bfs\":\n        par = {START: None}; q = deque([START])\n        while q:\n            u = q.popleft(); expanded += 1\n            if u == GOAL: break\n            for v in nbrs(u):\n                if v not in par: par[v] = u; q.append(v)\n    elif kind == \"dfs\":\n        par = {START: None}; stack = [START]; done = set()\n        while stack:\n            u = stack.pop()\n            if u in done: continue\n            done.add(u); expanded += 1\n            if u == GOAL: break\n            for v in reversed(list(nbrs(u))):\n                if v not in done: par[v] = u; stack.append(v)\n    else:\n        pq = [(0, next(tie), START, None)]; par = {}\n        while pq:\n            g, _, u, p = heapq.heappop(pq)\n            if u in par: continue\n            par[u] = p; expanded += 1\n            if u == GOAL: break\n            for v in nbrs(u):\n                if v not in par: heapq.heappush(pq, (g + step_cost(v), next(tie), v, u))\n    p = [GOAL]\n    while par[p[0]] is not None: p.insert(0, par[p[0]])\n    return expanded, p\n\nfor kind in (\"bfs\", \"dfs\", \"ucs\"):\n    expanded, p = grid_search(kind)\n    print(f\"{kind}: expanded {expanded:>3} | {len(p) - 1} steps | cost {sum(step_cost(v) for v in p[1:])}\")\n\nexpanded, p = grid_search(\"ucs\")\nfor v in p[1:-1]: grid[v[0]][v[1]] = \"*\"\nprint(\"\\n\".join(\"\".join(r) for r in grid))\ngrid = [list(r) for r in ROWS]"),
 ("md", "## 4. How fast search spaces grow\n\nAbout b to the power d states for branching factor b and depth d, at a million states a second and 100 bytes each. Then iterative deepening’s extra work."),
 ("code", "for d in (6, 8, 10, 12):\n    n = 10 ** d\n    print(f\"b = 10, depth {d:>2}: {n:>16,} states | {n / 1e6:>12,.0f} seconds | {n * 100 / 1e9:>10,.1f} GB\")\nb, d = 10, 5\nbfs_states = sum(b ** k for k in range(d + 1))\nids_states = sum((d + 1 - k) * b ** k for k in range(d + 1))\nprint(f\"\\nBFS to depth 5: {bfs_states:,} | iterative deepening: {ids_states:,} | extra {ids_states / bfs_states - 1:.1%}\")"),
 ("md", "## Try changing this\n\n- Ask the jugs for 1 litre in the big jug, or use jugs of 4 and 9 litres to measure 6. Is there always an answer?\n- On the drone map, change Hill to Clinic from 2 to 6 minutes. Which route does uniform cost pick now?\n- In the grid, block the bottom row with a wall in column 7. What do the three searches return?\n- Write iterative deepening: DFS with a depth limit, called with limits 0, 1, 2 and so on."),
]

F = "../lessons/14-state-space-search/"
TERMS = [
 dict(id="state-space", name="State space", also="search space, state graph", defn="All the states a problem can be in, joined by the actions that move between them. Solving the problem means finding a path from the start state to a goal state.",
      phys="The 16 ways two jugs of 3 and 5 litres can be filled, or the places a drone can fly between.", first=(F + "#problem", "Lesson 14 · 1 A search problem"), rel=["frontier", "breadth-first-search", "branching-factor"]),
 dict(id="frontier", name="Frontier", also="open list, fringe", defn="The states a search has reached but not yet expanded. Every search method takes its next state from the frontier; they differ only in which one.",
      phys="The places a drone planner has found a route to but has not yet looked beyond.", first=(F + "#frontier", "Lesson 14 · 2 The frontier"), rel=["state-space", "uniform-cost-search"]),
 dict(id="breadth-first-search", name="Breadth-first search", also="BFS", defn="Search that takes the oldest state off the frontier (a queue), so it explores in rings by number of steps and finds the path with the fewest steps.",
      phys="A ripple spreading from a stone: the jug puzzle solved in the fewest moves, 6.", first=(F + "#bfs", "Lesson 14 · 3 Breadth-first"), rel=["depth-first-search", "uniform-cost-search", "frontier"]),
 dict(id="depth-first-search", name="Depth-first search", also="DFS", defn="Search that takes the newest state off the frontier (a stack), so it follows one route as deep as it goes before backing up. It uses little memory but returns any path, not the best.",
      phys="A person in a maze keeping a hand on one wall.", first=(F + "#dfs", "Lesson 14 · 4 Depth-first"), rel=["breadth-first-search", "frontier"]),
 dict(id="uniform-cost-search", name="Uniform-cost search", also="Dijkstra’s algorithm, cheapest-first search", defn="Search that takes the state with the lowest cost from the start off the frontier, so the first time it takes the goal, the path is the cheapest. Costs must not be negative.",
      phys="The 9-minute Depot to Clinic route over four flights, beating a 13-minute route over two.", first=(F + "#ucs", "Lesson 14 · 5 Uniform cost"), rel=["breadth-first-search", "frontier", "state-space"]),
 dict(id="branching-factor", name="Branching factor", also="b", defn="The number of actions available in a typical state. Searching d steps deep reaches about b to the power d states, which is why search gets hard quickly.",
      phys="With 10 moves a turn, looking 10 turns ahead means about 10 billion states.", first=(F + "#compare", "Lesson 14 · 7 Which one when"), rel=["state-space", "breadth-first-search"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l14_yt.py"))
