"""Stage 3 project · Plan a delivery round. Reference run on the course machine (pure Python), Dec 24 2026:
10 x 10 map; A* distances D-A 23, D-B 9, D-C 24, A-B 14, A-C 11, B-C 15, all equal to breadth-first; A* from D to C
expands 52 cells. Round planner (uniform cost over (place, collected, carrying, battery)): no limits 58 (B, A, C, D);
carry 2: 76 (B, D, A, C, D); carry 2 and battery 50: 94 (B, A, D, C, D); 26 to 30 states expanded."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

L14, L15, L17 = "../../lessons/14-state-space-search/", "../../lessons/15-a-star/", "../../lessons/17-classical-planning/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>A planner for one delivery drone. It finds the shortest legal route between any two places on a small map with <a href="{L15}">A*</a>, then plans the whole round: collect three parcels and bring them home, carrying at most two at a time and never flying further than the battery allows.</p>
  <p>The second part is the interesting one. The round is a search over plans, not over map cells: each state says where the drone is, what it has collected, what it is carrying and how much battery is left. That is the same move as <a href="{L17}">classical planning</a>, and it is the core of every agent that has to choose an order of actions under limits. A checker at the end makes sure no plan breaks a rule, the habit Stage 10 builds on.</p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> breadth-first and uniform-cost search (Lesson 14), A* and heuristics (Lesson 15), states and actions (Lesson 17).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. Plain Python; no packages.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Moves:</b> the cells the drone can reach in one step, avoiding the no-fly cells marked <code>#</code>.</li>
   <li><b>A*:</b> the shortest route between two cells, with the Manhattan distance as the estimate; checked against breadth-first search.</li>
   <li><b>Distances:</b> a table of route lengths between the depot and the three pickups.</li>
   <li><b>The round:</b> uniform-cost search over states (place, collected, carrying, battery left), with a rule that the drone only flies somewhere it can still get home from.</li>
   <li><b>Check it:</b> a function that replays any plan and rejects one that overloads the drone, runs the battery flat or leaves a parcel behind.</li>
   <li><b>Price the rules:</b> the best round with no limits, with a carrying limit, and with both.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>Your A* distances match breadth-first search for every pair of places.</li>
   <li>Your planner returns a plan for each setting, and your checker accepts it.</li>
   <li>The checker rejects a plan that breaks each rule, one rule at a time.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>With no limits the best round is 58 steps: B, A, C, then home. Carrying two at a time it becomes 76 (B, home, A, C, home), and with a battery that lasts 50 steps it becomes 94 (B and A, home to recharge, then C alone), because A and C together are a 58-step trip. Each search looked at fewer than 31 states, since there are only three parcels; with ten it would be thousands, which is why Lesson 15’s heuristics and Lesson 17’s relaxed estimates matter.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Add a fourth and fifth parcel. How many states does the round planner expand now?</li>
   <li>Give the round planner an A* estimate: the distance to the farthest parcel still out and back. Is it ever too high?</li>
   <li>Make the battery a real number of minutes, with wind making some cells cost 2.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

MAPCELL = '''import heapq, itertools
from collections import deque

# D is the depot; A, B and C are pickups; # is a no-fly cell
MAP = """
D....#....
.##..#.##.
.#...#..#A
.#.###..#.
...#....#.
##.#.##...
...#..#.##
.#B...#...
.#####..#.
.......#.C
""".split()
ROWS, COLS = len(MAP), len(MAP[0])
WHERE = {ch: (r, c) for r, row in enumerate(MAP) for c, ch in enumerate(row) if ch not in ".#"}
print(ROWS, "x", COLS, "map; places:", WHERE)'''

STEPS = [
("moves",
 "Complete `moves`: the cells one step up, down, left or right that are on the map and not a no-fly cell.",
'''def moves(cell):
    r, c = cell
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        open_cell = ...              # True if (rr, cc) is inside the map and MAP[rr][cc] is not "#"
        if open_cell is True:
            out.append((rr, cc))
    return out

print(moves(WHERE["D"]), moves((2, 2)))''',
'''try:
    a = sorted(moves((0, 0))); b = sorted(moves((2, 2))); c = sorted(moves((9, 9)))
    if a == [(0, 1), (1, 0)] and b == [(2, 3), (3, 2)] and c == [(8, 9), (9, 8)]:
        print("Right: the depot can go right or down; corners and walls cut the choices. Every search below is built on this one function.")
    else:
        print(f"Not yet: from (0, 0) got {a}, expected [(0, 1), (1, 0)]. open_cell = 0 <= rr < ROWS and 0 <= cc < COLS and MAP[rr][cc] != '#'.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. open_cell = 0 <= rr < ROWS and 0 <= cc < COLS and MAP[rr][cc] != '#'.")''',
'''def moves(cell):
    r, c = cell
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        open_cell = 0 <= rr < ROWS and 0 <= cc < COLS and MAP[rr][cc] != "#"
        if open_cell is True:
            out.append((rr, cc))
    return out'''),
("astar",
 "Complete A*: the queue is ordered by f = g + h, the steps so far plus the Manhattan estimate to the goal. Then compare with breadth-first search, which knows nothing about the goal.",
'''def astar(start, goal):
    h = lambda x: abs(x[0] - goal[0]) + abs(x[1] - goal[1])
    tie = itertools.count()
    queue = [(h(start), next(tie), 0, start)]
    best, expanded = {start: 0}, 0
    while queue:
        f, _, g, cell = heapq.heappop(queue)
        if g > best[cell]:
            continue                 # an older, longer way to this cell
        expanded += 1
        if cell == goal:
            return g, expanded
        for nxt in moves(cell):
            if g + 1 < best.get(nxt, float("inf")):
                best[nxt] = g + 1
                heapq.heappush(queue, (g + 1 + ..., next(tie), g + 1, nxt))   # g + 1 plus the estimate h for nxt
    return None, expanded

def bfs_steps(start, goal):
    dist, queue = {start: 0}, deque([start])
    while queue:
        cell = queue.popleft()
        for nxt in moves(cell):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist.get(goal)

print("A*, depot to C:", astar(WHERE["D"], WHERE["C"]), "| breadth-first:", bfs_steps(WHERE["D"], WHERE["C"]))''',
'''try:
    ok = all(astar(WHERE[a], WHERE[b])[0] == bfs_steps(WHERE[a], WHERE[b]) for a in "DABC" for b in "DABC")
    g, ex = astar(WHERE["D"], WHERE["C"])
    if ok and g == 24 and ex < 70:
        print(f"Right: 24 steps, the same as breadth-first for every pair, and A* expanded only {ex} of the {sum(r.count('.') for r in MAP) + 4} open cells on the way to C.")
    else:
        print(f"Not yet: depot to C gave {g}, expected 24. The priority is g + 1 + h(nxt): replace the ... with h(nxt).")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with h(nxt).")''',
'''def astar(start, goal):
    h = lambda x: abs(x[0] - goal[0]) + abs(x[1] - goal[1])
    tie = itertools.count()
    queue = [(h(start), next(tie), 0, start)]
    best, expanded = {start: 0}, 0
    while queue:
        f, _, g, cell = heapq.heappop(queue)
        if g > best[cell]:
            continue                 # an older, longer way to this cell
        expanded += 1
        if cell == goal:
            return g, expanded
        for nxt in moves(cell):
            if g + 1 < best.get(nxt, float("inf")):
                best[nxt] = g + 1
                heapq.heappush(queue, (g + 1 + h(nxt), next(tie), g + 1, nxt))
    return None, expanded'''),
("distances",
 "The round planner only needs route lengths between the four places. Build `DIST[(x, y)]` for every pair with your A*.",
'''PLACES = "DABC"
DIST = {}
for x in PLACES:
    for y in PLACES:
        DIST[(x, y)] = ...           # the A* route length from x to y

print({k: v for k, v in DIST.items() if k[0] < k[1]})''',
'''try:
    want = {("A", "B"): 14, ("A", "C"): 11, ("A", "D"): 23, ("B", "C"): 15, ("B", "D"): 9, ("C", "D"): 24}
    if all(DIST[k] == v and DIST[k[::-1]] == v for k, v in want.items()) and DIST[("D", "D")] == 0:
        print("Right: B is close to the depot, A and C are far but close to each other. You can already guess part of the best round.")
    else:
        print(f"Not yet: DIST[('D', 'A')] is {DIST.get(('D', 'A'))}, expected 23. DIST[(x, y)] = astar(WHERE[x], WHERE[y])[0].")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with astar(WHERE[x], WHERE[y])[0].")''',
'''PLACES = "DABC"
DIST = {}
for x in PLACES:
    for y in PLACES:
        DIST[(x, y)] = astar(WHERE[x], WHERE[y])[0]'''),
("round",
 "Plan the whole round with uniform-cost search over states (place, collected, carrying, battery left). Flying home unloads and recharges. Complete the rule for flying to a pickup: there is room to carry it, and after getting there the battery can still reach home.",
'''def plan_round(capacity=2, battery=10**6):
    start = ("D", frozenset(), 0, battery)
    tie = itertools.count()
    queue = [(0, next(tie), start, [])]
    seen, expanded = set(), 0
    while queue:
        cost, _, state, plan = heapq.heappop(queue)
        if state in seen:
            continue
        seen.add(state); expanded += 1
        at, got, carrying, left = state
        if at == "D" and len(got) == 3 and carrying == 0:
            return cost, plan, expanded
        for p in "ABC":
            if p in got:
                continue
            d = DIST[(at, p)]
            if ...:                  # room for one more, and left - d is still enough to fly from p home
                heapq.heappush(queue, (cost + d, next(tie), (p, got | {p}, carrying + 1, left - d), plan + [p]))
        if at != "D" and left >= DIST[(at, "D")]:
            heapq.heappush(queue, (cost + DIST[(at, "D")], next(tie), ("D", got, 0, battery), plan + ["D"]))
    return None, None, expanded

print("no limits:", plan_round(capacity=3))''',
'''try:
    a = plan_round(capacity=3); b = plan_round(capacity=2); c = plan_round(capacity=2, battery=50)
    if a[0] == 58 and b[0] == 76 and c[0] == 94:
        print(f"Right: {a[1]} for 58 steps; carrying two at a time {b[1]} for 76; with a 50-step battery {c[1]} for 94. Each search expanded about 30 states.")
    else:
        print(f"Not yet: got {a[0]}, {b[0]}, {c[0]}, expected 58, 76, 94. The rule is carrying < capacity and left - d >= DIST[(p, 'D')].")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first. The rule is carrying < capacity and left - d >= DIST[(p, 'D')].")''',
'''def plan_round(capacity=2, battery=10**6):
    start = ("D", frozenset(), 0, battery)
    tie = itertools.count()
    queue = [(0, next(tie), start, [])]
    seen, expanded = set(), 0
    while queue:
        cost, _, state, plan = heapq.heappop(queue)
        if state in seen:
            continue
        seen.add(state); expanded += 1
        at, got, carrying, left = state
        if at == "D" and len(got) == 3 and carrying == 0:
            return cost, plan, expanded
        for p in "ABC":
            if p in got:
                continue
            d = DIST[(at, p)]
            if carrying < capacity and left - d >= DIST[(p, "D")]:
                heapq.heappush(queue, (cost + d, next(tie), (p, got | {p}, carrying + 1, left - d), plan + [p]))
        if at != "D" and left >= DIST[(at, "D")]:
            heapq.heappush(queue, (cost + DIST[(at, "D")], next(tie), ("D", got, 0, battery), plan + ["D"]))
    return None, None, expanded'''),
("check",
 "Never trust a plan you did not check. Replay it from the depot and return the reason it fails, or \"ok\". Complete the battery rule.",
'''def check_plan(plan, capacity=2, battery=50):
    at, carrying, left, got = "D", 0, battery, set()
    for step in plan:
        left -= DIST[(at, step)]
        if ...:                      # the battery has gone below zero
            return f"battery flat on the way to {step}"
        if step == "D":
            carrying, left = 0, battery
        else:
            if step in got:
                return f"{step} collected twice"
            carrying += 1; got.add(step)
            if carrying > capacity:
                return f"carrying {carrying} at {step}"
        at = step
    if got != {"A", "B", "C"} or at != "D":
        return "round not finished"
    return "ok"

print(check_plan(["B", "A", "D", "C", "D"]), "|", check_plan(["A", "C", "D", "B", "D"]))''',
'''try:
    cases = [check_plan(["B", "A", "D", "C", "D"]), check_plan(["A", "C", "D", "B", "D"]), check_plan(["B", "A", "C", "D"], battery=999),
             check_plan(["B", "D", "A", "D"], battery=999), check_plan(["B", "A", "C", "D"], capacity=3, battery=999)]
    if cases == ["ok", "battery flat on the way to D", "carrying 3 at C", "round not finished", "ok"]:
        print("Right: each broken rule gets its own reason. A, C and home is a 58-step trip, more than the battery holds, and the checker says where it would run out.")
    else:
        print(f"Not yet: got {cases}. The battery test is left < 0.")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with left < 0.")''',
'''def check_plan(plan, capacity=2, battery=50):
    at, carrying, left, got = "D", 0, battery, set()
    for step in plan:
        left -= DIST[(at, step)]
        if left < 0:
            return f"battery flat on the way to {step}"
        if step == "D":
            carrying, left = 0, battery
        else:
            if step in got:
                return f"{step} collected twice"
            carrying += 1; got.add(step)
            if carrying > capacity:
                return f"carrying {carrying} at {step}"
        at = step
    if got != {"A", "B", "C"} or at != "D":
        return "round not finished"
    return "ok"'''),
("price",
 "What does each rule cost? Plan the round under each setting, check every plan, and work out the extra steps compared with no limits.",
'''SETTINGS = [("no limits", 3, 10**6), ("carry 2", 2, 10**6), ("carry 2, battery 50", 2, 50)]

results = [(name,) + plan_round(cap, bat)[:2] + (check_plan(plan_round(cap, bat)[1], cap, bat),) for name, cap, bat in SETTINGS]
free = results[0][1]
extra = ...                          # for each result, its cost minus the no-limits cost
print("\\n".join(f"{name:<22} {cost} steps (+{more}) | {plan} | checker: {verdict}" for (name, cost, plan, verdict), more in zip(results, extra)))''',
'''try:
    if list(extra) == [0, 18, 36] and all(r[3] == "ok" for r in results):
        print("Right: the carrying limit costs 18 steps and the battery another 18. Knowing the price of each rule is how you decide which one to change: a bigger basket or a bigger battery.")
    else:
        print(f"Not yet: got {extra}, expected [0, 18, 36]. extra = [cost - free for _, cost, _, _ in results].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with [cost - free for _, cost, _, _ in results].")''',
'''extra = [cost - free for _, cost, _, _ in results]'''),
]

NB_TOP = ("An optional project for the end of Stage 3, with no marks. Six steps, each with a check that explains what went wrong and a folded answer. "
          "Plain Python with no packages, so it runs in your browser, in Colab or offline.")

NOTEBOOK = [("md", "## The map\n\nA 10 x 10 grid: the depot D, three pickups A, B and C, and no-fly cells marked `#`. Change it later and run everything again."),
            ("code", MAPCELL)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nA summary of your planner. Then try the ideas on the project page: more parcels, an estimate for the round planner, or wind."),
    ("code", '''try:
    for name, cost, plan, verdict in results:
        print(f"{name}: {plan}, {cost} steps, {verdict}")
except NameError as e:
    print("Not finished yet:", e)'''),
]

LESSON = dict(
    num=3, slug="stage-3-delivery-round", stage=3, stage_name="Search and classical planning", concept="search",
    title="Plan a delivery round", short="Plan a delivery round",
    lede="An A* route over a small map, then a planner that orders three pickups for one drone that can carry two parcels and has a limited battery, and a checker that catches any plan that breaks a rule.",
    minutes=120, needs="after Stage 3 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-3-delivery-round.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. Plain Python, no packages.",
    pip="jupyterlab",
    nb_intro="Six steps from a single move to a checked plan for the whole round. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("a-star", "A*"), ("heuristic", "heuristic"), ("uniform-cost-search", "uniform-cost search"), ("state-space", "state space")],
    prev=("Lesson 18 · Game search", "The last lesson of Stage 3.", "../../lessons/18-game-search-mcts/"),
    next=("Lesson 19 · The neuron", "Stage 4 starts here.", "../../lessons/19-neuron/"),
    next_text="On to Stage 4, where the rules are no longer written by you but learned from data by a network.",
    read='<a href="../../lessons/14-state-space-search/">Lesson 14</a>, <a href="../../lessons/15-a-star/">Lesson 15</a> and <a href="../../lessons/17-classical-planning/">Lesson 17</a>.',
)
