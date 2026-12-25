"""Lesson 48 · Motion planning: grids, RRT and trajectories.
Experiment (course machine, pure Python, /home/user/s8/l48/exp.py with world.py): a 20 x 20 m field, start (1, 1), goal (19, 19), three
walls and three round obstacles; the third wall has a 0.5 m gap and a 1.4 m gap. The drone has a 0.3 m radius. The narrow gap is open to a
point and closed to the drone. Grid A* (8 neighbours) on the inflated field: 1.0 m cells find no path (the wide gap is lost between cells);
0.5 m: 44.85 m, 656 cells expanded, 4.8 ms; 0.25 m: 43.35 m, 20.6 ms; 0.1 m: 42.90 m, 17,494 cells, 130 ms. A point at 0.25 m: 40.45 m
(through the narrow gap). RRT (1 m steps, 10% goal bias), 20 seeds: 20 of 20 found a path, 49.9 to 60.4 m (median 54.4), median 44 ms and
383 nodes, worst 123 ms. Shortcut smoothing (200 tries): 42.5 to 47.3 m (median 44.9), corners 54 to 6 (medians). Flying time with a stop at
every corner sharper than 10 degrees (3 m/s, 2 m/s^2): RRT raw 68 s, shortcut 24.8 s (medians, 44 and 6 stops); 0.5 m grid path 37.8 s with 19 stops,
shortcut 23.8 s with 6 stops, 41.67 m. Reading: LaValle, Planning Algorithms, chapter 5, Sampling-Based Motion Planning (title checked);
Lynch and Park, Modern Robotics, chapters 9 and 10, Trajectory Generation and Motion Planning (titles checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l48_results.json")))
GR = R["grid"]; RS = R["rrt_sum"]; GF = R["grid_fly"]

def f(v, d=1): return f"{v:.{d}f}".replace("-", "−")

S = []
S.append(dict(id="why", toc="Where to go", h2="From “where am I” to “how do I get there”", body=f'''
  <p>The drone can now say where it is (Lesson 45), hold a height (Lesson 46) and trust its sensors (Lesson 47). The next question is where to fly. Given a map with walls and trees, find a route from here to there that does not hit anything, and that the drone can actually fly. That is <a href="{G}motion-planning">motion planning</a>.</p>
  <p>You met its simplest form in Lesson 15: A* on a road map. A drone has no roads; it can be anywhere in the air. Our running example is a 20 × 20 m yard: start in one corner, goal in the opposite one, three walls and three round obstacles between them. The last wall has two gaps, one 0.5 m wide and one 1.4 m wide.</p>
  <p>Two families of planner solve this. <b>Grid planners</b> cut the space into squares and search them, the A* you know. <b>Sampling planners</b> throw random points into the space and grow a tree of safe moves. Both need a first step that is easy to forget: the drone is not a point.</p>
'''))

S.append(dict(id="cspace", toc="The drone is not a point", h2="The drone is not a point: configuration space", body=f'''
  <p>Our drone is 0.6 m across, a radius of 0.3 m around its centre. Checking “does the whole drone fit here?” for every shape is awkward. The standard trick swaps the problem round: grow every obstacle by the drone’s radius, and then treat the drone as a single point. The grown map is the <a href="{G}configuration-space">configuration space</a> (C-space): the set of places the drone’s <i>centre</i> can be.</p>
  <p>You do this when you push a trolley through a shop: you do not think about the trolley’s corners, you just keep half a trolley’s width from the shelves. In our yard it changes the answer. The 0.5 m gap is open to a point (checked: {"open" if R["gap_point_free"]["point"] else "closed"}), but grown by 0.3 m on each side it closes (checked for the drone: {"open" if R["gap_point_free"]["drone"] else "closed"}). A point could fly a {f(R["grid_point_len"],2)} m route through it; the drone has to use the wide gap.</p>
  <p>For a drone the C-space is just position, so it looks like the map. For a robot arm with six joints it is six-dimensional (one axis per joint angle) and impossible to draw, which is where sampling planners earn their keep.</p>
'''))

S.append(dict(id="grid", toc="Grid search", h2="Grid planning: A* on squares", body=f'''
  <p>Cut the yard into square cells, mark every cell whose centre lies in grown obstacle as blocked, and run A* (Lesson 15) between the start cell and the goal cell, allowing the eight neighbouring moves. The heuristic is the straight-line distance, which never overestimates, so A* returns the shortest path <i>on the grid</i>. How fine should the cells be? Measured:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>cell size</th><th>cells</th><th>path</th><th>cells looked at</th><th>time</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{k} m</td><td class="num">{v["cells"]:,}</td><td class="num">{(f(v["length"],2) + " m") if v["found"] else "none found"}</td><td class="num">{v["expanded"]:,}</td><td class="num">{v["ms"]} ms</td></tr>' for k, v in GR.items())}
  </tbody></table></div>
  <p>Two lessons sit in that table. At 1 m the planner says there is <b>no path</b>, although there is one: the 1.4 m gap, shrunk to 0.8 m by the drone’s radius, falls between cell centres. A grid can only see what its cells can resolve. And each halving of the cell size quadruples the cells and costs about four to six times the time, for a path only a few per cent shorter. The paths stay a little long because they can only turn in steps of 45°.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("rrtsteps", "Worked example: how an RRT grows",
    "One step of a rapidly exploring random tree. Press Play, or use Back and Next.",
    "Step-through of RRT: pick a random point, find the nearest node of the tree, step one metre towards it, keep the step if it is clear", viewbox="0 0 420 320")

S.append(dict(id="rrt", toc="RRT", h2="Sampling: the rapidly exploring random tree", body=f'''
  <p>A grid fills all of space with cells, most of them never needed. A <a href="{G}rrt">rapidly exploring random tree</a> (RRT) only looks where it goes. It starts with a tree holding just the start point, and repeats four steps:</p>
  <ol>
   <li>Pick a random point in the yard (one time in ten, pick the goal itself, to pull the tree towards it).</li>
   <li>Find the tree’s node nearest to that point.</li>
   <li>Step from that node 1 m towards the point.</li>
   <li>If the straight line of that step is clear of grown obstacles, add it to the tree.</li>
  </ol>
  {STEPS}
  <p>It works like a plant’s roots finding their way through stony soil: random tries, keep the ones that get through. Because the random points land mostly in big empty areas, the tree grows fastest into unexplored space, which is the “rapidly exploring” part. Measured over 20 random seeds on our yard: {RS["found"]} of {RS["of"]} found a path, in a median of {RS["ms_med"]:.0f} ms (worst {RS["ms_max"]:.0f} ms), with about {RS["nodes_med"]:.0f} nodes. But the paths wander: {f(RS["len_min"])} to {f(RS["len_max"])} m (median {f(RS["len_med"])}), against about 43 m on the fine grid, and full of small zig-zags.</p>
  <p>RRT gives up optimality for reach. It finds <i>a</i> path quickly in spaces too big to grid, and the same code works for a six-joint arm. Variants such as RRT* keep improving the path as they run.</p>
'''))

S.append(dict(id="smooth", toc="Smoothing and flying", h2="From a path to something a drone can fly", body=f'''
  <p>A planner’s path is a list of points. Flying it is another matter: a drone that turns sharply must slow down and nearly stop, then speed up again. Every corner costs time and battery. Two steps fix most of it.</p>
  <p><b>Shortcutting.</b> Pick two points on the path at random; if the straight line between them is clear, cut out everything in between. Two hundred tries took the RRT paths from a median of {f(RS["len_med"])} m to {f(RS["short_med"])} m ({f(RS["short_min"])} to {f(RS["short_max"])} m) and from {RS["corners"]:.0f} corners to {RS["corners_short"]:.0f}. The same on the 0.5 m grid path gave {f(GF["short_len"],2)} m, shorter than the finest grid, because the cut lines can run at any angle.</p>
  <p><b>Timing the flight.</b> Suppose our drone flies at most 3 m/s, speeds up or slows down at 2 m/s², and stops at any turn sharper than 10°. Then:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>path</th><th>stops</th><th>time to fly</th></tr></thead><tbody>
   <tr><td>RRT as planned (median)</td><td class="num">{RS["stops"]:.0f}</td><td class="num">{f(RS["t_raw"])} s</td></tr>
   <tr><td>RRT shortcut (median)</td><td class="num">{RS["stops_short"]:.0f}</td><td class="num">{f(RS["t_short"])} s</td></tr>
   <tr><td>0.5 m grid as planned</td><td class="num">{GF["raw_stops"]}</td><td class="num">{f(GF["raw"])} s</td></tr>
   <tr><td>0.5 m grid shortcut</td><td class="num">{GF["short_stops"]}</td><td class="num">{f(GF["short"])} s</td></tr>
  </tbody></table></div>
  <p>How each time is worked out: between two stops the drone speeds up for 1.5 s (covering 2.25 m), cruises at 3 m/s, and brakes for 1.5 s, so a straight run of L metres takes L ÷ 3 + 1.5 s. A run shorter than 4.5 m never reaches 3 m/s: it speeds up for half the way and brakes for the other half, 2 × √(L ÷ 2) s. The first RRT path after shortcutting, {f(R["timing_example"]["length"],2)} m with 6 stops, splits into seven runs of 10.5, 4.1, 9.4, 2.7, 12.5, 0.5 and 5.1 m; adding up their times gives {f(R["timing_example"]["t"],1)} s. If every run were longer than 4.5 m it would be 44.85 ÷ 3 + 7 × 1.5 = 25.5 s; the short runs save time because they never need the full speed-up and braking. (A step-by-step simulation of the same speed limits gives {f(R["timing_example"]["t_numeric"],1)} s.)</p>
  <p>The path length hardly matters next to the number of stops. Real drones go one step further and replace the corners by smooth curves, a <a href="{G}trajectory">trajectory</a>: a position for every instant, with speeds and accelerations the motors can deliver. Lesson 46’s controller then follows it.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Planning lab", h2="Try it: plan through the yard", body='''
  <p>The same yard in your browser. Grey is the obstacles, light grey their growth by the drone’s radius.</p>
  <div class="ctl"><label for="mres">Grid cell</label><select id="mres"><option value="1">1.0 m</option><option value="0.5" selected>0.5 m</option><option value="0.25">0.25 m</option></select>
   <label for="mrad">Drone radius</label><input type="range" id="mrad" min="0" max="0.6" step="0.05" value="0.3"><output id="mrado" class="num">0.30 m</output></div>
  <div class="ctl"><button id="mgrid" class="pri">Plan on the grid (A*)</button><button id="mrrt">Grow an RRT (new seed)</button><label><input type="checkbox" id="mcut" checked> shortcut the path</label></div>
  <svg id="myard" viewBox="0 0 400 400" width="400" role="img" aria-label="The yard with obstacles, the planned path and the RRT"></svg>
  <div class="res" id="mres2" aria-live="polite"></div>
  <ol class="try">
   <li>Set the radius to 0 and plan on the grid. Which gap does the path use now?</li>
   <li>Choose 1.0 m cells with a radius of 0.3 m. Why does A* find nothing?</li>
   <li>Grow five RRTs. How much do the raw paths differ, and how much after the shortcut?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: grids grow, trees do not", body=f'''
  <ul>
   <li><b>Grids in 3D.</b> The same yard 10 m high at 0.1 m cells is 4,000,000 cells, a hundred times the 2D grid that already took {GR["0.1"]["ms"]:.0f} ms in Python. On a small companion computer, plan in 2D or at coarse 3D cells and refine only near the drone.</li>
   <li><b>RRT barely cares about dimension</b> in this sense: its cost is in collision checks along its steps, not in cells. That is why arms with six or seven joints are planned by sampling.</li>
   <li><b>Collision checks dominate.</b> Most of RRT’s {RS["ms_med"]:.0f} ms went on checking points along each 1 m step against every obstacle. Real planners store obstacles in a structure that answers “anything near here?” quickly (a k-d tree or an octree), the same idea as the vector indexes of Stage 9.</li>
   <li>All times are pure Python on the course machine (an Intel Xeon at 2.10 GHz); a small board will be slower, compiled planners much faster, and the ratios between methods hold.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where motion planning is used", body='''
  <ul>
   <li><b>Drones:</b> plan around buildings and no-fly zones on a coarse map, then replan locally as the depth camera sees new obstacles.</li>
   <li><b>Warehouse robots and robot vacuums:</b> grid planners on a map of the floor.</li>
   <li><b>Robot arms:</b> sampling planners in joint space (the open MoveIt framework for ROS uses the OMPL library of RRT-family planners), then smoothing.</li>
   <li><b>Cars:</b> lane-level graphs for the route, sampling and optimisation for the next few seconds of driving.</li>
  </ul>
  <p>Two cautions. A plan is only as safe as its map: an obstacle the map lacks, or a radius set too small, and the path goes straight through it, so add a margin and keep sensing in flight. And “no path found” from a coarse grid does not mean there is no path; refine before you give up.</p>
'''))

ROUTE = [("The problem", "Sections 1–3 · planning, configuration space, grid A*", ["why", "cspace", "grid"]),
         ("Sampling and flying", "Sections 4–5 · RRT, shortcutting and flying time", ["rrt", "smooth"]),
         ("Try and size it", "Sections 6–8, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why grow every obstacle by the drone’s radius?", ["To leave a safety margin for the wind on top of the drone’s size", "So the planner can treat the drone as a single point", "To make the map look larger", "To slow the planner down"], 1, "Configuration space turns “does the whole drone fit?” into “is this point free?”.",
   ["A margin can be added too, but that is not the reason.", None, "It changes what is free, not the look.", "It does not aim to slow anything."]],
  ["At 1 m cells the planner finds no path. What is the honest conclusion?", ["There is no way through the yard for this drone at all", "The cells may be too coarse to see the gap", "The heuristic is wrong", "A* is broken"], 1, "At 0.5 m cells the same planner finds a 44.85 m path.",
   ["There is one, 0.8 m wide after growing.", None, "Straight-line distance is fine.", "It worked at finer cells."]],
 ],
 "q2": [
  ["Shortcutting took the RRT paths from 54 corners to 6. Why does that matter most?", ["Shorter paths always use less memory on the drone", "Each sharp corner means a stop, which costs time", "Corners confuse the Kalman filter", "It does not matter"], 1, "Stops cost far more time than the extra metres.",
   ["Memory is not the issue.", None, "The filter does not care about corners.", "It nearly tripled the speed."]],
  ["How does an RRT choose where to grow?", ["It always steps straight towards the goal until it hits something", "One clear step from the nearest node towards a random point", "It fills every cell", "It follows the wall"], 1, "Random points pull it into unexplored space.",
   ["Only one try in ten aims at the goal.", None, "That is a grid.", "That is a bug-crawling rule."]],
 ],
 "final": [
  ["What is motion planning?", ["Choosing the motors and the battery for a new drone", "Finding a route a robot can follow without hitting anything", "Holding a height with PID", "Estimating where the robot is"], 1, "Lessons 45 to 47 said where; this says how to get there.",
   ["That is design.", None, "That is control.", "That is estimation."]],
  ["The 0.5 m gap is open to a point but closed to a 0.3 m-radius drone. Why?", ["The drone flies too fast to fit through a gap that narrow", "Grown by 0.3 m on each side, the gap closes", "Gaps are always closed", "The grid is too coarse"], 1, "0.5 − 2 × 0.3 is less than zero.",
   ["Speed is not in the check.", None, "The wide one stays open.", "It is closed in exact geometry too."]],
  ["Halving the grid cell from 0.2 to 0.1 m in 2D multiplies the cells by what?", ["2", "4", "8", "It stays the same"], 1, "Twice as many in each of two directions.",
   ["That is one direction.", None, "That would be 3D.", "Finer cells mean more of them."]],
  ["Why are grid paths a little longer than the true shortest path?", ["Because A* does not find the shortest path on the grid at all", "They can only turn in 45° steps", "The cells are too large to hold the drone", "Obstacles move"], 1, "Any-angle shortcutting fixed it: 41.67 m.",
   ["A* is optimal on the grid.", None, "C-space handles the size.", "They are fixed here."]],
  ["Over 20 seeds the RRT found a path every time. What did those paths look like?", ["All exactly the same length, because the yard does not change", "49.9 to 60.4 m and full of zig-zags", "Shorter than the finest grid", "Straight lines"], 1, "Random growth finds a path, not the best one.",
   ["The seeds differ.", None, "Only after shortcutting.", "Far from it."]],
  ["Why do robot arms use sampling planners instead of grids?", ["Arms cannot be described with grids or any other kind of map", "Their C-space has six or seven axes: far too many cells", "Sampling is always optimal", "Grids need GPS"], 1, "Cells grow with the power of the dimension; tree growth does not.",
   ["They can, but the grid is enormous.", None, "It is not.", "Grids do not need GPS."]],
  ["What is a trajectory?", ["A list of obstacles stored with the map", "A position for every instant that the motors can deliver", "A random tree", "A grid cell"], 1, "It turns a path into something to follow in time.",
   ["That is a map.", None, "That is RRT.", "That is a grid."]],
  ["A planner says the route is clear, but a new tree has grown since the map was made. What protects the drone?", ["The configuration space already includes every tree there is", "A safety margin and sensing in flight, with local replanning", "A finer grid", "A longer RRT step"], 1, "The plan is only as good as the map.",
   ["Only those on the map.", None, "Still the old map.", "Still the old map."]],
 ],
}

OBJ = json.dumps(dict(rects=[(4,0,5,13),(9,7,10,20),(14,0,15,9.75),(14,10.25,15,17.3),(14,18.7,15,20)], circles=[(7,16,1.2),(12,3.5,1.2),(17.5,5,1.0)]))
STEPSJS = r'''
const RS=[['The tree so far','A few nodes grown from the start (green).',''],
 ['A random point','Pick any point in the yard (orange).','q = random'],
 ['Nearest node','Find the tree’s node closest to it.','n = nearest(tree, q)'],
 ['One step','Move 1 m from that node towards the point.','new = n + 1 m · (q − n) ÷ |q − n|'],
 ['Check and keep','The step is clear of the grown obstacle, so it joins the tree. A step that crossed an obstacle would be thrown away.','tree ← tree + new']];
function drawRrt(st){const X=v=>20+v*38,Y=v=>300-v*38;let h='';
 h+=`<rect x="${X(4)}" y="${Y(7)}" width="${38*1.5}" height="${38*3}" rx="4" style="fill:var(--mute);opacity:.35"/>`;
 const T=[[0.5,0.5],[1.5,0.8],[2.3,1.4],[2.0,2.4],[3.1,1.8]],E=[[0,1],[1,2],[2,3],[2,4]];
 E.forEach(([a,b])=>h+=`<line x1="${X(T[a][0])}" y1="${Y(T[a][1])}" x2="${X(T[b][0])}" y2="${Y(T[b][1])}" style="stroke:var(--ok);stroke-width:2.5"/>`);
 T.forEach(p=>h+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="5" style="fill:var(--ok)"/>`);
 const q=[8.5,4.0],n=T[4],d=Math.hypot(q[0]-n[0],q[1]-n[1]),nw=[n[0]+(q[0]-n[0])/d,n[1]+(q[1]-n[1])/d];
 if(st>=1)h+=`<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="7" style="fill:var(--hot)"/><text x="${X(q[0])}" y="${Y(q[1])-12}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">random point</text>`;
 if(st>=2)h+=`<line x1="${X(n[0])}" y1="${Y(n[1])}" x2="${X(q[0])}" y2="${Y(q[1])}" style="stroke:var(--hot);stroke-dasharray:4 4"/><circle cx="${X(n[0])}" cy="${Y(n[1])}" r="9" style="fill:none;stroke:var(--hot);stroke-width:2"/>`;
 if(st>=3)h+=`<line x1="${X(n[0])}" y1="${Y(n[1])}" x2="${X(nw[0])}" y2="${Y(nw[1])}" style="stroke:var(--acc);stroke-width:3"/><circle cx="${X(nw[0])}" cy="${Y(nw[1])}" r="6" style="fill:var(--acc)"/>`;
 if(st>=4)h+=`<text x="${X(nw[0])+10}" y="${Y(nw[1])+20}" style="font:600 12px var(--f-body);fill:var(--ok)">clear: kept</text>`;
 h+=`<text x="${X(0.5)}" y="${Y(0.5)+20}" style="font:600 12px var(--f-body);fill:var(--mute)">start</text>`;return h}
AM.stepper('rrtsteps',{steps:RS,draw:drawRrt});
'''

LABJS = r'''
const $=id=>document.getElementById(id),OB=@@OB@@,W=20,S0=[1,1],G0=[19,19],SC=19.5;
function free(x,y,r){if(x<r||y<r||x>W-r||y>W-r)return false;for(const[a,b,c,d]of OB.rects){const dx=Math.max(a-x,0,x-c),dy=Math.max(b-y,0,y-d);if(dx*dx+dy*dy<=r*r)return false}for(const[cx,cy,cr]of OB.circles)if((x-cx)**2+(y-cy)**2<=(cr+r)**2)return false;return true}
function segFree(p,q,r){const L=Math.hypot(q[0]-p[0],q[1]-p[1]),k=Math.max(2,Math.floor(L/0.05)+1);for(let i=0;i<k;i++){const t=i/(k-1);if(!free(p[0]+(q[0]-p[0])*t,p[1]+(q[1]-p[1])*t,r))return false}return true}
const len=p=>p.slice(1).reduce((s,q,i)=>s+Math.hypot(q[0]-p[i][0],q[1]-p[i][1]),0);
function astar(res,r){const n=Math.round(W/res),occ=[];for(let i=0;i<n;i++){occ.push([]);for(let j=0;j<n;j++)occ[i].push(!free((i+.5)*res,(j+.5)*res,r))}
 const s=[Math.floor(S0[0]/res),Math.floor(S0[1]/res)],g=[Math.floor(G0[0]/res),Math.floor(G0[1]/res)],key=a=>a[0]*n+a[1];if(occ[s[0]][s[1]]||occ[g[0]][g[1]])return{path:null,exp:0};
 const best=new Map([[key(s),0]]),par=new Map([[key(s),null]]),open=[[Math.hypot(g[0]-s[0],g[1]-s[1]),0,s]];let exp=0;
 const D=[[1,0,1],[-1,0,1],[0,1,1],[0,-1,1],[1,1,Math.SQRT2],[1,-1,Math.SQRT2],[-1,1,Math.SQRT2],[-1,-1,Math.SQRT2]];
 while(open.length){let bi=0;for(let i=1;i<open.length;i++)if(open[i][0]<open[bi][0])bi=i;const[,c,u]=open.splice(bi,1)[0];if(c>best.get(key(u))+1e-12)continue;exp++;if(u[0]===g[0]&&u[1]===g[1])break;
  for(const[dx,dy,w]of D){const v=[u[0]+dx,u[1]+dy];if(v[0]<0||v[1]<0||v[0]>=n||v[1]>=n||occ[v[0]][v[1]])continue;if(dx&&dy&&(occ[u[0]+dx][u[1]]||occ[u[0]][u[1]+dy]))continue;const nc=c+w;if(nc<(best.get(key(v))??1e18)){best.set(key(v),nc);par.set(key(v),u);open.push([nc+Math.hypot(g[0]-v[0],g[1]-v[1]),nc,v])}}}
 if(!par.has(key(g)))return{path:null,exp};const p=[];let u=g;while(u){p.push([(u[0]+.5)*res,(u[1]+.5)*res]);u=par.get(key(u))}p.reverse();p[0]=S0;p[p.length-1]=G0;return{path:p,exp}}
let seed=1;function rnd(){seed=(seed*16807)%2147483647;return seed/2147483647}
function rrt(r){const N=[S0],P=[-1];for(let it=0;it<20000;it++){const q=rnd()<0.1?G0:[rnd()*W,rnd()*W];let bi=0,bd=1e18;N.forEach((p,i)=>{const d=(p[0]-q[0])**2+(p[1]-q[1])**2;if(d<bd){bd=d;bi=i}});
  const p=N[bi],d=Math.sqrt(bd);if(d<1e-9)continue;const nw=d<=1?q:[p[0]+(q[0]-p[0])/d,p[1]+(q[1]-p[1])/d];if(!segFree(p,nw,r))continue;N.push(nw);P.push(bi);
  if(Math.hypot(nw[0]-G0[0],nw[1]-G0[1])<=1&&segFree(nw,G0,r)){N.push(G0);P.push(N.length-2);const path=[];let k=N.length-1;while(k!==-1){path.push(N[k]);k=P[k]}return{path:path.reverse(),N,P}}}return{path:null,N,P}}
function cut(p,r){p=p.slice();for(let t=0;t<200;t++){if(p.length<3)break;let i=Math.floor(rnd()*p.length),j=Math.floor(rnd()*p.length);if(i>j)[i,j]=[j,i];if(j-i<2)continue;if(segFree(p[i],p[j],r))p=p.slice(0,i+1).concat(p.slice(j))}return p}
const X=v=>v*SC+5,Y=v=>395-v*SC;
function base(r){let h=`<rect x="5" y="5" width="${W*SC}" height="${W*SC}" style="fill:none;stroke:var(--line2)"/>`;
 OB.rects.forEach(([a,b,c,d])=>{h+=`<rect x="${X(a)-r*SC}" y="${Y(d)-r*SC}" width="${(c-a+2*r)*SC}" height="${(d-b+2*r)*SC}" rx="${r*SC}" style="fill:var(--mute);opacity:.18"/><rect x="${X(a)}" y="${Y(d)}" width="${(c-a)*SC}" height="${(d-b)*SC}" style="fill:var(--mute);opacity:.6"/>`});
 OB.circles.forEach(([cx,cy,cr])=>{h+=`<circle cx="${X(cx)}" cy="${Y(cy)}" r="${(cr+r)*SC}" style="fill:var(--mute);opacity:.18"/><circle cx="${X(cx)}" cy="${Y(cy)}" r="${cr*SC}" style="fill:var(--mute);opacity:.6"/>`});
 h+=`<circle cx="${X(S0[0])}" cy="${Y(S0[1])}" r="6" style="fill:var(--ok)"/><circle cx="${X(G0[0])}" cy="${Y(G0[1])}" r="6" style="fill:var(--hot)"/>`;return h}
const poly=(p,c,w,op)=>`<polyline points="${p.map(q=>X(q[0])+','+Y(q[1])).join(' ')}" style="fill:none;stroke:${c};stroke-width:${w};stroke-linejoin:round;opacity:${op}"/>`;
function show(h,txt){$('myard').innerHTML=h;$('mres2').innerHTML=txt}
function doGrid(){const r=+$('mrad').value,res=+$('mres').value,t=performance.now(),o=astar(res,r),ms=performance.now()-t;let h=base(r);
 if(!o.path){show(h,`<div><span>A* on ${res} m cells</span><b>no path found (${o.exp} cells looked at)</b></div>`);return}
 const sp=$('mcut').checked?cut(o.path,r):o.path;h+=poly(o.path,'var(--acc)',2,$('mcut').checked?0.35:1);if($('mcut').checked)h+=poly(sp,'var(--acc)',3,1);
 show(h,`<div><span>Grid path</span><b class="num">${len(o.path).toFixed(2)} m</b></div><div><span>After shortcut</span><b class="num">${$('mcut').checked?len(sp).toFixed(2)+' m, '+(sp.length-2)+' corners':'off'}</b></div><div><span>Cells looked at</span><b class="num">${o.exp} (${ms.toFixed(0)} ms)</b></div>`)}
function doRrt(){const r=+$('mrad').value;seed=Math.floor(Math.random()*1e6)+1;const o=rrt(r);let h=base(r);
 o.N.forEach((p,i)=>{if(o.P[i]>=0){const q=o.N[o.P[i]];h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(q[0])}" y2="${Y(q[1])}" style="stroke:var(--ok);stroke-width:1;opacity:.45"/>`}});
 if(!o.path){show(h,`<div><span>RRT</span><b>no path in 20,000 tries</b></div>`);return}
 const sp=$('mcut').checked?cut(o.path,r):o.path;h+=poly(o.path,'var(--hot)',2,$('mcut').checked?0.45:1);if($('mcut').checked)h+=poly(sp,'var(--acc)',3,1);
 show(h,`<div><span>RRT path</span><b class="num">${len(o.path).toFixed(2)} m, ${o.N.length} nodes</b></div><div><span>After shortcut</span><b class="num">${$('mcut').checked?len(sp).toFixed(2)+' m, '+(sp.length-2)+' corners':'off'}</b></div>`)}
$('mrad').oninput=()=>{$('mrado').textContent=(+$('mrad').value).toFixed(2)+' m';doGrid()};$('mres').oninput=doGrid;$('mcut').oninput=doGrid;$('mgrid').onclick=doGrid;$('mrrt').onclick=doRrt;doGrid();
'''.replace("@@OB@@", OBJ)

LESSON = dict(
    num=48, slug="48-motion-planning", stage=8, stage_name="Robotics and control", concept="motionplan",
    title="Motion planning: grids, RRT and trajectories", short="Motion planning",
    lede="Find a way through a yard of walls and trees that your drone can actually fly. You will grow the obstacles by the drone’s size, search a grid with A*, grow a random tree, cut its zig-zags short and see why the number of stops matters more than the length.",
    minutes=50, needs="needs Lessons 15 and 45",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-48-motion-planning.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: the yard and its grown obstacles, grid A* at several cell sizes, an RRT, shortcut smoothing, and the flying time of each path.",
    keyterms=[("motion-planning", "motion planning"), ("configuration-space", "configuration space"), ("rrt", "RRT"), ("trajectory", "trajectory")],
    prev=("Lesson 47 · The Kalman filter", "One good estimate from two bad sensors.", "../47-kalman/"),
    next=("Lesson 49 · ROS 2, PX4 and simulation", "The open software real drones run, tested in a simulator.", "../49-ros2-px4-sim/"),
    next_text="Frames, control, estimation and planning are the four parts of a flying robot. Lesson 49 shows how real open-source drone software wires them together, and how to test it all in a simulator before anything leaves the ground.",
    read='LaValle, <a href="https://lavalle.pl/planning/"><i>Planning Algorithms</i></a> (free online), chapter 5, Sampling-Based Motion Planning; then Lynch and Park, <a href="https://hades.mech.northwestern.edu/index.php/Modern_Robotics"><i>Modern Robotics</i></a>, chapters 9 and 10, Trajectory Generation and Motion Planning. See the <a href="../../sources/#src-lavalle">sources page</a>.',
)

CHEAT = dict(
    lede="Configuration space, grid A*, RRT, shortcutting and flying time. Prints on one sheet.",
    key_aria="grow each obstacle by the robot's radius, then plan for a point; an RRT steps one unit from the nearest node towards a random point and keeps the step if it is clear",
    key=[(None, "C-space = obstacles ⊕ radius", "Grow", "0.5 m gap closes for r = 0.3"), ("RRT", "new = nearest + step · (q − nearest) ÷ |q − nearest|", "Grow a tree", "20 of 20 found, ~44 ms")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#motion-planning">Motion planning</a> finds a collision-free route. Grow the obstacles into <a href="../../../glossary/#configuration-space">configuration space</a>, then search a grid (A*: shortest on the grid, needs fine cells) or grow an <a href="../../../glossary/#rrt">RRT</a> (fast, any dimension, wandering paths). Shortcut, then turn the path into a <a href="../../../glossary/#trajectory">trajectory</a>.</p>'),
     dict(h="Our yard, 0.3 m drone", body='<table><tr><td>grid 1.0 m</td><td class="eq">no path</td></tr><tr><td>grid 0.5 m</td><td class="eq">44.85 m, 5 ms</td></tr><tr><td>grid 0.1 m</td><td class="eq">42.90 m, 130 ms</td></tr><tr><td>RRT</td><td class="eq">49.9–60.4 m</td></tr><tr><td>RRT shortcut</td><td class="eq">42.5–47.3 m</td></tr></table>'),
     dict(h="Flying time", body='<table><tr><td>RRT raw</td><td class="eq">44 stops, 68 s</td></tr><tr><td>RRT shortcut</td><td class="eq">6 stops, 25 s</td></tr><tr><td>grid shortcut</td><td class="eq">6 stops, 24 s</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>“No path” on a coarse grid may be wrong.</li><li>Cells × 4 per halving in 2D, × 8 in 3D.</li><li>Keep a margin; the map can be out of date.</li><li>Stops cost more than metres.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>q = goal if rng.random() &lt; 0.1 else rng.random(2) * 20     # RRT step\ni = nearest(nodes, q); new = nodes[i] + min(1, d) * (q - nodes[i]) / d\nif segment_free(nodes[i], new, radius): nodes.append(new); parent.append(i)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab.")

C1 = open(os.path.join(HERE, "l48_world_ref.py")).read().split("def astar_grid")[0].strip() + '''

print("the narrow gap at (14.5, 10): open to a point?", free(14.5, 10.0, 0.0), " open to the drone?", free(14.5, 10.0, 0.3))'''

C2 = "def astar_grid" + open(os.path.join(HERE, "l48_world_ref.py")).read().split("def astar_grid")[1].split("def rrt")[0].rstrip() + '''

for res in (1.0, 0.5, 0.25):
    t = time.perf_counter(); out = astar_grid(res, 0.3); ms = (time.perf_counter() - t) * 1000
    print(f"{res} m cells: " + (f"{out['length']:.2f} m" if out["found"] else "no path") + f", {out['expanded']} cells looked at, {ms:.1f} ms")
print("a point at 0.25 m:", round(astar_grid(0.25, 0.0)["length"], 2), "m")'''

C3 = "def rrt" + open(os.path.join(HERE, "l48_world_ref.py")).read().split("def rrt")[1].split("def fly_time")[0].rstrip() + '''

for seed in range(5):
    t = time.perf_counter(); out = rrt(0.3, seed); ms = (time.perf_counter() - t) * 1000
    short = shortcut(out["path"], 0.3, seed)
    print(f"seed {seed}: {out['length']:.1f} m, {len(out['path']) - 2} corners, {out['nodes']} nodes, {ms:.0f} ms  ->  shortcut {plen(short):.1f} m, {len(short) - 2} corners")'''

C4 = "def fly_time" + open(os.path.join(HERE, "l48_world_ref.py")).read().split("def fly_time")[1].rstrip() + '''

g = astar_grid(0.5, 0.3)["path"]; gs = shortcut(g, 0.3, 0, tries=400)
r = rrt(0.3, 0)["path"]; rs = shortcut(r, 0.3, 0)
for name, p in (("grid, as planned", g), ("grid, shortcut", gs), ("RRT, as planned", r), ("RRT, shortcut", rs)):
    t, runs = fly_time(p)
    print(f"{name:<18} {plen(p):5.1f} m, {runs - 1:>3} stops, {t:5.1f} s to fly")'''

NOTEBOOK = [
 ("md", "## 1. The yard, and the drone's size\n\nObstacles, a free-space test that grows them by the drone's radius, and a test for a straight segment."),
 ("code", C1),
 ("md", "## 2. Grid A* at three cell sizes"),
 ("code", C2),
 ("md", "## 3. A rapidly exploring random tree, and shortcutting"),
 ("code", C3),
 ("md", "## 4. Flying time: stops matter more than metres"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Make the RRT step 0.5 m or 2 m. How do the time and the path change?\n- Add a new wall that closes the wide gap. What do the grid and the RRT each report?\n- Let the drone keep 1 m/s through gentle corners (under 30 degrees) instead of stopping. How much time does it save?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l48_yt.py"))

F = "../lessons/48-motion-planning/"
TERMS = [
 dict(id="motion-planning", name="Motion planning", also="path planning", defn="Finding a collision-free path or trajectory that takes a robot from a start to a goal.",
      phys="Across a 20 × 20 m yard of walls and trees, the drone’s plans run from 42.5 to 60 m.", first=(F + "#why", "Lesson 48 · 1 From where am I to how do I get there"), rel=["configuration-space", "rrt", "a-star"]),
 dict(id="configuration-space", name="Configuration space", also="C-space", defn="The space of all positions (or joint settings) a robot can take, with obstacles grown so that the robot can be planned as a single point.",
      phys="Grown by the drone’s 0.3 m radius, a 0.5 m gap in a wall closes.", first=(F + "#cspace", "Lesson 48 · 2 The drone is not a point"), rel=["motion-planning"]),
 dict(id="rrt", name="Rapidly exploring random tree", also="RRT", defn="A sampling planner that grows a tree from the start by repeatedly stepping from the nearest node towards a random point, keeping the steps that are clear.",
      phys="On the course’s yard it found a path in 20 of 20 tries, in about 44 ms, but 25% longer than the best until shortcut.", first=(F + "#rrt", "Lesson 48 · 4 Sampling"), rel=["motion-planning", "configuration-space"]),
 dict(id="trajectory", name="Trajectory", also="time-parametrised path", defn="A path with timing: where the robot should be at each instant, with speeds and accelerations it can deliver.",
      phys="Cutting a path’s 44 stops to 6 brought the drone’s flying time from 68 to 25 s.", first=(F + "#smooth", "Lesson 48 · 5 From a path to something a drone can fly"), rel=["motion-planning"]),
]
