"""Lesson 44 · Multi-agent reinforcement learning.
Experiments (course machine, plain NumPy; code in l44_ref.py, results l44_results.json):
(1) corridor game, two drones choose keep-left or keep-right, +1 if they match, -1 if they bump; two independent Q-learners, 3,000 rounds, 100 seeds:
50 settle on both-left, 50 on both-right, 0 mismatched.
(2) a three-action team game with payoffs [[10,-20,0],[-20,6,4],[0,4,5]]; 100 seeds: independent learners settle on (C,C) = 5 in 100 of 100,
a joint learner (one table over all 9 pairs) on (A,A) = 10 in 100 of 100. Example independent Q values after training: [-0.12, 2.72, 5.00] and [-1.42, 3.87, 4.99].
In the JS lab with 50 seeds: penalty -20 or -10 -> always (C,C); -5 -> 45 (C,C), 3 (B,B), 2 (A,A); -2 -> 17/15/18; 0 -> 35 (A,A), 15 (B,B).
(3) two drones swap ends of a corridor of 5 cells with one passing bay; team reward -1 per drone still flying per step, -10 and the end on a crash;
20,000 episodes, 10 seeds each: independent learners and a joint learner both solve all 10 (6 steps, no crash). Greedy check every 1,000 episodes:
first success at 7,000-10,000 episodes (independent) and 1,000-4,000 (joint); greedy policy right at 11-13 of 20 checks (independent) and 17-19 (joint).
The drone that yields into the bay: independent 3 runs drone A, 7 runs drone B; joint 10 runs drone B. One decision from a 144 x 5 table: about 0.4 microseconds.
Book: Albrecht, Christianos and Schäfer, Multi-Agent Reinforcement Learning: Foundations and Modern Approaches (MIT Press 2024, free PDF), parts 1 and 2 (chapters 2-11).
Papers verified on arXiv: QMIX 1803.11485 (Rashid et al. 2018, monotonic mixing, centralised training of decentralised policies, StarCraft II); VDN 1706.05296 (Sunehag et al. 2017)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l44_results.json")))
GI, GJ = R["grid"]["independent"], R["grid"]["joint"]
rng_ = lambda xs: f"{min(xs):,} to {max(xs):,}"

def field(path):
    """The corridor and bay, with each drone's route."""
    X = lambda c: 40 + c * 70; Y = lambda r: 30 + r * 60
    cells = [(0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
    h = '<svg viewBox="0 0 420 160" width="420" role="img" aria-label="A corridor of five cells with one bay above the middle; drone A flies left to right, drone B right to left and waits in the bay">'
    for r, c in cells:
        h += f'<rect x="{X(c)}" y="{Y(r)}" width="64" height="54" rx="6" style="fill:var(--card);stroke:var(--line2)"/>'
    h += f'<text x="{X(0) + 32}" y="{Y(1) + 70}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">A starts, B’s pad</text><text x="{X(4) + 32}" y="{Y(1) + 70}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">B starts, A’s pad</text><text x="{X(2) + 32}" y="{Y(0) + 32}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">bay</text>'
    for i, col in ((0, "var(--acc)"), (1, "var(--hot)")):
        pts = " ".join(f"{X(p[i][1]) + 32 + (i * 8 - 4):.0f},{Y(p[i][0]) + 27 + (i * 8 - 4):.0f}" for p in path)
        h += f'<polyline points="{pts}" style="fill:none;stroke:{col};stroke-width:3;opacity:.85"/>'
    return h + '</svg>'

S = []
S.append(dict(id="why", toc="Many learners", h2="When several learners share one world", body=f'''
  <p>Every agent so far has learned alone. Real worlds are shared: two drones use one landing pad, robots work the same warehouse aisles, cars meet at a junction, and later in this course several language-model agents will share one task (Stage 11). <a href="{G}multi-agent-rl">Multi-agent reinforcement learning</a> studies agents that learn at the same time in the same world.</p>
  <p>The new difficulty is that the others are learning too. To one drone, the other is part of its world, and that part keeps changing as the other learns. What worked yesterday may not work today, not because the field changed but because the other drone did. This is called <a href="{G}non-stationarity">non-stationarity</a>, and it breaks the assumption behind Lessons 39 to 41 that the world’s rules stay fixed. Two people learning to dance together face the same problem: each adjusts to the other while the other adjusts too.</p>
'''))

STEPS = stepper_html("nash", "Worked example: finding the equilibria",
    "Two drones meet in a corridor. Each keeps left or keeps right. Check each cell of the table: would either drone gain by changing its own choice alone? Press Play, or use Back and Next.",
    "Step-through of the corridor game: both-left and both-right are equilibria, the two mismatched cells are not", viewbox="0 0 420 300")

S.append(dict(id="games", toc="Games", h2="Games, and the idea of an equilibrium", body=f'''
  <p>The simplest multi-agent problem is a <a href="{G}normal-form-game">game in normal form</a>: each agent picks one action at the same moment, and a table gives each agent’s reward for every combination, the <i>joint action</i>. When all agents share one reward, it is a team game; when one’s gain is the other’s loss, it is competitive; most real cases sit in between.</p>
  <p>A joint action is a <a href="{G}nash-equilibrium">Nash equilibrium</a> when no agent can do better by changing only its own action. It is a resting point: nobody has a reason to move alone. A game can have several, and they need not be equally good.</p>
  {STEPS}
  <p>The corridor game has two equilibria and nothing in the rules prefers one. Which one a pair of learners ends up in is a <a href="{G}convention">convention</a>, like driving on the left in Pakistan and on the right in China: either works, as long as everyone does the same.</p>
  {quizbox("q1")}
'''))

C = R["corridor"]
S.append(dict(id="indep", toc="Independent learners", h2="Independent learners, and where they go wrong", body=f'''
  <p>The simplest approach gives each agent its own Q-learning (Lesson 40) over its own actions, and lets it treat the others as part of the world. These are <a href="{G}independent-learners">independent learners</a>. They need no communication and scale to any number of agents.</p>
  <p>In the corridor game they work well. Over 100 training runs of 3,000 meetings each, {C["both_left"]} pairs settled on both keeping left, {C["both_right"]} on both keeping right, and {C["mismatch"]} stayed mismatched. A convention formed every time, and chance decided which.</p>
  <p>Now a harder team game, built to show a classic trap. Both drones choose A, B or C and share the reward:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>other chooses A</th><th>B</th><th>C</th></tr></thead><tbody>
   <tr><td>A</td><td class="num">10</td><td class="num">−20</td><td class="num">0</td></tr>
   <tr><td>B</td><td class="num">−20</td><td class="num">6</td><td class="num">4</td></tr>
   <tr><td>C</td><td class="num">0</td><td class="num">4</td><td class="num">5</td></tr>
  </tbody></table></div>
  <p>The best joint action is both choosing A, worth 10. But independent learners settled on both choosing C, worth only 5, in <b>{R["trap_independent"].get("(2, 2)", 0)} of 100</b> runs. A learner that kept one table over all nine joint actions found A, A in {R["trap_joint"].get("(0, 0)", 0)} of 100.</p>
  <p>The reason is in the early rounds, when the other drone still chooses at random. Averaged over a random partner, A is worth (10 − 20 + 0) ÷ 3 = −3.3, B is worth (−20 + 6 + 4) ÷ 3 = −3.3, and C is worth (0 + 4 + 5) ÷ 3 = +3. Each learner learns that C is the safe choice, and once both choose C, neither gains by trying A alone: (C, C) is an equilibrium, just a poor one. One run ended with values {R["trap_q_example"][0]} for the first drone. The penalty around the best joint action hides it from learners who cannot see what the other did.</p>
'''))

S.append(dict(id="ctde", toc="Train together, act alone", h2="Train together, act alone", body=f'''
  <p>The joint learner found the best pair because it saw both actions. But a joint table grows fast. With 5 moves each, two drones have 5<sup>2</sup> = 25 joint actions, four drones 5<sup>4</sup> = 625, ten drones nearly 10 million. And at flying time a central controller needs radio links to every drone.</p>
  <p>The standard answer is <a href="{G}ctde">centralised training with decentralised execution</a>: during training, in simulation, the learning method may see everything, every drone’s position and action; when flying, each drone acts on its own policy and what it can sense. Value decomposition methods learn the team’s value as a combination of one value per agent, so that each agent’s own best choice adds up to a good team choice. VDN (DeepMind, 2017) splits the team value into one part per agent; QMIX (Oxford, 2018) mixes them through a network built so that raising any agent’s value never lowers the team’s, and was tested on StarCraft II battles between teams of units.</p>
  <p>Two other ideas complete the picture. In <b>self-play</b>, an agent trains against copies of itself, which gives a competitive game a partner that improves as fast as it does. And with <b>communication</b>, agents learn to send each other short messages, at the cost of a radio link.</p>
'''))

gi_first = [r["first_ok"] for r in GI]; gj_first = [r["first_ok"] for r in GJ]
gi_checks = [r["ok_checks"] for r in GI]; gj_checks = [r["ok_checks"] for r in GJ]
gi_yield_b = sum(1 for r in GI if r["yielder"] == 1)
S.append(dict(id="ours", toc="Our experiment", h2="Our experiment: two drones, one corridor", body=f'''
  <p>Two drones must swap ends of a corridor five cells long, with a single bay above the middle where one can wait. Each step, each drone moves up, down, left, right or stays. The team loses 1 point for every drone still flying each step, and 10 points if they crash (meet in a cell or swap places through each other), which ends the flight. Both see both positions.</p>
  {field(R["grid_path_ind0"])}
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>independent learners</th><th>joint learner</th></tr></thead><tbody>
   <tr><td>runs that solved it, of 10</td><td class="num">{sum(r["ok"] for r in GI)}</td><td class="num">{sum(r["ok"] for r in GJ)}</td></tr>
   <tr><td>steps in the solution</td><td class="num">{GI[0]["steps"]}</td><td class="num">{GJ[0]["steps"]}</td></tr>
   <tr><td>episodes until the first right plan</td><td class="num">{rng_(gi_first)}</td><td class="num">{rng_(gj_first)}</td></tr>
   <tr><td>checks the plan was right, of 20</td><td class="num">{min(gi_checks)} to {max(gi_checks)}</td><td class="num">{min(gj_checks)} to {max(gj_checks)}</td></tr>
   <tr><td>table size</td><td class="num">2 × {R["states"]} × 5</td><td class="num">{R["states"]} × 25</td></tr>
  </tbody></table></div>
  <p>Both kinds solved every run with the shortest plan: one drone waits in the bay while the other passes. The joint learner found it two to five times sooner and held it more steadily, because it never had to guess what the other would do. The independent learners got there anyway, and a convention appeared again: drone B gave way in {gi_yield_b} runs and drone A in {10 - gi_yield_b}. The picture shows one independent run: the blue drone flies straight through, the orange one steps into the bay and out again.</p>
  <p>With two drones both kinds are cheap. The difference is how they grow: each independent table grows with the positions of all drones but only one drone’s moves, while the joint table also multiplies the moves.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Trap lab", h2="Try it: how big a penalty hides the best choice?", body='''
  <p>The three-action team game from section 3. Choose how harsh the penalty is around the best joint action (A, A), and train 50 pairs of learners, independent or joint. The grid counts where they settled.</p>
  <div class="ctl"><label for="mpen">Penalty for A with B</label><input type="range" id="mpen" min="-20" max="0" step="1" value="-20"><output id="mpeno" class="num">−20</output></div>
  <p class="btns"><button type="button" class="am-btn" id="mind">Train 50 independent pairs</button><button type="button" class="am-btn" id="mjoint">Train 50 joint learners</button></p>
  <svg id="mgrid" viewBox="0 0 420 240" width="420" role="img" aria-label="How many of 50 training runs ended in each joint action"></svg>
  <div class="res" id="mres" aria-live="polite"></div>
  <ol class="try">
   <li>At −20, where do independent pairs end? And joint learners?</li>
   <li>Raise the penalty towards 0. At what value do independent pairs start finding (A, A)?</li>
   <li>At −2 the independent pairs split three ways. Why does no single answer win?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: each drone carries its own policy", body=f'''
  <ul>
   <li><b>Measured, deciding:</b> one decision from a drone’s own table ({R["states"]} situations × 5 moves) took about {R["decide_us"]:.1f} µs in NumPy on the course machine. With decentralised execution no radio message is needed to decide, only each drone’s view of the other’s position.</li>
   <li><b>Computed, size:</b> each independent table holds {R["states"] * 5:,} numbers and the joint table {R["states"] * 25:,}. With four drones in the same corridor the joint table would hold over 12 million numbers, each independent one about 400,000: the joint approach stops fitting on a small board long before the independent one.</li>
   <li><b>Measured, training:</b> 20,000 episodes took 2 to 4 seconds per run in plain Python. Train in simulation, then copy each drone’s table or network to that drone.</li>
   <li><b>On a small board</b> the times will differ; what matters more is that each drone can sense the others well enough, since every policy here assumes it knows where the other drone is.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used, and what comes next", body='''
  <ul>
   <li><b>Drone and robot teams:</b> sharing pads, aisles and airspace; usually trained together in simulation and flown with decentralised policies.</li>
   <li><b>Traffic and networks:</b> traffic lights, wireless channels and power grids, where each controller’s best setting depends on its neighbours.</li>
   <li><b>Games:</b> self-play produced strong players in board and video games.</li>
   <li><b>Language-model agents:</b> Stage 11 builds teams of agents that hand work to each other. They are not trained with these methods, but the same problems return: conventions, coordination, and one agent’s choice changing what the others should do.</li>
  </ul>
'''))

ROUTE = [("Games", "Sections 1–2 · shared worlds, games and equilibria", ["why", "games"]),
         ("Learning together", "Sections 3–5 · independent learners, training together, two drones", ["indep", "ctde", "ours"]),
         ("Try and size it", "Sections 6–8, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In the corridor game, why is (left, right) not a Nash equilibrium?", ["Because the two drones are not allowed by the rules to choose different sides", "Because either drone gains by switching alone, turning −1 into +1", "Because only games with a single equilibrium can have any equilibrium at all", "Because the two drones do not share the same reward in this particular game"], 1, "From a bump, one drone switching alone gives a pass.",
   ["Any pair of choices is allowed.", None, "Games often have several.", "They share it: +1 or −1 for both."]],
  ["What does non-stationarity mean for one learning drone?", ["The landing pad moves to a new place on the field during each and every flight", "The other drone keeps learning, so one move pays differently over time", "The rewards are pure noise and so cannot be learned by any method at all", "The drone is never allowed to stay still for more than a single step"], 1, "The other agent is part of its world, and that part changes.",
   ["The field itself is fixed.", None, "They can be learned, just not as if fixed.", "Staying is one of the moves."]],
 ],
 "q2": [
  ["With a random partner, what is A worth on average in the trap game?", ["+10, the best reward anywhere on the whole table", "+3, exactly the same as the safe choice C is worth", "−3.3, because of the −20 when the other picks B", "0, since all of the rewards in that row cancel out"], 2, "(10 − 20 + 0) ÷ 3 = −3.3.",
   ["Only if the other also chooses A.", "C is worth +3.", None, "They do not cancel."]],
  ["Why did the joint learner find the corridor plan sooner?", ["It trained on many more episodes than the independent pair of learners did", "It saw both drones’ moves in one table, so it never guessed the other’s", "Its table was much smaller than the two independent tables added together", "It was allowed to crash into the other drone without losing any points"], 1, "It learned values for each pair of moves directly.",
   ["Both trained for 20,000 episodes.", None, "It was larger: 3,600 against 1,440 numbers.", "Crashes cost both the same."]],
 ],
 "final": [
  ["What is a joint action?", ["The combination of the actions all agents take at one moment", "An action that every agent in the team is required to take together", "The single best action of the strongest agent in the whole team", "An action that can never be undone once any agent has taken it"], 0, "Rewards depend on everyone’s choices together.",
   [None, "Agents choose separately.", "It includes every agent.", "Undoing has nothing to do with it."]],
  ["Which statement about Nash equilibria is true?", ["A game always has exactly one, and it is always the best outcome there is", "Every agent gets the highest reward anywhere in the whole payoff table", "They exist only in games where the agents compete against each other", "Nobody can do better by changing only their own action"], 3, "A resting point, not necessarily a good one.",
   ["Games can have several, and some are poor.", "(C, C) in the trap game is an equilibrium worth 5.", "Team games have them too.", None]],
  ["In 100 corridor runs, how did the independent learners end up?", ["All 100 chose keep-left, simply because it is listed first in the table", "Half on both-left, half on both-right, none left mismatched", "Most stayed mismatched and kept on bumping into each other to the end", "They went on alternating between left and right in every single round"], 1, "50 and 50: a convention formed every time.",
   ["Order did not matter.", None, "None stayed mismatched.", "They settled."]],
  ["Why do independent learners miss (A, A) in the trap game?", ["They are trained for far too few rounds to ever try the action A at all", "They cannot represent three different actions in a table of their own", "While the partner explores, A’s penalties make it look bad, so both pick C", "The joint action (A, A) is not allowed by the rules of this particular game"], 2, "A’s average with a random partner is −3.3.",
   ["Both learners tried A many times.", "Three entries suffice.", None, "It is allowed and worth 10."]],
  ["What does centralised training with decentralised execution mean?", ["One central controller flies every drone by radio during the mission", "Each drone trains entirely alone and never shares any information", "Learning may use everyone’s information; each agent then acts alone", "Training happens on board each drone while it is flying the mission"], 2, "Train together in simulation, act alone in the field.",
   ["That is fully central control.", "That is fully independent learning.", None, "Training is done beforehand, in simulation."]],
  ["How many joint actions do four drones with 5 moves each have?", ["20", "125", "625", "1,024"], 2, "5 × 5 × 5 × 5 = 625.",
   ["That adds instead of multiplying.", "That is three drones.", None, "That is 4 to the power 5."]],
  ["What is self-play?", ["An agent that plays without receiving any rewards at all", "An agent training against copies of itself", "Two agents that share one single table of values between them", "A drone flying entirely alone, with no other drones anywhere"], 1, "It gives a partner that improves as fast as the learner.",
   ["It still has rewards.", None, "That is a joint learner.", "That is single-agent learning."]],
  ["What does every policy in our corridor experiment assume when flying?", ["A working radio link to a central computer on the ground", "That each drone knows where the other drone is", "That the bay above the middle is always kept empty", "That the other drone never moves from where it started"], 1, "Both see both positions; sensing matters on a real drone.",
   ["Decentralised execution needs no central link.", None, "The bay may be used by either.", "Both move."]],
 ],
}

STEPSJS = r'''
const NS=[['The table','Rows: drone 1 keeps left or right. Columns: drone 2. Both get +1 if they pass (same side), −1 if they bump.'],
 ['(left, left)','Pays +1. If drone 1 switched alone it would get −1; so would drone 2. Nobody gains by moving: an equilibrium.'],
 ['(left, right)','Pays −1. Drone 1 switching to right gives +1. Someone gains by moving alone: not an equilibrium.'],
 ['(right, left)','The same: −1, and either drone gains by switching. Not an equilibrium.'],
 ['(right, right)','Pays +1, and switching alone gives −1. A second equilibrium, exactly as good as the first.']];
function drawNash(st){const P=[[1,-1],[-1,1]],L=['keep left','keep right'];let h='';const cx=[200,320],cy=[110,200];
 h+=`<text x="260" y="40" text-anchor="middle" style="font:600 13px var(--f-body);fill:var(--ink)">drone 2</text><text x="40" y="160" style="font:600 13px var(--f-body);fill:var(--ink)">drone 1</text>`;
 L.forEach((l,j)=>h+=`<text x="${cx[j]}" y="62" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">${l}</text>`);L.forEach((l,i)=>h+=`<text x="130" y="${cy[i]+4}" text-anchor="end" style="font:12px var(--f-body);fill:var(--mute)">${l}</text>`);
 const order=[[0,0],[0,1],[1,0],[1,1]];for(let i=0;i<2;i++)for(let j=0;j<2;j++){const k=order.findIndex(o=>o[0]===i&&o[1]===j)+1;const seen=st>=k,eq=P[i][j]===1;
  h+=`<rect x="${cx[j]-55}" y="${cy[i]-38}" width="110" height="76" rx="8" style="fill:${seen?(eq?'var(--ok)':'var(--bad)'):'var(--card)'};opacity:${seen?(st===k?0.6:0.3):1};stroke:var(--line2)"/><text x="${cx[j]}" y="${cy[i]+6}" text-anchor="middle" style="font:600 18px var(--f-mono);fill:var(--ink)">${P[i][j]>0?'+1':'−1'}</text>${seen?`<text x="${cx[j]}" y="${cy[i]+28}" text-anchor="middle" style="font:11px var(--f-body);fill:var(--ink)">${eq?'equilibrium':'not'}</text>`:''}`}
 return h}
AM.stepper('nash',{steps:NS,draw:drawNash});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const AL=['A','B','C'];let counts=null,kind='';
function run(P,joint,seed){let s=seed;const rnd=()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296};const E=3000;let Q1=[0,0,0],Q2=[0,0,0],Q=[0,0,0,0,0,0,0,0,0];
 const am=a=>{const m=Math.max(...a);const c=[];a.forEach((v,i)=>{if(v===m)c.push(i)});return c[Math.floor(rnd()*c.length)]};
 for(let e=0;e<E;e++){const eps=Math.max(0.02,1-0.98*e/(0.7*E));let a1,a2;
  if(joint){let k=rnd()<eps?Math.floor(rnd()*9):am(Q);a1=Math.floor(k/3);a2=k%3;Q[k]+=0.1*(P[a1][a2]-Q[k])}
  else{a1=rnd()<eps?Math.floor(rnd()*3):am(Q1);a2=rnd()<eps?Math.floor(rnd()*3):am(Q2);const r=P[a1][a2];Q1[a1]+=0.1*(r-Q1[a1]);Q2[a2]+=0.1*(r-Q2[a2])}}
 if(joint){const k=Q.indexOf(Math.max(...Q));return [Math.floor(k/3),k%3]}return [Q1.indexOf(Math.max(...Q1)),Q2.indexOf(Math.max(...Q2))]}
const pay=()=>{const p=+$('mpen').value;return [[10,p,0],[p,6,4],[0,4,5]]};
function train(joint){const P=pay();counts=[[0,0,0],[0,0,0],[0,0,0]];for(let s=1;s<=50;s++){const [i,j]=run(P,joint,s*7919+(+$('mpen').value+40)*13);counts[i][j]++}kind=joint?'joint learners':'independent pairs';draw()}
function draw(){const p=+$('mpen').value;$('mpeno').textContent=(p<0?'−':'')+Math.abs(p);const P=pay();let h='';const x0=120,y0=40,c=90,r=60;
 AL.forEach((l,j)=>h+=`<text x="${x0+j*c+c/2}" y="${y0-12}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">other: ${l}</text>`);
 for(let i=0;i<3;i++){h+=`<text x="${x0-10}" y="${y0+i*r+r/2+4}" text-anchor="end" style="font:12px var(--f-body);fill:var(--mute)">${AL[i]}</text>`;
  for(let j=0;j<3;j++){const n=counts?counts[i][j]:0;h+=`<rect x="${x0+j*c+2}" y="${y0+i*r+2}" width="${c-4}" height="${r-4}" rx="6" style="fill:var(--acc);opacity:${counts?0.08+0.9*n/50:0.08};stroke:var(--line2)"/><text x="${x0+j*c+c/2}" y="${y0+i*r+24}" text-anchor="middle" style="font:600 14px var(--f-mono);fill:var(--ink)">${String(P[i][j]).replace('-','−')}</text><text x="${x0+j*c+c/2}" y="${y0+i*r+44}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--ink)">${counts?n+' runs':''}</text>`}}
 $('mgrid').innerHTML=h;$('mres').innerHTML=counts?`<div><span>Trained</span><b>${kind}</b></div><div><span>Runs that found (A, A), worth 10</span><b class="num">${counts[0][0]} of 50</b></div><div><span>Runs that settled on (C, C), worth 5</span><b class="num">${counts[2][2]} of 50</b></div>`:`<div><span>Press a button to train</span><b>—</b></div>`}
$('mind').onclick=()=>train(false);$('mjoint').onclick=()=>train(true);$('mpen').oninput=()=>{counts=null;draw()};draw();
'''

LESSON = dict(
    num=44, slug="44-multi-agent-rl", stage=7, stage_name="Reinforcement learning", concept="marl",
    title="Multi-agent reinforcement learning", short="Multi-agent RL",
    lede="Several learners in one world: each one’s best move depends on what the others learn. You will find equilibria by hand, watch independent learners form a convention and fall into a trap, and train two drones to pass in a corridor.",
    minutes=45, needs="needs Lessons 40 and 41",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-44-multi-agent-rl.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: independent and joint learners on the corridor and trap games, then two drones that must pass each other, and the table sizes as the team grows.",
    keyterms=[("multi-agent-rl", "multi-agent RL"), ("nash-equilibrium", "Nash equilibrium"), ("independent-learners", "independent learners"), ("non-stationarity", "non-stationarity"), ("ctde", "centralised training, decentralised execution")],
    prev=("Lesson 43 · Reasoning models", "GRPO and distillation.", "../43-reasoning-models/"),
    next=("Stage 7 project · Teach a model with a reward you can check", "Put the stage together.", "../../projects/stage-7-checkable-reward/"),
    next_text="That closes the lessons of Stage 7. The stage project brings it together: a drone that learns to land with Q-learning, then a small model that learns arithmetic from a reward a program checks. Stage 8 then moves from simulated drones to real control.",
    read='<a href="../../sources/#src-marl">Albrecht, Christianos and Schäfer, <i>Multi-Agent Reinforcement Learning: Foundations and Modern Approaches</i></a> (MIT Press 2024, free PDF), part 1, chapters 3 to 6 on games, solution concepts and first algorithms, then part 2, chapter 9, multi-agent deep reinforcement learning, for centralised training and value decomposition.',
)

CHEAT = dict(
    lede="Several learners, one world: equilibria, conventions, and training together to act alone. Prints on one sheet.",
    key_aria="A joint action is a Nash equilibrium when no agent gains by changing only its own action; with n agents of k moves each there are k to the power n joint actions",
    key=[("Nash", "no one gains by changing alone", "Rest", "corridor: (L, L) and (R, R)"), ("Joint", "k<sup>n</sup> joint actions", "Grow", "5 moves, 4 drones → 625")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>In <a href="../../../glossary/#multi-agent-rl">multi-agent RL</a> the others learn too, so each agent’s world is <a href="../../../glossary/#non-stationarity">non-stationary</a>. <a href="../../../glossary/#independent-learners">Independent learners</a> are simple and scale, but can settle on a poor <a href="../../../glossary/#nash-equilibrium">equilibrium</a>. <a href="../../../glossary/#ctde">Centralised training with decentralised execution</a> learns with everyone’s information and acts alone.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>A vs random partner</td><td class="eq">(10 − 20 + 0) ÷ 3 = −3.3</td></tr><tr><td>C vs random partner</td><td class="eq">(0 + 4 + 5) ÷ 3 = +3</td></tr><tr><td>joint actions, 2 drones</td><td class="eq">25</td></tr></table>'),
     dict(h="What we measured", body='<table><tr><td>corridor, 100 runs</td><td class="eq">50 left, 50 right</td></tr><tr><td>trap, independent</td><td class="eq">100 at (C, C)</td></tr><tr><td>trap, joint</td><td class="eq">100 at (A, A)</td></tr><tr><td>two drones, first plan</td><td class="eq">7–10k vs 1–4k episodes</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Penalties near the best choice hide it.</li><li>Joint tables multiply with each agent.</li><li>Policies assume each agent senses the others.</li><li>Check several runs: conventions differ.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code># independent: each agent updates its own table with the shared reward\nQ1[a1] += alpha * (r - Q1[a1]);  Q2[a2] += alpha * (r - Q2[a2])\n# joint: one table over pairs of actions\nQ[a1, a2] += alpha * (r - Q[a1, a2])</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy, so it also runs in the browser version."

REF = open(os.path.join(HERE, "l44_ref.py")).read()
GAMES = REF.split('if __name__ == "__main__":')[0].rstrip()
GRID = REF.split('if __name__ == "__main__":')[1].split("import numpy as np, json, time\n", 1)[1].split('if __name__ == "__main__":')[0].rstrip()

C1 = GAMES + '''

c = [independent(CORRIDOR, seed=s)[:2] for s in range(100)]
print("corridor, 100 runs: both left", sum(x == (0, 0) for x in c), "| both right", sum(x == (1, 1) for x in c), "| mismatched", sum(x[0] != x[1] for x in c))'''

C2 = '''from collections import Counter
NAMES = "ABC"
for name, fn in (("independent", independent), ("joint", joint)):
    ends = Counter(NAMES[a] + NAMES[b] for a, b in (fn(TRAP, seed=s)[:2] for s in range(100)))
    print(f"trap game, {name:>11} learners, 100 runs:", dict(ends))
_, _, Q1, Q2 = independent(TRAP, seed=0)
print("one independent run, the first drone's values for A, B, C:", Q1.round(2))'''

C3 = "import time\n" + GRID + '''

for kind in ("independent", "joint"):
    t = time.perf_counter(); Q, curve = run(kind, seed=0); ev = evaluate(kind, Q)
    first = next((c[0] for c in curve if c[1]["ok"]), None)
    print(f"{kind:>11}: solved {ev['ok']}, {ev['steps']} steps, first right plan after {first} episodes, {time.perf_counter() - t:.1f} s")
    print("   route (row, column) of A and B:", [tuple(map(tuple, p)) for p in ev["path"]])'''

C4 = '''Q = np.random.rand(NS, 5); ts = []
for _ in range(20000):
    t = time.perf_counter(); int(Q[77].argmax()); ts.append(time.perf_counter() - t)
print(f"one decision from a {NS} x 5 table: {np.median(ts) * 1e6:.2f} µs")
for n in (2, 3, 4):
    states = NC ** n * 2 ** n
    print(f"{n} drones: joint table {states * 5 ** n:,} numbers, each independent table {states * 5:,}")'''

NOTEBOOK = [
 ("md", "## 1. The corridor game\n\nTwo independent Q-learners, each over its own two actions, sharing +1 or −1."),
 ("code", C1),
 ("md", "## 2. The trap game\n\nThe best pair (A, A) is guarded by heavy penalties. Independent learners against one joint table."),
 ("code", C2),
 ("md", "## 3. Two drones, one corridor\n\nA corridor of five cells with one bay above the middle. About 5 seconds per learner, longer in the browser."),
 ("code", C3),
 ("md", "## 4. Edge corner: what each drone carries"),
 ("code", C4),
 ("md", "## Try changing this\n\n- In section 2, change the −20 penalties to −2 and run again. What do the independent learners do now?\n- In section 3, give a crash a penalty of −2 instead of −10. Do the drones still learn to wait?\n- Open a second bay below the middle (remove (2, 2) from WALLS). Which bay does each run use?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l44_yt.py"))

F = "../lessons/44-multi-agent-rl/"
TERMS = [
 dict(id="multi-agent-rl", name="Multi-agent reinforcement learning", also="MARL", defn="Reinforcement learning with several agents acting and learning in the same environment, where each agent’s rewards depend on what the others do.",
      phys="Two drones learning to share one corridor: one waits in a bay while the other passes.", first=(F + "#why", "Lesson 44 · 1 When several learners share one world"), rel=["nash-equilibrium", "independent-learners", "ctde"]),
 dict(id="non-stationarity", name="Non-stationarity", also="moving target", defn="When the rules an agent learns from keep changing; in multi-agent learning, because the other agents are part of each agent’s world and they keep learning.",
      phys="The same move in the corridor pays differently as the other drone’s habits change.", first=(F + "#why", "Lesson 44 · 1 When several learners share one world"), rel=["multi-agent-rl"]),
 dict(id="normal-form-game", name="Normal-form game", also="matrix game, strategic-form game", defn="A game where each player picks one action at the same time and a table gives every player’s reward for each combination of actions.",
      phys="The corridor game: keep left or right, +1 for passing, −1 for a bump.", first=(F + "#games", "Lesson 44 · 2 Games"), rel=["nash-equilibrium"]),
 dict(id="nash-equilibrium", name="Nash equilibrium", also="equilibrium", defn="A joint action from which no player can do better by changing only its own action; a game may have several, of different quality.",
      phys="In the trap game, both choosing C (worth 5) is an equilibrium even though both choosing A is worth 10.", first=(F + "#games", "Lesson 44 · 2 Games"), rel=["normal-form-game", "convention"]),
 dict(id="convention", name="Convention", also="coordination convention", defn="One of several equally good equilibria that a group settles on by habit or chance, such as which side of the road to drive on.",
      phys="100 corridor runs: 50 settled on both-left, 50 on both-right.", first=(F + "#games", "Lesson 44 · 2 Games"), rel=["nash-equilibrium"]),
 dict(id="independent-learners", name="Independent learners", also="independent Q-learning", defn="Agents that each learn their own values or policy and treat the others as part of the environment.",
      phys="They solved the corridor in every run, but settled on the poorer (C, C) in all 100 runs of the trap game.", first=(F + "#indep", "Lesson 44 · 3 Independent learners"), rel=["multi-agent-rl", "ctde"]),
 dict(id="ctde", name="Centralised training, decentralised execution", also="CTDE", defn="Training multiple agents with access to everyone’s information, for example in simulation, so that each can then act alone on its own observations.",
      phys="Train the drones together in simulation, then fly each on its own small policy with no radio link to a controller.", first=(F + "#ctde", "Lesson 44 · 4 Train together, act alone"), rel=["independent-learners", "multi-agent-rl"]),
]
