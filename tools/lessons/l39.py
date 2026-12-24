"""Lesson 39 · Markov decision processes.
Experiment (course machine, NumPy, /home/user/s7/l39): a 4 x 5 grid; pad +10, trees -50 (both end the flight), every other move -1,
discount 0.9; wind pushes the drone sideways with probability `slip` (half to each side). Value iteration to a change below 1e-6:
calm 7 sweeps, V(start) 1.81, the 6-step route through the gap; slip 0.2: 67 sweeps, -5.68, the 8-step route along the edge;
slip 0.3: 84 sweeps, -6.82, the drone waits beside the pad pressing on the edge until a gust lifts it to the corner, then lands from there.
Policy iteration: 4, 5 and 4 rounds, with about 380 to 410 evaluation sweeps in all. Edge corner: vectorised NumPy value iteration on
open N x N grids (10% trees, slip 0.2), Intel Xeon 2.10 GHz: see l39_results.json["edge"]. Reading: Sutton and Barto, 2nd edition, chapter 3
(as in the course plan)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l39_results.json")))
RUN = R["runs"]; E = {e["N"]: e for e in R["edge"]}
Q22 = R["q22"]; D = R["q22_up_detail"]

S = []
S.append(dict(id="why", toc="Learning to act", h2="From predicting to acting", body=f'''
  <p>Every model so far answered a question: which digit, which word, how much. Stage 7 is about models that <i>act</i>. An action changes the world, the world answers with a new situation and a score, and the next action has to take that into account. A drone landing in wind, a robot arm picking parts and a chatbot holding a conversation all work this way.</p>
  <p>The loop has two sides. The <a href="{G}agent">agent</a> chooses actions; the <a href="{G}environment">environment</a> is everything else, and it replies to each action with a new <a href="{G}state">state</a> and a <a href="{G}reward">reward</a>, a number that says how good that step was. Nobody tells the agent the right action. It has to work out which actions lead, over many steps, to the most reward.</p>
  <p>Think of riding your motorbike home in the rain. No single turn is “correct” on its own; a shortcut through narrow lanes saves two minutes but risks a skid, the main road is longer but safe. Whether the shortcut is worth it depends on how wet the road is. This lesson builds exactly that judgement for a drone, with numbers you can check by hand.</p>
'''))

S.append(dict(id="parts", toc="Five parts", h2="The five parts of a Markov decision process", body=f'''
  <p>A <a href="{G}markov-decision-process">Markov decision process</a> (MDP) is the standard way to write a problem of acting over time. It has five parts. Our running example is a drone on a 4 × 5 field: it starts at the bottom left, the landing pad is at the top, and three trees stand between.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>part</th><th>meaning</th><th>in our field</th></tr></thead><tbody>
   <tr><td>states</td><td>every situation the agent can be in</td><td>the 20 cells; the pad and the trees end the flight</td></tr>
   <tr><td>actions</td><td>what it can do in each state</td><td>fly up, right, down or left one cell</td></tr>
   <tr><td>transitions</td><td>where each action leads, with what chance</td><td>wind pushes it sideways with chance <i>slip</i>, half each way; flying into the edge leaves it in place</td></tr>
   <tr><td>rewards</td><td>the score for each step</td><td>landing +10, hitting a tree −50, any other move −1 (battery used)</td></tr>
   <tr><td>discount γ</td><td>how much a later reward counts</td><td>0.9 per step</td></tr>
  </tbody></table></div>
  <p>“Markov” means the next state depends only on the present state and action, not on how the agent got there: the <a href="{G}markov-property">Markov property</a> of Lesson 13. If that is not true, add what matters to the state. A drone whose battery matters needs the battery level in its state, which makes the state count grow fast (see the edge corner).</p>
  <p>The agent’s answer is a <a href="{G}policy">policy</a>: a rule that says which action to take in each state. Solving the MDP means finding the best policy.</p>
'''))

S.append(dict(id="return", toc="Return and discount", h2="Adding up rewards: the return and the discount", body=f'''
  <p>The agent wants the most reward in total, not on the next step. That total, with later rewards counted a little less, is the <a href="{G}return">return</a>:</p>
  <p class="eq">G = r₁ + γ r₂ + γ² r₃ + γ³ r₄ + …</p>
  <p>Worked example: with no wind, the shortest flight is five moves at −1 and then the landing at +10. With γ = 0.9:</p>
  <p class="eq">G = −1 − 0.9 − 0.81 − 0.729 − 0.6561 + 0.59049 × 10 = −4.0951 + 5.9049 = {R["calm_return"]:.2f}</p>
  <p>The <a href="{G}discount-factor">discount factor</a> γ has a plain meaning: a reward that is k steps away counts γ<sup>k</sup> as much as one now. At 0.9, a reward ten steps away counts 0.9¹⁰ ≈ 0.35. It works like an interest rate, or like impatience: the further away, the less it pulls. A useful rule of thumb is that the agent looks about 1 ÷ (1 − γ) steps ahead, ten steps here. It also keeps the sum finite when a task could go on for ever.</p>
'''))

STEPS = stepper_html("visteps", "Worked example: value iteration, sweep by sweep",
    "No wind. Every sweep updates every cell from its neighbours. Watch the good news spread back from the pad. Press Play, or use Back and Next.",
    "Step-through of value iteration on the 4 by 5 field: values start at zero and spread from the landing pad over seven sweeps", viewbox="0 0 420 320")

S.append(dict(id="bellman", toc="The Bellman equation", h2="Values, and the Bellman equation", body=f'''
  <p>The <a href="{G}value-function">value</a> of a state, V(s), is the return the agent can expect from there if it acts as well as possible. Values satisfy a simple rule, the <a href="{G}bellman-equation">Bellman equation</a>: the value of a state is the best, over actions, of the expected reward of the next step plus the discounted value of where you land.</p>
  <p class="eq">V(s) = max<sub>a</sub> Σ<sub>s′</sub> P(s′ | s, a) · [ r(s′) + γ V(s′) ]</p>
  <p>The quantity inside the max, for one action, is called Q(s, a): how good that action is in that state. Worked example, with wind slip 0.2, in the cell right below the gap (row 3, column 3), for the action <i>up</i>, using the values the drone ends up with:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>where it goes</th><th>chance</th><th>reward</th><th>value there</th><th>chance × (reward + 0.9 × value)</th></tr></thead><tbody>
   <tr><td>up, as asked (into the gap)</td><td class="num">{D[0][0]}</td><td class="num">{D[0][2]:.0f}</td><td class="num">{D[0][3]:.3f}</td><td class="num">{D[0][0]*(D[0][2]+0.9*D[0][3]):.3f}</td></tr>
   <tr><td>blown left</td><td class="num">{D[1][0]}</td><td class="num">{D[1][2]:.0f}</td><td class="num">{D[1][3]:.3f}</td><td class="num">{D[1][0]*(D[1][2]+0.9*D[1][3]):.3f}</td></tr>
   <tr><td>blown right</td><td class="num">{D[2][0]}</td><td class="num">{D[2][2]:.0f}</td><td class="num">{D[2][3]:.3f}</td><td class="num">{D[2][0]*(D[2][2]+0.9*D[2][3]):.3f}</td></tr>
   <tr><td colspan="4"><b>Q(cell, up)</b></td><td class="num"><b>{Q22[0]:.2f}</b></td></tr>
  </tbody></table></div>
  <p>Doing the same for the other three actions gives up {Q22[0]:.2f}, right {Q22[1]:.2f}, down {Q22[2]:.2f} and left {Q22[3]:.2f}. The largest is <i>right</i>, so in this wind the best policy turns away from the gap. The value of the cell is that largest Q, {max(Q22):.2f}.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="vi", toc="Value iteration", h2="Value iteration: solve by repeating the rule", body=f'''
  <p>The Bellman equation says what the values must satisfy, but we do not know them yet. <a href="{G}value-iteration">Value iteration</a> finds them by brute repetition: start with every value at 0, apply the rule to every cell (one sweep), and repeat until nothing changes any more. Then in each cell pick the action with the largest Q. That is the best policy.</p>
  {STEPS}
  <p>With no wind the values settle in {RUN["0.0"]["iters"]} sweeps, one per step of the longest useful route. Wind makes the future uncertain and the values settle more slowly: {RUN["0.2"]["iters"]} sweeps at slip 0.2, {RUN["0.3"]["iters"]} at 0.3 (stopping when no value changes by more than one millionth).</p>
  <p><b>Policy iteration</b> is the other classic method. It alternates two steps: work out the values of the current policy, then change the policy to the best action under those values. It needed only {RUN["0.0"]["pi_rounds"]}, {RUN["0.2"]["pi_rounds"]} and {RUN["0.3"]["pi_rounds"]} rounds here, but each round evaluates the policy with many sweeps of its own, about {RUN["0.0"]["pi_sweeps"]} sweeps in all, so on a field this small value iteration is the cheaper of the two. Both give the same policy.</p>
'''))

S.append(dict(id="wind", toc="What wind changes", h2="What the wind changes", body=f'''
  <p>Here is the result that makes MDPs worth learning. The same field, three winds, three different best plans:</p>
  <ul>
   <li><b>Calm:</b> straight through the gap between the trees, 6 moves; expected return {RUN["0.0"]["start"]:.2f}.</li>
   <li><b>Slip 0.2:</b> the long way round along the right edge, 8 moves, far from the trees; expected return {RUN["0.2"]["start"]:.2f}. Two extra moves cost about 2 points; a gust in the gap could cost 50.</li>
   <li><b>Slip 0.3:</b> it flies up the right edge and then <i>waits</i> beside the pad, pressing against the edge of the field. Flying up from there would risk being blown left into the tree under the pad; instead it lets a gust lift it into the top corner, and lands from there. Expected return {RUN["0.3"]["start"]:.2f}.</li>
  </ul>
  <p>Nobody wrote “avoid the trees in wind” or “wait for a gust”. Those behaviours come out of the numbers: the chances, the rewards and the discount. Change the penalty for a tree from −50 to −10 and the drone goes back through the gap even in wind, because losing it no longer costs much more than two extra moves. The lab below lets you try this. It is the first lesson of reinforcement learning: <i>the rewards you choose decide the behaviour you get</i>.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Planning lab", h2="Try it: plan in the wind", body='''
  <p>The field and value iteration run in your browser. Each cell shows its value and the best action; the line is the route the drone plans from the start.</p>
  <div class="ctl"><label for="vslip">Wind (slip)</label><input type="range" id="vslip" min="0" max="0.4" step="0.05" value="0"><output id="vslipo" class="num">0</output></div>
  <div class="ctl"><label for="vcrash">Tree penalty</label><input type="range" id="vcrash" min="-100" max="-5" step="5" value="-50"><output id="vcrasho" class="num">−50</output></div>
  <div class="ctl"><label for="vgam">Discount γ</label><input type="range" id="vgam" min="0.5" max="0.99" step="0.01" value="0.9"><output id="vgamo" class="num">0.90</output></div>
  <svg id="vgrid" viewBox="0 0 420 340" width="420" role="img" aria-label="The field with each cell's value and best action, and the planned route"></svg>
  <div class="res" id="vres" aria-live="polite"></div>
  <ol class="try">
   <li>Raise the wind step by step from 0. At which slip does the route leave the gap?</li>
   <li>With slip 0.2, lower the tree penalty to −10. What does the drone do now, and why?</li>
   <li>Set γ to 0.5. The values near the start shrink towards −2: why does a short-sighted drone care so little about the pad?</li>
  </ol>
'''))

e = E
S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: when the table gets too big", body=f'''
  <p>Value iteration keeps one number per state and looks at every state on every sweep. Measured on the course machine (an Intel Xeon at 2.10 GHz, NumPy, all cells done at once), on open square fields with 10% trees and slip 0.2:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>field</th><th>states</th><th>sweeps</th><th>time to solve</th><th>Q table, 64-bit</th></tr></thead><tbody>
   {"".join(f'<tr><td>{n} × {n}</td><td class="num">{e[n]["states"]:,}</td><td class="num">{e[n]["sweeps"]}</td><td class="num">{e[n]["ms"]:,} ms</td><td class="num">{e[n]["table_kb"]:,} kB</td></tr>' for n in (10, 30, 100, 300))}
  </tbody></table></div>
  <ul>
   <li><b>Time grows with the states:</b> nine times the states cost roughly nine to thirteen times the time once the field is large; the number of sweeps stops growing.</li>
   <li><b>The real problem is the state count:</b> add battery level (100 steps) and wind direction (8) to the 300 × 300 field, and there are 72 million states, 800 times the biggest field above: about 2.3 GB just for the Q table.</li>
   <li><b>And the model:</b> value iteration needs the chances and rewards written down. A real drone has no such table. Lesson 40 learns values from experience instead, and replaces the table with a small network.</li>
   <li><b>On a small board,</b> times will differ, but a planner for a few thousand states fits easily and solves in milliseconds; this is how simple onboard planners work.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where MDPs are used", body='''
  <ul>
   <li><b>Maintenance:</b> each month, replace a part or keep running it, when wear is uncertain and a failure costs far more than a spare. The state is the measured wear; the best policy says at what wear to replace.</li>
   <li><b>Batteries and energy:</b> when to charge, when to fly, when to return home.</li>
   <li><b>Robots and drones:</b> route planning under uncertain motion, like our field.</li>
   <li><b>Language models:</b> in Lessons 42 and 43 each token is an action and the reward comes from a judge or a check at the end, so a chat becomes an MDP too.</li>
  </ul>
  <p>Two cautions. A plan is only as good as its model: if the real wind is stronger than the 0.2 you assumed, the “safe” route may not be safe. And an agent optimises the reward you wrote, not the one you meant; Lesson 42 shows what happens when the two differ.</p>
'''))

ROUTE = [("The frame", "Sections 1–3 · acting, the five parts, return and discount", ["why", "parts", "return"]),
         ("Solving it", "Sections 4–6 · the Bellman equation, value iteration, what wind changes", ["bellman", "vi", "wind"]),
         ("Try and size it", "Sections 7–9, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["With γ = 0.9, how much does a reward three steps away count compared with one now?", ["0.9", "0.729", "0.27", "Exactly the same"], 1, "0.9³ = 0.729.",
   ["That is one step away.", None, "That is 3 × 0.09, not 0.9³.", "Then there would be no discount."]],
  ["What is Q(s, a)?", ["The chance of reaching the goal from s, whatever action is taken there first", "The expected return of taking action a in s and acting well afterwards", "The reward of the very next step only", "The number of steps left until the flight ends"], 1, "Q adds the next reward and the discounted value of where you land, averaged over what the wind does.",
   ["Values are returns, not chances.", None, "Q includes everything after the next step too.", "That is not what Q measures."]],
 ],
 "q2": [
  ["Why does the drone take the longer route in wind slip 0.2?", ["It was programmed with a rule to stay away from trees whenever it is windy", "Two extra moves cost about 2 points, a gust in the gap could cost 50", "The gap is closed in wind", "Longer routes always have higher value"], 1, "The policy comes from the numbers: chances, rewards and discount.",
   ["No rule mentions trees.", None, "The gap is still there.", "Each move costs 1."]],
  ["Lower the tree penalty to −10 in the same wind. What happens?", ["Nothing changes", "It goes back through the gap", "It refuses to fly", "It flies into a tree on purpose"], 1, "Losing the drone no longer costs much more than two extra moves, so the short route wins again.",
   ["The penalty is part of the problem.", None, "Flying still pays.", "−10 is still worse than landing."]],
 ],
 "final": [
  ["Which list holds the five parts of an MDP?", ["Layers, weights, a loss function, an optimiser and training data", "States, actions, transitions, rewards, discount", "Inputs, outputs, labels, features, accuracy", "Nodes, edges, costs, heuristic, goal"], 1, "Those five define any problem of acting over time.",
   ["That is a network.", None, "That is supervised learning.", "That is graph search, which has no chance or discount."]],
  ["The calm flight is five moves at −1 and then +10. With γ = 0.9, what is its return?", ["5", "1.81", "10", "−4.1"], 1, "−4.0951 + 0.59049 × 10 = 1.81.",
   ["That ignores the discount.", None, "That is the landing alone.", "That is the moves alone."]],
  ["What does the Markov property ask of the state?", ["That it has fewer than 100 values", "That it holds everything the future depends on", "That rewards are always positive", "That the agent can always see the goal from wherever it is standing"], 1, "Given the state and action, how you got there must not matter.",
   ["Size has nothing to do with it.", None, "Rewards can be negative.", "It is about the state, not about seeing."]],
  ["Value iteration starts with all values at 0. What does one sweep do?", ["Picks a random action in every cell", "Applies the Bellman rule once to every state", "Flies the drone once through the field and records every reward it gets", "Removes the cells with the lowest values"], 1, "Each sweep updates every value from its neighbours’ current values.",
   ["It does not sample actions.", None, "It needs no flying; it uses the model.", "No cell is removed."]],
  ["Why did value iteration need 67 sweeps in wind but 7 in calm?", ["The field was larger when there was wind, so there were more cells to update each time", "Uncertain moves spread value back more slowly, so it takes longer to settle", "Wind adds new states", "The computer was slower"], 1, "With slips, values depend on many neighbours and keep changing a little for longer.",
   ["The field is the same.", None, "The states are the same.", "Sweeps are counted, not seconds."]],
  ["In wind slip 0.3 the drone waits beside the pad. Why?", ["Its battery is empty", "Flying up there risks a sideways gust into the tree; waiting for a gust to lift it to the corner is safer", "It has reached the goal", "The policy is broken: value iteration stopped too early and left this cell with the wrong action"], 1, "The best action at that cell presses against the edge and lets the wind do the risky part.",
   ["The model has no battery.", None, "The pad is the next cell.", "It is the optimal policy for those numbers."]],
  ["Adding battery level (100) and wind direction (8) to a 300 × 300 field gives how many states?", ["90,000", "72 million", "800", "90 million"], 1, "90,000 × 100 × 8 = 72,000,000.",
   ["That is the field alone.", None, "That is the factor.", "That would be ×1,000."]],
  ["A maintenance planner is told a failure costs only twice a spare part. What should you expect?", ["It replaces parts very early, long before they show any wear, just to be on the safe side", "It will run parts until they fail, because the reward says failures are cheap", "It ignores the rewards", "It becomes more careful"], 1, "An agent optimises the rewards you give it, not the ones you meant.",
   ["Cheap failures push the other way.", None, "Rewards drive everything it does.", "Cheap failures make it less careful."]],
 ],
}

SN = json.dumps(R["snaps"]); GRIDJ = json.dumps(R["grid"])
STEPSJS = r'''
const VS=[['Sweep 0','Every value starts at 0. Nothing is known.'],['Sweep 1','Cells next to the pad learn landing is worth +10; cells next to trees learn −50 is near. Everything else costs one move: −1.'],
 ['Sweep 2','The good news spreads one cell further back from the pad.'],['Sweep 3','The route through the gap starts to show.'],['Sweep 4','Values keep growing along the route, discounted by 0.9 per cell.'],
 ['Sweep 5','One more cell back.'],['Sweep 6','Nearly done.'],['Sweep 7: settled','No value changes any more. The start is worth 1.81, the return of the 6-move route worked out by hand.']];
const VSN=@@SN@@,VG=@@G@@;
function drawVi(st){const v=VSN[String(st)],c=78,x0=15,y0=20;let h='';
 for(let r=0;r<4;r++)for(let q=0;q<5;q++){const ch=VG[r][q],x=x0+q*c,y=y0+r*c,val=v[r+','+q];
  const fill=ch==='G'?'var(--ok)':ch==='T'?'var(--bad)':'var(--acc)',op=ch==='G'||ch==='T'?0.35:Math.min(0.85,Math.max(0.05,(val+6)/18));
  h+=`<rect x="${x}" y="${y}" width="${c-3}" height="${c-3}" rx="6" style="fill:${fill};opacity:${op.toFixed(2)}"/>`;
  h+=`<text x="${x+c/2-1}" y="${y+c/2+5}" text-anchor="middle" style="font:600 15px var(--f-mono);fill:var(--ink)">${ch==='G'?'pad':ch==='T'?'tree':ch==='S'&&st===0?'0':val.toFixed(2)}</text>`;
  if(ch==='S')h+=`<text x="${x+6}" y="${y+16}" style="font:600 11px var(--f-body);fill:var(--mute)">start</text>`}
 return h}
AM.stepper('visteps',{steps:VS,draw:drawVi});
'''.replace("@@SN@@", SN).replace("@@G@@", GRIDJ)

LABJS = r'''
const $=id=>document.getElementById(id);const GR=@@G@@,NR=4,NC=5,AC=[[-1,0],[0,1],[1,0],[0,-1]],AR='↑→↓←';
const term=(r,c)=>GR[r][c]==='G'||GR[r][c]==='T';
function mv(r,c,a){const rr=r+AC[a][0],cc=c+AC[a][1];return(rr>=0&&rr<NR&&cc>=0&&cc<NC)?[rr,cc]:[r,c]}
function solve(slip,crash,g){const rew=(r,c)=>GR[r][c]==='G'?10:GR[r][c]==='T'?crash:-1;let V=Array.from({length:NR},()=>Array(NC).fill(0)),it=0;
 const Q=(r,c,a)=>[[1-slip,a],[slip/2,(a+3)%4],[slip/2,(a+1)%4]].reduce((s,[p,b])=>{const[rr,cc]=mv(r,c,b);return s+p*(rew(rr,cc)+g*(term(rr,cc)?0:V[rr][cc]))},0);
 while(it<2000){it++;let d=0;const N=V.map(x=>x.slice());for(let r=0;r<NR;r++)for(let c=0;c<NC;c++){if(term(r,c))continue;const m=Math.max(...[0,1,2,3].map(a=>Q(r,c,a)));d=Math.max(d,Math.abs(m-V[r][c]));N[r][c]=m}V=N;if(d<1e-6)break}
 const P=V.map((row,r)=>row.map((_,c)=>{if(term(r,c))return -1;let b=0,bv=-1e9;for(let a=0;a<4;a++){const q=Q(r,c,a);if(q>bv+1e-9){bv=q;b=a}}return b}));return{V,P,it}}
function draw(){const slip=+$('vslip').value,crash=+$('vcrash').value,g=+$('vgam').value;$('vslipo').textContent=slip.toFixed(2);$('vcrasho').textContent='−'+Math.abs(crash);$('vgamo').textContent=g.toFixed(2);
 const {V,P,it}=solve(slip,crash,g),c=80,x0=10,y0=10;let h='';
 for(let r=0;r<NR;r++)for(let q=0;q<NC;q++){const ch=GR[r][q],x=x0+q*c,y=y0+r*c;const fill=ch==='G'?'var(--ok)':ch==='T'?'var(--bad)':'var(--acc)',op=term(r,q)?0.35:Math.min(0.85,Math.max(0.05,(V[r][q]+8)/20));
  h+=`<rect x="${x}" y="${y}" width="${c-4}" height="${c-4}" rx="6" style="fill:${fill};opacity:${op.toFixed(2)}"/>`;
  if(term(r,q))h+=`<text x="${x+c/2-2}" y="${y+c/2+5}" text-anchor="middle" style="font:600 14px var(--f-body);fill:var(--ink)">${ch==='G'?'pad':'tree'}</text>`;
  else h+=`<text x="${x+c/2-2}" y="${y+32}" text-anchor="middle" style="font:600 14px var(--f-mono);fill:var(--ink)">${V[r][q].toFixed(2)}</text><text x="${x+c/2-2}" y="${y+60}" text-anchor="middle" style="font:700 22px var(--f-body);fill:var(--ink)">${AR[P[r][q]]}</text>`}
 let r=3,q=0,pts=[[r,q]],seen=new Set(['3,0']),wait=false;
 while(!term(r,q)&&pts.length<30){const[rr,cc]=mv(r,q,P[r][q]);if(rr===r&&cc===q){wait=true;break}r=rr;q=cc;if(seen.has(r+','+q)){wait=true;break}seen.add(r+','+q);pts.push([r,q])}
 h+=`<polyline points="${pts.map(([a,b])=>`${x0+b*c+c/2-2},${y0+a*c+c/2-2}`).join(' ')}" style="fill:none;stroke:var(--ink);stroke-width:4;stroke-linecap:round;stroke-linejoin:round;opacity:.55"/>`;
 $('vgrid').innerHTML=h;
 $('vres').innerHTML=`<div><span>Sweeps to settle</span><b class="num">${it}</b></div><div><span>Value of the start</span><b class="num">${V[3][0].toFixed(2)}</b></div><div><span>Planned route</span><b>${wait?'flies '+(pts.length-1)+' moves, then waits for a gust':term(r,q)&&GR[r][q]==='G'?(pts.length-1)+' moves to the pad':'ends at a tree'}</b></div>`}
['vslip','vcrash','vgam'].forEach(i=>$(i).oninput=draw);draw();
'''.replace("@@G@@", GRIDJ)

LESSON = dict(
    num=39, slug="39-mdp", stage=7, stage_name="Reinforcement learning", concept="mdp",
    title="Markov decision processes", short="Markov decision processes",
    lede="How to write down a problem of acting over time: states, actions, chances, rewards and a discount. You will add up a return by hand, work one Bellman update, solve a windy landing field with value iteration, and watch the best plan change as the wind grows.",
    minutes=45, needs="needs Lessons 5 and 13",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-39-mdp.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: the field as an MDP in NumPy, the return of a flight, one Bellman update, value iteration and policy iteration, and the timing of a large field.",
    keyterms=[("markov-decision-process", "Markov decision process"), ("reward", "reward"), ("discount-factor", "discount factor"), ("value-function", "value function"), ("bellman-equation", "Bellman equation"), ("policy", "policy")],
    prev=("Lesson 38 · Diffusion", "The end of Stage 6.", "../38-diffusion/"),
    next=("Lesson 40 · Q-learning and DQN", "Learning values from experience, without a model.", "../40-q-learning/"),
    next_text="Value iteration needed the chances and rewards written down. Lesson 40 learns the same values from experience alone, first in a table and then with a small network.",
    read='Sutton and Barto, <a href="https://incompleteideas.net/book/the-book-2nd.html"><i>Reinforcement Learning: An Introduction</i></a> (2nd edition, free online), chapter 3, finite Markov decision processes. See the <a href="../../sources/#src-suttonbarto">sources page</a>.',
)

CHEAT = dict(
    lede="States, actions, chances, rewards and a discount; values by the Bellman rule; plans by value iteration. Prints on one sheet.",
    key_aria="the return is the sum of rewards discounted by gamma to the power of the step; the value of a state is the best expected reward plus discounted value of the next state",
    key=[(None, "G = r₁ + γ r₂ + γ² r₃ + …", "Return", "calm flight: 1.81"), ("Bellman", "V(s) = max<sub>a</sub> Σ P(s′|s,a) [r + γ V(s′)]", "Value", "best action wins")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#markov-decision-process">Markov decision process</a> describes acting over time. The <a href="../../../glossary/#value-function">value</a> of a state is the best expected <a href="../../../glossary/#return">return</a> from there; the <a href="../../../glossary/#bellman-equation">Bellman equation</a> links each value to its neighbours’, and the best <a href="../../../glossary/#policy">policy</a> picks the action with the largest Q.</p>'),
     dict(h="The five parts", body='<table><tr><td>states</td><td>situations</td></tr><tr><td>actions</td><td>choices</td></tr><tr><td>transitions</td><td>P(s′ | s, a)</td></tr><tr><td>rewards</td><td>score per step</td></tr><tr><td>discount γ</td><td>0.9: ten steps ahead counts 0.35</td></tr></table>'),
     dict(h="Our windy field", body='<table><tr><td>calm</td><td class="eq">gap, 6 moves</td></tr><tr><td>slip 0.2</td><td class="eq">edge, 8 moves</td></tr><tr><td>slip 0.3</td><td class="eq">waits for a gust</td></tr><tr><td>sweeps</td><td class="eq">7 / 67 / 84</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>The state must hold all the future depends on.</li><li>States multiply: 90,000 cells × 100 × 8 = 72 million.</li><li>A plan is only as good as its model.</li><li>The agent optimises the reward you wrote.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>V = {s: 0 for s in states}\nwhile True:                                   # value iteration\n    new = {s: max(sum(p * (r(s2) + gamma * V[s2]) for p, s2 in P[s, a]) for a in A) for s in states}\n    if max(abs(new[s] - V[s]) for s in states) &lt; 1e-6: break\n    V = new\npolicy = {s: argmax over a of Q(s, a)}</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy, so all of it runs in the browser lab.")

C1 = '''import numpy as np, time

GRID = ["...G.",
        "TT.T.",
        ".....",
        "S...."]                     # G pad (+10), T tree (-50), both end the flight; every other move costs -1
STEP, PAD, CRASH, GAMMA = -1.0, 10.0, -50.0, 0.9
NR, NC = len(GRID), len(GRID[0])
CELLS = [(r, c) for r in range(NR) for c in range(NC)]
ACTS = [(-1, 0), (0, 1), (1, 0), (0, -1)]; ARROWS = "↑→↓←"

def ends(s): return GRID[s[0]][s[1]] in "GT"
def move(s, a):
    r, c = s[0] + a[0], s[1] + a[1]
    return (r, c) if 0 <= r < NR and 0 <= c < NC else s          # the edge of the field stops the drone
def reward(s2):
    ch = GRID[s2[0]][s2[1]]
    return PAD if ch == "G" else CRASH if ch == "T" else STEP
def outcomes(s, ai, slip):
    """Where action ai can take the drone, with what chance: as asked, or blown to either side."""
    return [(1 - slip, move(s, ACTS[ai])), (slip / 2, move(s, ACTS[(ai + 3) % 4])), (slip / 2, move(s, ACTS[(ai + 1) % 4]))]

print(len(CELLS), "cells;", sum(ends(s) for s in CELLS), "of them end the flight")
print("action up from (2, 2) with slip 0.2:", outcomes((2, 2), 0, 0.2))'''

C2 = '''rewards = [STEP] * 5 + [PAD]                     # the calm flight: five moves, then the landing
G = sum(GAMMA ** k * r for k, r in enumerate(rewards))
print("return of the calm flight:", round(G, 4))
for k in (1, 3, 10, 30):
    print(f"a reward {k:>2} steps away counts {GAMMA ** k:.3f} of one now")'''

C3 = '''def Q(V, s, ai, slip):
    return sum(p * (reward(s2) + GAMMA * (0 if ends(s2) else V[s2])) for p, s2 in outcomes(s, ai, slip))

def value_iteration(slip, tol=1e-6):
    V = {s: 0.0 for s in CELLS}; sweeps = 0
    while True:
        sweeps += 1
        new = {s: 0.0 if ends(s) else max(Q(V, s, a, slip) for a in range(4)) for s in CELLS}
        change = max(abs(new[s] - V[s]) for s in CELLS); V = new
        if change < tol:
            break
    policy = {s: int(np.argmax([Q(V, s, a, slip) for a in range(4)])) for s in CELLS if not ends(s)}
    return V, policy, sweeps

def show(V, policy):
    for r in range(NR):
        print(" ".join(f"{GRID[r][c]:^7}" if ends((r, c)) else f"{V[(r, c)]:6.2f}{ARROWS[policy[(r, c)]]}" for c in range(NC)))

for slip in (0.0, 0.2, 0.3):
    V, policy, sweeps = value_iteration(slip)
    print(f"\\nslip {slip}: {sweeps} sweeps, value of the start {V[(3, 0)]:.2f}"); show(V, policy)'''

C4 = '''def policy_iteration(slip):
    policy = {s: 0 for s in CELLS if not ends(s)}; rounds = sweeps = 0
    while True:
        rounds += 1; V = {s: 0.0 for s in CELLS}
        while True:                                              # evaluate the current policy
            sweeps += 1
            new = {s: 0.0 if ends(s) else Q(V, s, policy[s], slip) for s in CELLS}
            change = max(abs(new[s] - V[s]) for s in CELLS); V = new
            if change < 1e-6: break
        better = {s: int(np.argmax([Q(V, s, a, slip) for a in range(4)])) for s in policy}
        if better == policy:
            return policy, V, rounds, sweeps
        policy = better

for slip in (0.0, 0.2, 0.3):
    pol, V, rounds, sweeps = policy_iteration(slip)
    print(f"slip {slip}: {rounds} rounds, {sweeps} evaluation sweeps, start value {V[(3, 0)]:.2f}, same policy as value iteration: {pol == value_iteration(slip)[1]}")'''

C5 = '''def big_field(N, seed=0):
    rng = np.random.default_rng(seed); tree = rng.random((N, N)) < 0.1; tree[N - 1, 0] = tree[0, N - 1] = False
    idx = np.arange(N * N).reshape(N, N); nxt = np.zeros((4, N * N), int)
    for a, (dr, dc) in enumerate(ACTS):
        nxt[a] = idx[np.clip(np.arange(N)[:, None] + dr, 0, N - 1), np.clip(np.arange(N)[None, :] + dc, 0, N - 1)].ravel()
    rew = np.where(tree.ravel(), CRASH, STEP); goal = idx[0, N - 1]; rew[goal] = PAD
    done = tree.ravel().copy(); done[goal] = True
    return nxt, rew, done

def fast_value_iteration(nxt, rew, done, slip=0.2, tol=1e-6):
    V = np.zeros(nxt.shape[1]); sweeps = 0
    while True:
        sweeps += 1
        arrive = rew + GAMMA * np.where(done, 0, V)              # value of landing in each cell
        A = arrive[nxt]                                          # 4 actions x all cells at once
        Qs = (1 - slip) * A + slip / 2 * (A[[3, 0, 1, 2]] + A[[1, 2, 3, 0]])
        new = np.where(done, 0, Qs.max(0)); change = np.abs(new - V).max(); V = new
        if change < tol: return V, sweeps

for N in (10, 30, 100):
    field = big_field(N); t = time.perf_counter(); V, sweeps = fast_value_iteration(*field)
    print(f"{N} x {N}: {N * N:>6,} states, {sweeps} sweeps, {1000 * (time.perf_counter() - t):7.1f} ms")'''

NOTEBOOK = [
 ("md", "## 1. The field as an MDP\n\nStates, actions, transitions with wind, rewards and the discount, in a few lines."),
 ("code", C1),
 ("md", "## 2. The return and the discount"),
 ("code", C2),
 ("md", "## 3. Value iteration, in three winds"),
 ("code", C3),
 ("md", "## 4. Policy iteration: fewer rounds, more evaluation"),
 ("code", C4),
 ("md", "## 5. Edge corner: bigger fields, all cells at once\n\nThe same algorithm with NumPy arrays instead of dictionaries."),
 ("code", C5),
 ("md", "## Try changing this\n\n- Set `CRASH = -10.0` in section 1 and run sections 3 and 4 again. Which route does slip 0.2 take now?\n- Add a building: a cell the drone cannot enter. Which function do you change?\n- Give the pad a reward of +100. Does the drone in slip 0.3 still wait?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l39_yt.py"))

F = "../lessons/39-mdp/"
TERMS = [
 dict(id="agent", name="Agent", also="learner, controller", defn="The part of a reinforcement-learning system that chooses actions, from what it observes, to collect as much reward as possible over time.",
      phys="In Lesson 39 the agent is the drone’s planner, choosing up, right, down or left in each cell.", first=(F + "#why", "Lesson 39 · 1 From predicting to acting"), rel=["environment", "policy"]),
 dict(id="environment", name="Environment", also="world, task", defn="Everything outside the agent: it receives each action and replies with a new state and a reward.",
      phys="The windy field is the environment: it moves the drone, sometimes sideways, and scores each move.", first=(F + "#why", "Lesson 39 · 1 From predicting to acting"), rel=["agent", "state"]),
 dict(id="state", name="State", also="situation, observation (when fully seen)", defn="A description of the situation that holds everything the agent needs to choose its next action.",
      phys="A cell of the field is a state; with battery and wind added, the count grows to millions.", first=(F + "#why", "Lesson 39 · 1 From predicting to acting"), rel=["markov-decision-process", "markov-property"]),
 dict(id="reward", name="Reward", also="reward signal, payoff", defn="The number the environment returns after each action, saying how good that step was; the agent tries to maximise their discounted sum.",
      phys="Landing +10, a tree −50, any other move −1: change −50 to −10 and the drone’s route changes.", first=(F + "#why", "Lesson 39 · 1 From predicting to acting"), rel=["return", "agent"]),
 dict(id="markov-decision-process", name="Markov decision process", also="MDP", defn="A model of acting over time made of states, actions, transition chances, rewards and a discount, in which the next state depends only on the present state and action.",
      phys="The course’s 4 × 5 landing field is an MDP with 20 states and 4 actions.", first=(F + "#parts", "Lesson 39 · 2 The five parts"), rel=["markov-property", "policy", "value-iteration"]),
 dict(id="policy", name="Policy", also="π, strategy, controller", defn="A rule that gives the action to take in each state (or a chance for each action).",
      phys="In calm air the best policy flies through the gap; in wind slip 0.2 it goes round the edge.", first=(F + "#parts", "Lesson 39 · 2 The five parts"), rel=["value-function", "agent"]),
 dict(id="return", name="Return", also="discounted return, G", defn="The sum of the rewards from now on, each later one multiplied by one more factor of the discount.",
      phys="The calm flight, five moves at −1 then +10, has a return of 1.81 with discount 0.9.", first=(F + "#return", "Lesson 39 · 3 Adding up rewards"), rel=["discount-factor", "reward"]),
 dict(id="discount-factor", name="Discount factor", also="γ, gamma", defn="The number between 0 and 1 by which each later reward is multiplied once more; it sets how far ahead the agent looks.",
      phys="At γ = 0.9 a reward ten steps away counts 0.35 of one now; the agent looks about ten steps ahead.", first=(F + "#return", "Lesson 39 · 3 Adding up rewards"), rel=["return"]),
 dict(id="value-function", name="Value function", also="V(s), state value; Q(s, a), action value", defn="The expected return from a state (V) or from taking an action in a state (Q), when acting well afterwards.",
      phys="The drone’s start is worth 1.81 in calm air and −5.68 in wind slip 0.2.", first=(F + "#bellman", "Lesson 39 · 4 The Bellman equation"), rel=["bellman-equation", "policy"]),
 dict(id="bellman-equation", name="Bellman equation", also="Bellman optimality equation", defn="The rule that the value of a state equals the best, over actions, of the expected next reward plus the discounted value of the next state.",
      phys="Below the gap in wind, Q(up) = −5.45 and Q(right) = −4.70, so the drone turns right.", first=(F + "#bellman", "Lesson 39 · 4 The Bellman equation"), rel=["value-function", "value-iteration"]),
 dict(id="value-iteration", name="Value iteration", also="dynamic programming", defn="A method that solves an MDP by applying the Bellman equation to every state again and again until the values stop changing.",
      phys="The landing field settles in 7 sweeps in calm air and 67 in wind slip 0.2.", first=(F + "#vi", "Lesson 39 · 5 Value iteration"), rel=["bellman-equation", "markov-decision-process"]),
]
