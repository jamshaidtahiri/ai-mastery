"""Lesson 40 · Q-learning and DQN.
Experiments (course machine, Intel Xeon 2.10 GHz, /home/user/s7/l40):
1. Tabular Q-learning on Lesson 39's field (slip 0.2, tree -50, gamma 0.9), start cell fixed, epsilon from 1 down to 0.05 over the first half,
   step size 1/n^0.7 per state-action; agreement of the greedy policy with value iteration's over the 16 flying cells, 5 seeds:
   2,000 flights 75-88%; 10,000 81-94%; 50,000: 4 of 5 seeds 100%, one 94%; V(start) -5.67 to -5.72 against -5.678 (the notebook's own q_learning, seeds 0-4).
2. A 1-D landing task (l40_land.py): height 10-20 m, speed -2..0 m/s, steps of 0.25 s, actions sink/hold/brake (-2, 0, +2 m/s^2), gusts N(0, 0.1) m/s per step;
   touchdown within 1 m/s +10, faster -10, 200 steps or above 40 m -20, every step -0.1. Test: 1,000 flights, seed 123.
   Random 3.3% soft; hand rule from stopping distance 99.6% soft, 27.8 steps; DQN (2-64-64-3, Adam 1e-3, replay 20,000, batch 64, target copied
   every 500 steps, gamma 0.97, 40,000 steps, about 50-60 s): seeds 99.4%, 83.4%, 94.2%, 23.2/82.7/22.2 steps. No target network: 93.7, 91.2, 97.0%.
   No replay (last 64 steps as the batch): 0%, 95.8%, 97.5%. A first reward version (timeout -10 after 400 steps, step -0.05, gamma 0.99, start at rest)
   learned to hover in 2 of 3 runs (0% soft, all 400 steps).
Paper: Mnih and others, Playing Atari with Deep Reinforcement Learning, arXiv 1312.5602 (2013): seven Atari 2600 games, raw pixels, better than all previous
approaches on six, above a human expert on three; experience replay of the one million most recent frames, minibatches of 32; the previous iteration's
weights held fixed in the loss (the paper does not use the term target network)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l40_results.json")))
L39 = json.load(open(os.path.join(HERE, "l39_results.json")))
T = R["tab"]; pct = lambda x: f"{100 * x:.1f}%"
F_, NT, NR_ = R["full"], R["notarget"], R["noreplay"]
rng_ = lambda xs: f"{round(100 * min(xs))}% to {round(100 * max(xs))}%"

S = []
S.append(dict(id="why", toc="Learning without a map", h2="Learning without a map", body=f'''
  <p>Lesson 39 solved the windy field because it knew everything: every chance, every reward. A real drone does not get that table. It has to learn what works by flying, the way you learn a new road by riding it, not by reading the council’s traffic data.</p>
  <p>This lesson keeps the goal, the best value for each state and action, and drops the model. The agent flies, sees what happens, and nudges its numbers a little after every step. First with a table of numbers on the same field, so we can compare with the exact answer; then with a small network, for a task where no table could list every state.</p>
'''))

STEPS = stepper_html("tdsteps", "Worked example: one Q-learning update",
    "One move of the drone, and the change it makes to one number in the table. Press Play, or use Back and Next.",
    "Step-through of a single Q-learning update: the old value, the reward, the best value at the next cell, the target, the error and the new value", viewbox="0 0 420 300")

S.append(dict(id="td", toc="The update", h2="Learning from one step", body=f'''
  <p>Q-learning keeps a table with one number Q(s, a) for each cell and action, starting at 0. After each move it has four facts: where it was (s), what it did (a), the reward r, and where it ended up (s′). It then moves Q(s, a) a little towards a better guess:</p>
  <p class="eq">Q(s, a) ← Q(s, a) + α · [ r + γ · max<sub>a′</sub> Q(s′, a′) − Q(s, a) ]</p>
  <p>The part in brackets is the <a href="{G}td-error">temporal-difference error</a>: the reward just seen plus the best value the table already gives the next cell, minus what the table said before. It is surprise. If the move went better than expected, Q goes up; worse, it goes down. α is the step size, how far to move each time. It is Lesson 39’s Bellman update, done for one sampled move instead of averaging over all outcomes with known chances.</p>
  {STEPS}
  <p><b>Explore or exploit.</b> If the drone always takes the action with the highest Q, it may never discover that another route is better. The simple fix is <a href="{G}epsilon-greedy">ε-greedy</a>: with chance ε pick a random action, otherwise the best one. It is like trying a new tea stall now and then instead of always going back to the usual one. We start with ε = 1 (all random) and lower it to 0.05 over the first half of training.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="field", toc="Back on the field", h2="Q-learning on the windy field", body=f'''
  <p>On Lesson 39’s field with wind slip 0.2, the agent starts every flight at the bottom left and never sees the chances, only what happens. After each batch of flights we compare its best action in each of the 16 flying cells with the exact answer from value iteration (five runs with different random seeds):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>flights</th><th>cells where it agrees with the exact plan</th><th>its value of the start (exact: {T["vi"]:.2f})</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{int(k):,}</td><td>{rng_(T[k]["agree"])}</td><td>{min(T[k]["v"]):.2f} to {max(T[k]["v"]):.2f}</td></tr>' for k in ("2000", "10000", "50000"))}
  </tbody></table></div>
  <p>With enough experience it finds the same plan as the method that knew everything: after 50,000 flights, four runs out of five agree in every cell, and the values match to about 0.04. The cells it gets wrong last are the ones it rarely visits, such as the corner far from any good route. That is the deal of learning without a model: it works, but it needs a lot of experience, and 50,000 real flights are not cheap. That is why so much reinforcement learning happens in simulation first.</p>
'''))

S.append(dict(id="dqn", toc="DQN", h2="When the table is too big: a network for Q", body=f'''
  <p>The table had 20 × 4 numbers. Now take a drone descending to land, whose state is its height and its vertical speed, both real numbers. There are infinitely many states; no table can hold them, and the agent would never visit the same one twice. The answer is to replace the table with a small network that takes the state and outputs one Q value per action: a <a href="{G}deep-q-network">deep Q-network</a> (DQN). States it never saw get sensible values because they are close to ones it did see, the same generalisation as any network in Stage 4.</p>
  <p>Training it with the update above, one step at a time, tends to go wrong, because consecutive steps are almost the same and the target moves every time the network changes. Two fixes make it work:</p>
  <ul>
   <li><b><a href="{G}experience-replay">Experience replay</a>:</b> keep the last many thousands of moves in a buffer, and train on a random handful each time. Random batches are far less alike than consecutive steps.</li>
   <li><b>A target network:</b> compute the targets with a copy of the network that is only updated now and then, so the goal does not shift with every step.</li>
  </ul>
  <p>The idea took off with Mnih and colleagues’ 2013 paper “Playing Atari with Deep Reinforcement Learning”: one network learned seven Atari 2600 games from raw pixels, beat all earlier methods on six and a human expert on three. It already used experience replay, of the one million most recent frames with batches of 32, and held the previous step’s weights fixed when computing the loss; the separate, slowly updated copy came later.</p>
'''))

f0 = F_
S.append(dict(id="landing", toc="Landing a drone", h2="Our experiment: a DQN lands a drone", body=f'''
  <p>The task: start 10 to 20 m up, falling at up to 2 m/s, with gusts. Every quarter of a second choose to sink faster, hold the speed, or brake (−2, 0 or +2 m/s²). Touch down at 1 m/s or less: +10; faster: −10; still flying after 50 seconds: −20; each step costs 0.1 for battery. The network has two inputs, two hidden layers of 64 and three outputs, {R["params"]:,} weights. We tested every policy on the same 1,000 flights:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>policy</th><th>soft landings</th><th>average steps</th></tr></thead><tbody>
   <tr><td>random actions</td><td class="num">{pct(R["random"][0])}</td><td class="num">{R["random"][1]:.0f}</td></tr>
   <tr><td>a hand rule from physics (brake when the stopping distance is close)</td><td class="num">{pct(R["rule"][0])}</td><td class="num">{R["rule"][1]:.1f}</td></tr>
   <tr><td>DQN, three training runs</td><td class="num">{", ".join(pct(x[0]) for x in F_)}</td><td class="num">{", ".join(f"{x[1]:.1f}" for x in F_)}</td></tr>
   <tr><td>DQN without the target network</td><td class="num">{", ".join(pct(x[0]) for x in NT)}</td><td class="num">{", ".join(f"{x[1]:.1f}" for x in NT)}</td></tr>
   <tr><td>DQN without replay (the last 64 steps as the batch)</td><td class="num">{", ".join(pct(x[0]) for x in NR_)}</td><td class="num">{", ".join(f"{x[1]:.1f}" for x in NR_)}</td></tr>
  </tbody></table></div>
  <p>Knowing nothing about physics, the DQN learned to land, in the best run as reliably as the hand rule and in fewer steps, because it learned to fall faster before braking. Two cautions in the same table. Runs differ: one landed softly only {pct(F_[1][0])} of the time. And without replay one run failed completely, never landing at all; here the target network made little difference, a reminder to test such parts on your own task rather than take them on trust. Each run took about a minute of training on the course machine’s processor.</p>
  <p><b>Our first reward was wrong.</b> In a first version, running out of time cost no more than a crash and every step was cheap. Two of three runs learned to hover until time ran out: they never landed, because hovering never crashed. The agent did exactly what the numbers paid for. We made running out of time cost more and the problem went away. Expect to spend real effort on rewards.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Learning lab", h2="Try it: watch Q-learning learn the field", body='''
  <p>The windy field from Lesson 39, slip 0.2, now learned by flying. Each cell shows the best Q value the agent has so far and its chosen action; cells that already agree with the exact plan are outlined. Press the buttons to fly more.</p>
  <p class="btns"><button type="button" class="am-btn" id="qfly1">Fly 100 flights</button><button type="button" class="am-btn" id="qfly2">Fly 2,000 flights</button><button type="button" class="am-btn" id="qreset">Start again</button></p>
  <div class="ctl"><label for="qeps">Exploration ε</label><input type="range" id="qeps" min="0" max="1" step="0.05" value="0.2"><output id="qepso" class="num">0.20</output></div>
  <svg id="qgrid" viewBox="0 0 420 340" width="420" role="img" aria-label="The field with each cell's learned value and action"></svg>
  <div class="res" id="qres" aria-live="polite"></div>
  <ol class="try">
   <li>Fly 100 flights at a time. How many flights until the start cell’s value is near −5.7?</li>
   <li>Set ε to 0 and start again. Does the agent still find the edge route? Why not?</li>
   <li>Which cells agree last? Why are those the slow ones?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: small to run, costly to train", body=f'''
  <ul>
   <li><b>Measured, size:</b> the landing network has {R["params"]:,} weights, {R["params"] * 4 / 1000:.1f} kB as 32-bit numbers. It fits any microcontroller with a few tens of kB of memory.</li>
   <li><b>Measured, deciding:</b> one decision took {R["numpy_ms"] * 1000:.0f} µs in plain NumPy and {R["torch_ms"] * 1000:.0f} µs in PyTorch, in a plain Python script on the course machine; at four decisions a second the drone’s processor is almost idle. Inside Jupyter on the same machine the NumPy version measured about 28 µs, so time it on the setup you will actually use.</li>
   <li><b>Measured, learning:</b> 40,000 training steps, about 1,000 simulated flights, took about a minute. Learning is the expensive part, and it happens in simulation, not on the drone.</li>
   <li><b>Replay memory:</b> 20,000 moves of 7 numbers in 32 bits is 560 kB, small here; for pictures, as in the Atari work, replay is the biggest memory cost.</li>
   <li><b>On a small board</b> times will differ, but the pattern holds: train big in simulation, then run the small trained network on board.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where Q-learning and DQN are used", body='''
  <ul>
   <li><b>Control in simulation:</b> landing, balancing and routing tasks learned in a simulator and then tested carefully on the real machine.</li>
   <li><b>Scheduling and resources:</b> when to charge, which job to run next, how to set a thermostat, where the actions are few and the state is large.</li>
   <li><b>Games:</b> the Atari results started deep reinforcement learning as a field.</li>
  </ul>
  <p>The cautions are the lesson’s two surprises. Learning needs a lot of experience, so it needs a simulator, and a simulator is never exactly the real world: a policy that lands every time in our 1-D model has never met a crosswind. And the agent optimises the reward you wrote, as our hovering drone showed. Test learned policies on cases they were not trained on before they fly.</p>
'''))

S.append(dict(id="sarsa", toc="SARSA", num=False, fold=True, h2="SARSA: learning the policy you actually follow", body='''
  <p>Q-learning’s target uses the best next action, max Q(s′, a′), even while the agent is still exploring. A close cousin, SARSA, uses the action the agent will actually take next, Q(s′, a′) with a′ chosen by ε-greedy. It learns the value of the exploring policy itself, random slips included, so near the trees it learns to be more careful while it is still exploring. When exploration is switched off at the end, the two give the same answer on our field; they differ when mistakes during learning are themselves costly, which is why SARSA-style learning suits learning on a real machine.</p>
'''))

ROUTE = [("Learning from experience", "Sections 1–3 · no map, the update, back on the field", ["why", "td", "field"]),
         ("A network for Q", "Sections 4–5 · DQN, and landing a drone", ["dqn", "landing"]),
         ("Try and size it", "Sections 6–8, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Q(s, a) = −4.0, the reward is −1, the best Q at the next cell is −5.0, γ = 0.9 and α = 0.1. What is the new Q(s, a)?", ["−5.5", "−4.15", "−4.5", "−3.85"], 1, "Target −1 + 0.9 × −5.0 = −5.5; error −1.5; −4.0 + 0.1 × −1.5 = −4.15.",
   ["That is the target, not the new value.", None, "That takes half the step, not α = 0.1.", "The error is negative, so Q goes down."]],
  ["Why does ε-greedy pick a random action now and then?", ["To make training faster on every single step, since random moves are cheaper to compute", "So the agent can find out whether actions it does not favour are better", "Because the best action is unknown at the end", "To add noise to the rewards"], 1, "Without exploring, it may never try the route that is actually best.",
   ["Random moves cost reward in the short run.", None, "At the end the best action is known; ε is lowered.", "It changes actions, not rewards."]],
 ],
 "q2": [
  ["Without experience replay, what went wrong in one of our runs?", ["It trained ten times slower, because every batch had to be read from the disk", "It never learned to land at all", "It crashed on every flight", "Nothing; replay made no difference"], 1, "That run hovered to the time limit: 0% soft landings. The other two worked.",
   ["Speed was similar.", None, "It hovered rather than crashed.", "One of three runs failed completely."]],
  ["Our first reward version learned to hover. Why?", ["The network was too small to tell hovering apart from landing, so it picked one at random", "Running out of time cost no more than a crash, and hovering never crashed", "The gusts were too strong to land", "The discount was set to 0"], 1, "The agent optimises what the rewards pay for. Making a timeout cost more fixed it.",
   ["The same network later landed.", None, "The same gusts later allowed landing.", "The discount was 0.99."]],
 ],
 "final": [
  ["What does Q-learning need that value iteration did not?", ["The chances of every outcome, written down before it starts", "Experience: many moves actually tried", "A network", "A larger field"], 1, "It learns from sampled moves instead of a written-down model.",
   ["That is what value iteration needs, and Q-learning does not.", None, "A table is enough on the field.", "The field is the same."]],
  ["What is the temporal-difference error?", ["The difference between the outputs of two separate networks", "Reward plus discounted best next value, minus the current estimate", "The chance of a slip", "The number of steps left"], 1, "It measures surprise, and the update moves Q by α times it.",
   ["It involves one estimate and one target.", None, "The slip is part of the world, not the error.", "Steps are not part of it."]],
  ["After 50,000 flights on the windy field, how did Q-learning compare with value iteration?", ["It found a better plan than value iteration did, because it flew the field for real", "Four of five runs chose the same action in every cell", "It never matched", "It needed only 100 flights"], 1, "Agreement 100% in four runs, 94% in one; values within about 0.04.",
   ["Value iteration is exact; it cannot be beaten.", None, "It did match.", "100 flights were far too few."]],
  ["Why can a table not hold Q for the landing task?", ["The task has only three actions, and a table needs at least four columns", "Height and speed are real numbers, so the states never repeat", "Tables cannot hold negative numbers", "The rewards change over time"], 1, "A network generalises from states it saw to nearby ones it did not.",
   ["Few actions are fine for a table.", None, "Tables hold any numbers.", "The rewards are fixed."]],
  ["What does experience replay do?", ["Plays back the best flight to the user at the end, so they can check the route", "Trains on random batches from a memory of past moves", "Repeats the last action twice in every state", "Makes the simulator run faster"], 1, "Random batches are less alike than consecutive steps, which keeps training steady.",
   ["It is about training, not showing.", None, "It does not change actions.", "It does not change the simulator."]],
  ["What did the 2013 Atari paper report?", ["One network that learned seven Atari games from raw pixels", "A chess program that beat the reigning world champion in a match", "A robot that taught itself to walk across a room in a day", "A model that only ever learned to play a single game, Pong"], 0, "Seven Atari 2600 games, better than previous methods on six and a human expert on three.",
   [None, "That was a different, much older system.", "That is a different line of work.", "It played seven games."]],
  ["How long did one landing decision take in plain NumPy on the course machine?", ["About 8 microseconds", "About 8 milliseconds", "About 1 second", "About 80 milliseconds"], 0, "A 4,547-weight network is tiny; deciding costs almost nothing.",
   [None, "A thousand times too long.", "Far too long.", "Ten thousand times too long."]],
  ["Our DQN landed softly in nearly every test flight. What should you still do before it flies a real drone?", ["Nothing more: a thousand soft landings in testing prove that it is safe to fly", "Test it on cases it never trained on, such as crosswinds", "Make the network larger", "Train it for one more epoch"], 1, "A simulator is never the real world, and the policy has only met what the simulator showed it.",
   ["The test only covers the simulator.", None, "Size does not fix the gap.", "More of the same training does not add new cases."]],
 ],
}

VI_POL = json.dumps(L39["runs"]["0.2"]["pol"]); GRIDJ = json.dumps(L39["grid"])
STEPSJS = r'''
const TS=[['The move','The drone was in a cell and flew up. Its table says Q(cell, up) = −4.0.'],['The reward','The move used battery: reward −1.'],
 ['Look ahead','At the cell it reached, the best Q in the table is −5.0.'],['The target','r + γ × best next = −1 + 0.9 × (−5.0) = −5.5.'],
 ['The error','target − old = −5.5 − (−4.0) = −1.5: worse than expected.'],['The step','new = old + α × error = −4.0 + 0.1 × (−1.5) = −4.15.'],
 ['Repeat','One small step towards the target. After many moves the numbers settle on the true values.']];
function drawTd(st){const rows=[['old Q(s,a)','−4.0'],['reward r','−1'],['best Q at s′','−5.0'],['target','−5.5'],['error','−1.5'],['new Q(s,a)','−4.15']];let h='';
 rows.forEach((r,i)=>{const on=i<=st-0||(st===6),y=20+i*44;h+=`<rect x="40" y="${y}" width="340" height="36" rx="8" style="fill:var(--acc);opacity:${i===Math.min(st,5)?0.45:on?0.15:0.04}"/>`;
  h+=`<text x="60" y="${y+24}" style="font:600 15px var(--f-body);fill:var(--ink);opacity:${on?1:0.3}">${r[0]}</text><text x="360" y="${y+24}" text-anchor="end" style="font:600 16px var(--f-mono);fill:var(--ink);opacity:${on?1:0.3}">${r[1]}</text>`});
 return h}
AM.stepper('tdsteps',{steps:TS,draw:drawTd});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const GR=@@G@@,VP=@@P@@,NR=4,NC=5,AC=[[-1,0],[0,1],[1,0],[0,-1]],AR='↑→↓←',SLIP=0.2,GM=0.9;
const term=(r,c)=>GR[r][c]==='G'||GR[r][c]==='T';const rew=(r,c)=>GR[r][c]==='G'?10:GR[r][c]==='T'?-50:-1;
function mv(r,c,a){const rr=r+AC[a][0],cc=c+AC[a][1];return(rr>=0&&rr<NR&&cc>=0&&cc<NC)?[rr,cc]:[r,c]}
let Q,N,flights,seed;function rnd(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
function reset(){Q={};N={};for(let r=0;r<NR;r++)for(let c=0;c<NC;c++)for(let a=0;a<4;a++){Q[r+','+c+','+a]=0;N[r+','+c+','+a]=0}flights=0;seed=12345;draw()}
const best=(r,c)=>{let b=0,bv=-1e9;for(let a=0;a<4;a++){const q=Q[r+','+c+','+a];if(q>bv+1e-12){bv=q;b=a}}return[b,bv]};
function fly(n){const eps=+$('qeps').value;for(let i=0;i<n;i++){let r=3,c=0;for(let k=0;k<200;k++){const a=rnd()<eps?Math.floor(rnd()*4):best(r,c)[0];
  const u=rnd(),b=u<1-SLIP?a:(u<1-SLIP/2?(a+3)%4:(a+1)%4);const[r2,c2]=mv(r,c,b),rr=rew(r2,c2),key=r+','+c+','+a;
  const target=term(r2,c2)?rr:rr+GM*best(r2,c2)[1];N[key]++;Q[key]+=(target-Q[key])/Math.pow(N[key],0.7);r=r2;c=c2;if(term(r,c))break}flights++}draw()}
function draw(){$('qepso').textContent=(+$('qeps').value).toFixed(2);const c=80,x0=10,y0=10;let h='',agree=0,tot=0;
 for(let r=0;r<NR;r++)for(let q=0;q<NC;q++){const ch=GR[r][q],x=x0+q*c,y=y0+r*c;
  if(term(r,q)){h+=`<rect x="${x}" y="${y}" width="${c-4}" height="${c-4}" rx="6" style="fill:${ch==='G'?'var(--ok)':'var(--bad)'};opacity:.35"/><text x="${x+c/2-2}" y="${y+c/2+5}" text-anchor="middle" style="font:600 14px var(--f-body);fill:var(--ink)">${ch==='G'?'pad':'tree'}</text>`;continue}
  const[b,bv]=best(r,q),seen=[0,1,2,3].some(a=>N[r+','+q+','+a]>0),ok=seen&&b===VP[r+','+q];tot++;if(ok)agree++;
  h+=`<rect x="${x}" y="${y}" width="${c-4}" height="${c-4}" rx="6" style="fill:var(--acc);opacity:${seen?Math.min(0.85,Math.max(0.08,(bv+10)/20)).toFixed(2):0.04};stroke:var(--ink);stroke-width:${ok?3:0}"/>`;
  h+=`<text x="${x+c/2-2}" y="${y+32}" text-anchor="middle" style="font:600 14px var(--f-mono);fill:var(--ink)">${seen?bv.toFixed(2):'?'}</text><text x="${x+c/2-2}" y="${y+60}" text-anchor="middle" style="font:700 22px var(--f-body);fill:var(--ink)">${seen?AR[b]:''}</text>`}
 $('qgrid').innerHTML=h;$('qres').innerHTML=`<div><span>Flights so far</span><b class="num">${flights.toLocaleString()}</b></div><div><span>Cells that agree with the exact plan</span><b class="num">${agree} of ${tot}</b></div><div><span>Value of the start (exact −5.68)</span><b class="num">${best(3,0)[1].toFixed(2)}</b></div>`}
$('qfly1').onclick=()=>fly(100);$('qfly2').onclick=()=>fly(2000);$('qreset').onclick=reset;$('qeps').oninput=draw;reset();
'''.replace("@@G@@", GRIDJ).replace("@@P@@", VI_POL)

LESSON = dict(
    num=40, slug="40-q-learning", stage=7, stage_name="Reinforcement learning", concept="qlearn",
    title="Q-learning and DQN", short="Q-learning and DQN",
    lede="Learn the best actions by trying them, with no model of the world. You will work one Q-learning update by hand, watch a table learn Lesson 39’s windy field, then train a small network that lands a simulated drone, and see what replay, a target network and a badly chosen reward do.",
    minutes=50, needs="needs Lessons 22 and 39",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-40-q-learning.ipynb", browser=False,
    nb_note="Sections 1 to 3 are plain NumPy; section 4 trains a DQN with PyTorch, so run the notebook in Colab or on your own computer, not the in-browser lab. Training takes about a minute on a laptop processor.",
    pip="torch numpy matplotlib jupyterlab",
    nb_intro="Now build it yourself: Q-learning on the windy field in NumPy, compared cell by cell with value iteration, then the landing task, a hand rule, and a DQN with replay and a target network in PyTorch.",
    keyterms=[("q-learning", "Q-learning"), ("td-error", "temporal-difference error"), ("epsilon-greedy", "ε-greedy"), ("deep-q-network", "DQN"), ("experience-replay", "experience replay")],
    prev=("Lesson 39 · Markov decision processes", "States, rewards and value iteration.", "../39-mdp/"),
    next=("Lesson 41 · Policy gradients and PPO", "Learning the policy directly.", "../41-policy-gradients/"),
    next_text="Q-learning picks the action with the highest value, which needs a small list of actions. Lesson 41 learns the policy itself, which works for steering angles and for the words of a language model.",
    read='Sutton and Barto, <a href="https://incompleteideas.net/book/the-book-2nd.html"><i>Reinforcement Learning: An Introduction</i></a> (2nd edition), chapter 6, temporal-difference learning. The paper: Mnih and others, <a href="https://arxiv.org/abs/1312.5602">Playing Atari with Deep Reinforcement Learning</a> (2013).',
)

CHEAT = dict(
    lede="Learn Q from experience, one move at a time; with a network when the states are too many. Prints on one sheet.",
    key_aria="Q of s and a moves by alpha times the reward plus gamma times the best next Q minus the old Q",
    key=[(None, "Q(s,a) ← Q(s,a) + α [ r + γ max Q(s′,·) − Q(s,a) ]", "Update", "−4.0 → −4.15"), ("DQN", "loss = (Q<sub>net</sub>(s,a) − (r + γ max Q<sub>target</sub>(s′,·)))²", "Network", "replay + target")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#q-learning">Q-learning</a> nudges a table towards the reward plus the best value of the next state; the gap is the <a href="../../../glossary/#td-error">TD error</a>. <a href="../../../glossary/#epsilon-greedy">ε-greedy</a> keeps exploring. A <a href="../../../glossary/#deep-q-network">DQN</a> replaces the table with a network, steadied by <a href="../../../glossary/#experience-replay">experience replay</a> and a target network.</p>'),
     dict(h="On the windy field", body='<table><tr><td>2,000 flights</td><td class="eq">75–88% agree</td></tr><tr><td>10,000</td><td class="eq">81–94%</td></tr><tr><td>50,000</td><td class="eq">4 of 5 runs 100%</td></tr><tr><td>start value</td><td class="eq">−5.68</td></tr></table>'),
     dict(h="Landing a drone", body='<table><tr><td>random</td><td class="eq">3.3% soft</td></tr><tr><td>hand rule</td><td class="eq">99.6%</td></tr><tr><td>DQN runs</td><td class="eq">99.4 / 83.4 / 94.2%</td></tr><tr><td>no replay</td><td class="eq">one run 0%</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Learning needs lots of experience: use a simulator.</li><li>Runs differ: train several.</li><li>Check the reward: ours first learned to hover.</li><li>Test outside the training cases.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>a = random_action() if rand() &lt; eps else argmax(Q[s])\ns2, r, done = env.step(a)\ntarget = r if done else r + gamma * max(Q[s2])\nQ[s][a] += alpha * (target - Q[s][a])                 # Q-learning\n# DQN: sample a batch from replay; target from a slowly updated copy of the network</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 3 are plain NumPy; section 4 needs PyTorch, "
          "so run it in Colab or on your own computer.")

LAND = open(os.path.join(HERE, "l40_land.py")).read().split("rnd=np.random.default_rng(0)")[0].rstrip()

C1 = '''import numpy as np, time, copy

GRID = ["...G.", "TT.T.", ".....", "S...."]     # Lesson 39's field: pad +10, trees -50, every other move -1
NR, NC, GAMMA, SLIP = 4, 5, 0.9, 0.2
ACTS = [(-1, 0), (0, 1), (1, 0), (0, -1)]; ARROWS = "↑→↓←"
CELLS = [(r, c) for r in range(NR) for c in range(NC)]
def ends(s): return GRID[s[0]][s[1]] in "GT"
def move(s, a):
    r, c = s[0] + a[0], s[1] + a[1]
    return (r, c) if 0 <= r < NR and 0 <= c < NC else s
def reward(s): return 10.0 if GRID[s[0]][s[1]] == "G" else -50.0 if GRID[s[0]][s[1]] == "T" else -1.0

def fly_one_move(s, a, rng):
    """The world: the agent only sees what happens, never these chances."""
    u = rng.random()
    b = a if u < 1 - SLIP else (a + 3) % 4 if u < 1 - SLIP / 2 else (a + 1) % 4
    s2 = move(s, ACTS[b]); return s2, reward(s2), ends(s2)

# Lesson 39's exact answer, to compare with later
def exact_policy():
    V = {s: 0.0 for s in CELLS}
    Qv = lambda s, a: sum(p * (reward(s2) + GAMMA * (0 if ends(s2) else V[s2])) for p, s2 in
                          [(1 - SLIP, move(s, ACTS[a])), (SLIP / 2, move(s, ACTS[(a + 3) % 4])), (SLIP / 2, move(s, ACTS[(a + 1) % 4]))])
    for _ in range(200):
        V = {s: 0.0 if ends(s) else max(Qv(s, a) for a in range(4)) for s in CELLS}
    return {s: int(np.argmax([Qv(s, a) for a in range(4)])) for s in CELLS if not ends(s)}, V
EXACT, V_EXACT = exact_policy()
print("exact value of the start:", round(V_EXACT[(3, 0)], 3))'''

C2 = '''def q_learning(flights, seed=0, eps_end=0.05):
    rng = np.random.default_rng(seed)
    Q = {(s, a): 0.0 for s in CELLS for a in range(4)}; N = dict.fromkeys(Q, 0)
    for f in range(flights):
        eps = max(eps_end, 1 - f / (0.5 * flights))           # explore a lot at first, little at the end
        s = (3, 0)
        for _ in range(200):
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax([Q[(s, b)] for b in range(4)]))
            s2, r, done = fly_one_move(s, a, rng)
            target = r if done else r + GAMMA * max(Q[(s2, b)] for b in range(4))
            N[(s, a)] += 1
            Q[(s, a)] += (target - Q[(s, a)]) / N[(s, a)] ** 0.7    # step size shrinks with visits
            s = s2
            if done: break
    return Q

def agreement(Q):
    chosen = {s: int(np.argmax([Q[(s, a)] for a in range(4)])) for s in EXACT}
    return np.mean([chosen[s] == EXACT[s] for s in EXACT])

for flights in (2000, 10000):
    t = time.perf_counter(); Q = q_learning(flights)
    print(f"{flights:>6} flights: agrees in {agreement(Q):.0%} of cells, start value {max(Q[((3, 0), a)] for a in range(4)):.2f}, {time.perf_counter() - t:.1f} s")'''

C3 = LAND + '''

def rule(s):
    """A hand rule from physics: a target sinking speed that shrinks near the ground."""
    h, v = s
    target = -min(3.0, max(0.5, 0.6 * np.sqrt(2 * 2.0 * max(h, 0))))
    return 2 if v < target - 0.25 else 0 if v > target + 0.25 else 1

rnd = np.random.default_rng(0)
print("random actions: soft, steps, return =", evaluate(lambda s: int(rnd.integers(3))))
print("hand rule:      soft, steps, return =", evaluate(rule))'''

C4 = '''import torch, torch.nn as nn
torch.set_num_threads(2)

def feats(s): return torch.tensor([[s[0] / 20.0, s[1] / 4.0]], dtype=torch.float32)

def train_dqn(seed=0, steps=40000, gamma=0.97, batch=64, sync=500, memory=20000, use_replay=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
    target_net = copy.deepcopy(net); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    S = np.zeros((memory, 2), np.float32); A = np.zeros(memory, int); Rw = np.zeros(memory, np.float32)
    S2 = np.zeros((memory, 2), np.float32); D = np.zeros(memory, np.float32)
    env = Landing(seed); s = env.reset(); n = 0
    for t in range(steps):
        eps = max(0.05, 1 - t / (0.3 * steps))
        with torch.no_grad():
            a = int(rng.integers(3)) if rng.random() < eps else int(net(feats(s)).argmax())
        s2, r, done, _ = env.step(a)
        i = n % memory; S[i] = [s[0] / 20, s[1] / 4]; A[i] = a; Rw[i] = r; S2[i] = [s2[0] / 20, s2[1] / 4]; D[i] = float(done); n += 1
        s = env.reset() if done else s2
        if n >= 1000:
            idx = rng.integers(0, min(n, memory), batch) if use_replay else np.array([(n - 1 - k) % memory for k in range(batch)])
            with torch.no_grad():
                y = torch.tensor(Rw[idx]) + gamma * (1 - torch.tensor(D[idx])) * target_net(torch.tensor(S2[idx])).max(1).values
            q = net(torch.tensor(S[idx])).gather(1, torch.tensor(A[idx])[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, y); opt.zero_grad(); loss.backward(); opt.step()
            if t % sync == 0: target_net.load_state_dict(net.state_dict())
    return net

t = time.perf_counter(); net = train_dqn(seed=0)
dqn = lambda s: int(net(feats(s)).argmax())
with torch.no_grad():
    print(f"DQN (seed 0, {time.perf_counter() - t:.0f} s of training): soft, steps, return =", evaluate(dqn))'''

C5 = '''W = [p.detach().numpy() for p in net.parameters()]
def decide_numpy(s):
    h = np.maximum(W[0] @ np.array([s[0] / 20, s[1] / 4], np.float32) + W[1], 0)
    h = np.maximum(W[2] @ h + W[3], 0)
    return int(np.argmax(W[4] @ h + W[5]))

def median_us(f, n=2000):
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return 1e6 * float(np.median(times))

state = np.array([12.0, -1.0])
print("weights:", sum(w.size for w in W), "| one decision: NumPy", round(median_us(lambda: decide_numpy(state)), 1), "µs",
      "| PyTorch", round(median_us(lambda: net(feats(state))), 1), "µs")'''

NOTEBOOK = [
 ("md", "## 1. The windy field, as a world the agent cannot see inside\n\nThe same field as Lesson 39. The agent only gets to call `fly_one_move`."),
 ("code", C1),
 ("md", "## 2. Q-learning by flying\n\nA table of Q values, ε-greedy exploration and the update. 10,000 flights take a few seconds."),
 ("code", C2),
 ("md", "## 3. The landing task, and a hand rule\n\nHeight and speed are real numbers, so a table will not do."),
 ("code", C3),
 ("md", "## 4. A DQN that learns to land\n\nExperience replay and a target network, about a minute of training. Results differ a little between runs and machines."),
 ("code", C4),
 ("md", "## 5. Edge corner: how much it costs to decide"),
 ("code", C5),
 ("md", "## Try changing this\n\n- In section 2, set `eps_end=0.0` and use 2,000 flights. Does agreement drop?\n- In section 4, train with `use_replay=False` for seeds 0, 1 and 2. How many runs learn to land?\n- In the landing task, make running out of time cost -10 instead of -20 and train again. Does the drone still land?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l40_yt.py"))

F = "../lessons/40-q-learning/"
TERMS = [
 dict(id="q-learning", name="Q-learning", also="tabular Q-learning", defn="A reinforcement-learning method that learns the value of each action in each state from experience, moving its estimate after every step towards the reward plus the best estimated value of the next state.",
      phys="After 50,000 simulated flights, Q-learning found the same plan as Lesson 39’s exact method in four runs out of five.", first=(F + "#td", "Lesson 40 · 2 Learning from one step"), rel=["td-error", "epsilon-greedy", "value-function"]),
 dict(id="td-error", name="Temporal-difference error", also="TD error", defn="The reward just received plus the discounted estimate for the next state, minus the current estimate: how much better or worse a step went than expected.",
      phys="Old value −4.0, reward −1, best next −5.0: the target is −5.5 and the error −1.5.", first=(F + "#td", "Lesson 40 · 2 Learning from one step"), rel=["q-learning"]),
 dict(id="epsilon-greedy", name="Epsilon-greedy", also="ε-greedy exploration", defn="A way to choose actions while learning: with a small chance ε take a random action, otherwise the one with the highest estimated value.",
      phys="The course starts with ε = 1, all random, and lowers it to 0.05 over the first half of training.", first=(F + "#td", "Lesson 40 · 2 Learning from one step"), rel=["q-learning"]),
 dict(id="deep-q-network", name="Deep Q-network", also="DQN", defn="Q-learning with a neural network in place of the table: the network takes the state and outputs one value per action.",
      phys="The course’s 4,547-weight DQN learned to land a simulated drone softly in up to 99.4% of test flights.", first=(F + "#dqn", "Lesson 40 · 4 When the table is too big"), rel=["q-learning", "experience-replay"]),
 dict(id="experience-replay", name="Experience replay", also="replay buffer, replay memory", defn="Keeping many past moves in a memory and training on random batches from it, so that the batches are not made of nearly identical consecutive steps.",
      phys="Without replay, one of three DQN runs never learned to land; with it, all three did.", first=(F + "#dqn", "Lesson 40 · 4 When the table is too big"), rel=["deep-q-network"]),
]
