"""Lesson 41 · Policy gradients, actor-critic and PPO.
Experiment (course machine, Intel Xeon 2.10 GHz, PyTorch CPU 2 threads, /home/user/s7/l41, code in l41_pg_ref.py): Lesson 40's landing task
with continuous thrust (Gaussian policy, mean from a 2-64-64-1 tanh network, learned spread), 32 drones simulated at once, windows of 64 steps
(2,048 steps per update), 150 updates (307,200 steps), Adam 3e-4, gamma 0.97. Tested with the mean action on 1,000 flights (seed 123),
and on 300 flights every 25 updates. Five seeds each:
plain REINFORCE (returns to the end of the window, no baseline): 3 of 5 runs learn (99.2%, 99.2%, 100% soft), 2 never land;
REINFORCE with a learned baseline (critic): 5 of 5 (97.9 to 100%), most only after 100 to 150 updates, 51 to 63 steps per landing;
PPO (clip 0.2, 4 epochs, GAE lambda 0.95): 5 of 5, at 100% by update 50 in four runs and by 75 in one, 26 to 32 steps per landing; about 14 s per run.
Actor 4,418 weights; one decision about 5 microseconds in NumPy (plain script).
Paper: Schulman, Wolski, Dhariwal, Radford and Klimov, Proximal Policy Optimization Algorithms, arXiv 1707.06347 (2017): L^CLIP = E[min(r A, clip(r, 1-eps, 1+eps) A)],
"say, eps = 0.2"; multiple epochs of minibatch updates; simulated robotic locomotion and Atari."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
import numpy as np

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l41_results.json")))
def finals(k): return [x["final"] for x in R[k]]
pct = lambda x: f"{100 * x:.1f}%"

def chart():
    cols = {"plain": "var(--bad)", "reinforce": "var(--hot)", "ppo": "var(--ok)"}
    names = {"plain": "REINFORCE, no baseline", "reinforce": "REINFORCE + critic", "ppo": "PPO"}
    X = lambda it: 60 + (it / 150) * 340; Y = lambda p: 220 - p * 190
    h = '<svg viewBox="0 0 460 280" width="460" role="img" aria-label="Soft landings against training updates for three methods, five runs each: PPO reaches 100% by update 50 to 75, REINFORCE with a critic by 100 to 150, plain REINFORCE fails in two runs of five">'
    for p in (0, 0.5, 1):
        h += f'<line x1="60" x2="400" y1="{Y(p)}" y2="{Y(p)}" style="stroke:var(--line);stroke-width:1"/><text x="52" y="{Y(p) + 4}" text-anchor="end" style="font:12px var(--f-mono);fill:var(--mute)">{int(p * 100)}%</text>'
    for it in (0, 50, 100, 150):
        h += f'<text x="{X(it)}" y="240" text-anchor="middle" style="font:12px var(--f-mono);fill:var(--mute)">{it}</text>'
    h += '<text x="230" y="262" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">updates of the policy (2,048 steps each)</text>'
    for k in ("plain", "reinforce", "ppo"):
        for run in R[k]:
            pts = [(0, 0.0)] + [(c[0], c[1][0]) for c in run["curve"]]
            h += '<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts) + f'" style="fill:none;stroke:{cols[k]};stroke-width:1.5;opacity:.45"/>'
    for x, k in zip((66, 232, 372), ("plain", "reinforce", "ppo")):
        h += f'<rect x="{x}" y="8" width="14" height="4" style="fill:{cols[k]}"/><text x="{x + 18}" y="14" style="font:12px var(--f-body);fill:var(--ink)">{names[k]}</text>'
    return h + '</svg>'

S = []
S.append(dict(id="why", toc="Learn the policy", h2="Learn the policy itself", body=f'''
  <p>Q-learning learns values and then picks the action with the highest one. That needs a short list of actions to compare. Real controls are often continuous: a thrust between −2 and +2 m/s², a steering angle, a joint torque. And a language model chooses among tens of thousands of tokens at every step. For these, it is easier to learn the <a href="{G}policy">policy</a> directly: a network that outputs how likely each action is, or, for a continuous action, a centre and a spread to sample from.</p>
  <p>The training signal is simple to say. Try something; if it turned out better than usual, make it more likely; if worse, less likely. A good darts player does this without thinking: a throw that lands high makes the next one a little lower. This family of methods is called <a href="{G}policy-gradient">policy gradients</a>.</p>
'''))

S.append(dict(id="reinforce", toc="REINFORCE", h2="REINFORCE: push up what worked", body=f'''
  <p>The oldest policy-gradient method, REINFORCE, changes the policy’s weights θ in the direction</p>
  <p class="eq">Δθ ∝ G · ∇<sub>θ</sub> log π<sub>θ</sub>(a | s)</p>
  <p>∇ log π(a | s) is the direction that makes the chosen action a more likely in state s; G is the return that followed. Good returns push hard towards what was done, bad returns push away. Worked example with two routes home, chosen with chances 0.5 and 0.5 from a softmax (Lesson 8). You take route A and it pays G = +1. For a softmax, the gradient of log π(A) with respect to A’s score is 1 − π(A) = 0.5, and with respect to B’s score −π(B) = −0.5. With a step size of 0.4, A’s score rises by 0.2 and B’s falls by 0.2; the chances become 0.60 and 0.40.</p>
  <p>The trouble is noise. Returns vary a lot from one try to the next, even with the same actions, because of the wind. A lucky flight pushes towards whatever it happened to do. The standard fix is a <a href="{G}baseline">baseline</a>: subtract what was expected, and push by the difference. Push up only what did <i>better than usual</i>. Usually the baseline is a learned estimate of the state’s value, the critic below.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="ac", toc="Actor-critic", h2="Actor and critic", body=f'''
  <p>An <a href="{G}actor-critic">actor-critic</a> method trains two networks together. The actor is the policy. The critic estimates the value V(s) of each state, learned like Lesson 39’s values but from experience. The difference between what happened and what the critic expected is the <a href="{G}advantage">advantage</a>:</p>
  <p class="eq">A = r + γ V(s′) − V(s)</p>
  <p>It is Lesson 40’s TD error, now used as a score for the action: positive means the action did better than the state usually does. A coach who rates each play against what this team usually manages is doing the same thing. Practical versions add up a few steps of rewards before trusting the critic (generalised advantage estimation, a smooth mix controlled by a number λ), which balances noise from real returns against bias from the critic’s guesses.</p>
'''))

STEPS = stepper_html("ppos", "Worked example: PPO’s clip",
    "One action, its chance before and after an update, and what the clipped objective does. Press Play, or use Back and Next.",
    "Step-through of the PPO clipped objective: a ratio of 1.5 with a positive advantage is capped at 1.2, with a negative advantage it is not", viewbox="0 0 420 300")

S.append(dict(id="ppo", toc="PPO", h2="PPO: small, safe steps", body=f'''
  <p>Policy gradients have a dangerous habit: one large update can make the policy much worse, and a bad policy then collects bad data, so it may never recover. <a href="{G}ppo">Proximal Policy Optimization</a> (PPO), from Schulman and colleagues at OpenAI in 2017, limits how far one update can move the policy. For each action in the batch it compares the new chance with the old one, the ratio r = π<sub>new</sub>(a | s) ÷ π<sub>old</sub>(a | s), and maximises</p>
  <p class="eq">min( r · A , clip(r, 1 − ε, 1 + ε) · A ),  ε = 0.2</p>
  <p>Once an action’s chance has risen 20% above its old value, a good advantage earns nothing more, so there is no reason to push further. In the same way, once a bad action’s chance has fallen 20% below its old value, cutting it further earns nothing. The min only lets through the cases where the update went the wrong way, such as a bad action whose chance rose: those keep their full penalty, so they can always be pulled back. The paper’s point is that this lets the same batch of experience be reused for several passes of minibatch updates, instead of being thrown away after one step, without the policy running off.</p>
  {STEPS}
  <p>PPO became the default for robot control in simulation and, later, the method used to fine-tune language models from human preferences, the subject of Lesson 42.</p>
'''))

f_p, f_r, f_o = finals("plain"), finals("reinforce"), finals("ppo")
S.append(dict(id="ours", toc="Our experiment", h2="Our experiment: landing with continuous thrust", body=f'''
  <p>Lesson 40’s landing task again, but now the drone chooses any thrust from −2 to +2 m/s², not one of three. The actor outputs the centre of a bell curve of thrusts and a learned spread; the drone samples from it while learning and uses the centre when tested. We simulated 32 drones at once and updated the policy after every 64 steps of each, 150 times. Five training runs per method, each tested on the same 1,000 flights:</p>
  {chart()}
  <div class="scroll-x"><table class="wtab"><thead><tr><th>method</th><th>runs that learned to land</th><th>soft landings, each run</th><th>steps per landing</th></tr></thead><tbody>
   <tr><td>REINFORCE, no baseline</td><td class="num">{sum(1 for x in f_p if x[0] > 0.9)} of 5</td><td class="num">{", ".join(pct(x[0]) for x in f_p)}</td><td class="num">{", ".join(f"{x[1]:.0f}" for x in f_p)}</td></tr>
   <tr><td>REINFORCE with a critic as baseline</td><td class="num">{sum(1 for x in f_r if x[0] > 0.9)} of 5</td><td class="num">{", ".join(pct(x[0]) for x in f_r)}</td><td class="num">{", ".join(f"{x[1]:.0f}" for x in f_r)}</td></tr>
   <tr><td>PPO</td><td class="num">{sum(1 for x in f_o if x[0] > 0.9)} of 5</td><td class="num">{", ".join(pct(x[0]) for x in f_o)}</td><td class="num">{", ".join(f"{x[1]:.0f}" for x in f_o)}</td></tr>
  </tbody></table></div>
  <p>The table tells the lesson’s story in order. Without a baseline, two runs of five never found landing at all: the noise drowned the signal. A critic as baseline made every run learn, but slowly, and the drones it trained crept down. PPO learned in a third of the updates and found a better way to land: fall fast, then brake hard near the ground, about 30 steps per landing against 50 to 60. A PPO run took about 14 seconds on the course machine; simulating 32 drones at once is what makes it quick.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Gradient lab", h2="Try it: three routes home", body='''
  <p>Three routes home with noisy travel times: A takes 30 minutes give or take 2, B 25 give or take 8, C 28 give or take 1. The reward is minus the time. The policy starts with equal chances and learns by REINFORCE after every trip. Run it a few times with and without the baseline: watch how jumpy the chance of B is.</p>
  <div class="ctl"><label for="plr">Step size</label><input type="range" id="plr" min="0.01" max="0.3" step="0.01" value="0.1"><output id="plro" class="num">0.10</output></div>
  <p class="btns"><label><input type="checkbox" id="pbase" checked> Subtract a baseline (the average reward so far)</label></p>
  <p class="btns"><button type="button" class="am-btn" id="pride">Ride 50 trips</button><button type="button" class="am-btn" id="preset">Start again</button></p>
  <svg id="pchart" viewBox="0 0 420 230" width="420" role="img" aria-label="The chance of each route over the trips so far"></svg>
  <div class="res" id="pres" aria-live="polite"></div>
  <ol class="try">
   <li>With the baseline, how many trips until route B is chosen nine times in ten?</li>
   <li>Untick the baseline and start again a few times. Does it still find B? How smooth is the curve?</li>
   <li>Set the step size to 0.3. Faster, or just jumpier?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: train once, carry the actor", body=f'''
  <ul>
   <li><b>Measured, size:</b> the actor has {R["actor_params"]:,} weights, {R["actor_params"] * 4 / 1000:.1f} kB in 32-bit numbers. The critic, as large again, is only needed for training and stays behind.</li>
   <li><b>Measured, deciding:</b> one decision took about {R["numpy_us"]:.0f} µs in plain NumPy on the course machine, in a plain Python script. A continuous action costs no more than a discrete one.</li>
   <li><b>Measured, training:</b> 307,200 simulated steps per run, about 14 seconds for PPO and 9 for REINFORCE, with 32 drones stepped at once in NumPy. Simulating in batches like this is the main speed-up for policy-gradient training.</li>
   <li><b>On a small board</b> the actor runs comfortably; training stays on a bigger machine. Times on a board will differ, so measure there before you trust a control loop rate.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where policy gradients are used", body='''
  <ul>
   <li><b>Robots in simulation:</b> walking, grasping and flying controllers are trained with PPO and its relatives, then moved to the real machine with care.</li>
   <li><b>Language models:</b> each token is an action and a reward arrives at the end. PPO trained the first chat models from human preferences (Lesson 42), and a PPO variant, GRPO, trains today’s open reasoning models (Lesson 43).</li>
   <li><b>Continuous settings:</b> power levels, valve openings, speeds.</li>
  </ul>
  <p>The same cautions as Lesson 40 apply, with one more: policy gradients learn from the actions the current policy takes, so the data must keep coming from the policy being trained. That makes them less sample-efficient than Q-learning, which can learn from any old moves in its replay memory.</p>
'''))

ROUTE = [("The idea", "Sections 1–3 · learning the policy, REINFORCE, actor and critic", ["why", "reinforce", "ac"]),
         ("PPO", "Sections 4–5 · the clip, and our landing experiment", ["ppo", "ours"]),
         ("Try and size it", "Sections 6–8, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Two routes start at chances 0.5 and 0.5. Route A is taken and pays +1; the step size is 0.4. What are the new chances?", ["0.70 and 0.30", "0.60 and 0.40", "0.55 and 0.45", "Still 0.5 and 0.5"], 1, "A’s score rises by 0.4 × 1 × 0.5 = 0.2 and B’s falls by 0.2; softmax of 0.2 and −0.2 gives 0.60 and 0.40.",
   ["That would need a larger step.", None, "That is a quarter of the step.", "A good return changes the chances."]],
  ["What does a baseline do in REINFORCE?", ["It makes every return positive, so that all the actions tried are pushed up together", "It pushes by how much better than usual a try was, which cuts the noise", "It removes the discount", "It replaces the policy with a fixed rule"], 1, "Subtracting the expected return leaves the surprise, and the updates become far less jumpy.",
   ["It does the opposite: it centres them.", None, "The discount is unchanged.", "The policy still learns."]],
 ],
 "q2": [
  ["The old chance of an action was 0.2, the new one is 0.3, and its advantage is +2. What does PPO’s clipped term give?", ["3.0", "2.4", "0.6", "2.0"], 1, "The ratio is 1.5; clipped to 1.2, so min(1.5 × 2, 1.2 × 2) = 2.4.",
   ["That is the unclipped term.", None, "That is the ratio change times the advantage.", "That would be a ratio of 1."]],
  ["In our experiment, what did plain REINFORCE do in two runs of five?", ["Landed faster than PPO did", "Never learned to land", "Crashed on every single flight", "Learned to land and then forgot"], 1, "Without a baseline the noise drowned the signal: 0% soft landings after 150 updates.",
   ["PPO was faster.", None, "They hovered to the time limit.", "They never learned in the first place."]],
 ],
 "final": [
  ["Why learn a policy directly instead of Q values?", ["It always needs less data, because it never has to estimate any values at all", "Continuous actions or huge action lists are hard to compare one by one", "Q-learning cannot use networks", "Policies need no rewards"], 1, "Picking the best of infinitely many thrusts is awkward; sampling from a learned bell curve is easy.",
   ["It usually needs more data.", None, "DQN uses a network.", "They learn from rewards too."]],
  ["In REINFORCE, what does ∇ log π(a | s) point towards?", ["The action with the highest reward seen so far in this state", "Changes of the weights that make the chosen action more likely", "The next state", "The critic’s value"], 1, "The return then decides how hard, and in which direction, to push.",
   ["The return supplies that.", None, "It is about the action, not the next state.", "That is a separate network."]],
  ["What is the advantage in an actor-critic method?", ["The reward of the next step only, before any discount is applied to it", "What happened, minus what the critic expected", "The chance of the action", "The size of the actor"], 1, "r + γ V(s′) − V(s): positive means better than usual.",
   ["It also uses the critic’s values.", None, "That is the policy’s output.", "Size has nothing to do with it."]],
  ["What does PPO’s clip stop?", ["The policy from learning at all once the first batch of experience has been used", "Single updates from moving an action’s chance too far", "The critic from learning its values", "Bad actions from being made less likely"], 1, "Past 20% above the old chance a good action earns nothing more, and past 20% below it a bad one gains nothing from being cut further.",
   ["It still learns.", None, "The critic is trained normally.", "They can still be cut, by about 20% per round, but not stopped."]],
  ["Why can PPO reuse a batch of experience for several passes?", ["Because experience never goes out of date, however much the policy changes in between", "Because the clip keeps the new policy close to the one that collected the data", "Because it uses a replay memory like DQN", "Because the rewards are fixed"], 1, "The paper’s objective was designed for multiple epochs of minibatch updates on one batch.",
   ["It does, which is why the clip matters.", None, "It collects fresh data each round.", "Fixed rewards are not the reason."]],
  ["How did PPO’s drones land compared with those from REINFORCE with a critic?", ["They landed more slowly and more carefully, braking all the way down from the start", "They fell fast and braked hard, in about 30 steps instead of 50 to 60", "They crashed more often", "There was no difference"], 1, "Both landed softly; PPO found the quicker way.",
   ["The opposite.", None, "All runs landed softly at the end.", "The steps differ clearly."]],
  ["Which part stays behind when the trained landing policy goes on the drone?", ["The actor", "The critic", "The thrust", "The reward"], 1, "The critic is only for training; the drone needs only the actor.",
   ["The actor is what flies.", None, "Thrust is the action.", "Rewards exist only in training."]],
  ["Which methods train today’s chat and reasoning models from feedback, as later lessons show?", ["Value iteration with a written-down model, and k-means clustering of the replies", "PPO for preferences, and a PPO variant, GRPO, for reasoning", "DQN with a replay memory", "Q-learning tables"], 1, "Lessons 42 and 43 use them.",
   ["Neither learns from rewards like that.", None, "Tokens are too many for DQN’s approach.", "Tables cannot hold language."]],
 ],
}

STEPSJS = r'''
const PS=[['Before','The old policy chose this action with chance 0.20.'],['After an update','The new policy gives it 0.30. Ratio r = 0.30 ÷ 0.20 = 1.5.'],
 ['Advantage +2','Unclipped: 1.5 × 2 = 3.0. Clipped ratio: 1.2, so 1.2 × 2 = 2.4. The min is 2.4: no reward for pushing past +20%.'],
 ['Advantage −2','Unclipped: 1.5 × (−2) = −3.0. Clipped: 1.2 × (−2) = −2.4. The min is −3.0, the full penalty: the chance of a bad action rose, which is the wrong way, so nothing is clipped and the update pulls it back down.'],
 ['The effect','In the direction its advantage asks, each chance can move only about 20% per round, up or down; a move the wrong way is never clipped, so it can always be undone. Steps stay small, so the same data can be used several times.']];
function drawPpo(st){let h='';const rows=[['old chance','0.20'],['new chance','0.30'],['ratio r','1.5'],['clip(r, 0.8, 1.2)','1.2'],['A = +2: min(3.0, 2.4)','2.4'],['A = −2: min(−3.0, −2.4)','−3.0']];
 const show=[1,2,4,5,6][st];rows.forEach((r,i)=>{const on=i<show,y=20+i*44;h+=`<rect x="30" y="${y}" width="360" height="36" rx="8" style="fill:var(--acc);opacity:${on?(i===show-1?0.45:0.15):0.04}"/><text x="48" y="${y+24}" style="font:600 15px var(--f-body);fill:var(--ink);opacity:${on?1:0.3}">${r[0]}</text><text x="372" y="${y+24}" text-anchor="end" style="font:600 16px var(--f-mono);fill:var(--ink);opacity:${on?1:0.3}">${r[1]}</text>`});return h}
AM.stepper('ppos',{steps:PS,draw:drawPpo});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const MEAN=[30,25,28],SD=[2,8,1],NAMES=['A','B','C'],COL=['var(--bad)','var(--ok)','var(--acc)'];
let pref,hist,trips,avg,seed=7;function rnd(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
function randn(){let u=0,v=0;while(!u)u=rnd();while(!v)v=rnd();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
const probs=()=>{const m=Math.max(...pref),e=pref.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b);return e.map(x=>x/s)};
function reset(){pref=[0,0,0];hist=[probs()];trips=0;avg=0;seed=(seed*7+13)>>>0;draw()}
function ride(n){const lr=+$('plr').value,base=$('pbase').checked;for(let k=0;k<n;k++){const p=probs();let u=rnd(),a=0;while(a<2&&u>p[a]){u-=p[a];a++}
  const r=-(MEAN[a]+SD[a]*randn())/10;trips++;avg+=(r-avg)/trips;const g=base?r-avg:r;for(let i=0;i<3;i++)pref[i]+=lr*g*((i===a?1:0)-p[i]);hist.push(probs())}draw()}
function draw(){$('plro').textContent=(+$('plr').value).toFixed(2);const W=360,H=170,x0=40,y0=20,n=Math.max(1,hist.length-1);let h='';
 for(const q of [0,0.5,1])h+=`<line x1="${x0}" x2="${x0+W}" y1="${y0+H-q*H}" y2="${y0+H-q*H}" style="stroke:var(--line)"/><text x="${x0-6}" y="${y0+H-q*H+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${q}</text>`;
 for(let i=0;i<3;i++)h+=`<polyline points="${hist.map((p,k)=>`${(x0+k/n*W).toFixed(1)},${(y0+H-p[i]*H).toFixed(1)}`).join(' ')}" style="fill:none;stroke:${COL[i]};stroke-width:2"/><text x="${x0+W+4}" y="${(y0+H-hist[hist.length-1][i]*H+4).toFixed(1)}" style="font:600 12px var(--f-body);fill:var(--ink)">${NAMES[i]}</text>`;
 h+=`<text x="${x0+W/2}" y="${y0+H+28}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">trips (${trips})</text>`;$('pchart').innerHTML=h;
 const p=probs();$('pres').innerHTML=`<div><span>Trips so far</span><b class="num">${trips}</b></div>`+p.map((x,i)=>`<div><span>Chance of route ${NAMES[i]} (${MEAN[i]} ± ${SD[i]} min)</span><b class="num">${x.toFixed(2)}</b></div>`).join('')}
$('pride').onclick=()=>ride(50);$('preset').onclick=reset;$('plr').oninput=draw;reset();
'''

LESSON = dict(
    num=41, slug="41-policy-gradients", stage=7, stage_name="Reinforcement learning", concept="pg",
    title="Policy gradients, actor-critic and PPO", short="Policy gradients and PPO",
    lede="Learn the policy directly: push up actions that did better than expected. You will work a REINFORCE update and PPO’s clip by hand, then train a drone to land with continuous thrust three ways and see why the critic and the clip matter.",
    minutes=50, needs="needs Lessons 8 and 40",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-41-policy-gradients.ipynb", browser=False,
    nb_note="Section 1 is plain NumPy; sections 2 to 4 train with PyTorch, so run the notebook in Colab or on your own computer, not the in-browser lab. Each training run takes 10 to 20 seconds on a laptop processor.",
    pip="torch numpy matplotlib jupyterlab",
    nb_intro="Now build it yourself: a softmax policy learning routes with REINFORCE, then the landing task with continuous thrust, trained with plain REINFORCE, with a critic, and with PPO.",
    keyterms=[("policy-gradient", "policy gradient"), ("baseline", "baseline"), ("actor-critic", "actor-critic"), ("advantage", "advantage"), ("ppo", "PPO")],
    prev=("Lesson 40 · Q-learning and DQN", "Values learned from experience.", "../40-q-learning/"),
    next=("Lesson 42 · RLHF and DPO", "Aligning a language model with preferences.", "../42-rlhf-dpo/"),
    next_text="A language model is a policy over tokens. Lesson 42 trains one from people’s preferences, with a reward model and PPO, and then with DPO, which needs no reward model at all.",
    read='Sutton and Barto, <a href="https://incompleteideas.net/book/the-book-2nd.html"><i>Reinforcement Learning: An Introduction</i></a> (2nd edition), chapter 13, policy gradient methods. The paper: Schulman and others, <a href="https://arxiv.org/abs/1707.06347">Proximal Policy Optimization Algorithms</a> (2017), sections 3 and 5.',
)

CHEAT = dict(
    lede="Make what worked better than expected more likely; keep each step small. Prints on one sheet.",
    key_aria="the weights move along the advantage times the gradient of the log chance of the action; PPO takes the smaller of the ratio times advantage and the clipped ratio times advantage",
    key=[(None, "Δθ ∝ A · ∇ log π<sub>θ</sub>(a|s)", "Push", "A = r + γV(s′) − V(s)"), ("PPO", "min( r A, clip(r, 0.8, 1.2) A )", "Clip", "r 1.5, A +2 → 2.4")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#policy-gradient">Policy gradients</a> change the policy’s weights to make actions that did better than expected more likely. A <a href="../../../glossary/#baseline">baseline</a> cuts the noise; an <a href="../../../glossary/#actor-critic">actor-critic</a> learns it as a value function and scores actions by their <a href="../../../glossary/#advantage">advantage</a>. <a href="../../../glossary/#ppo">PPO</a> clips each step so the policy cannot run off.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>two routes, 0.5/0.5, A pays +1, step 0.4</td><td class="eq">0.60 / 0.40</td></tr><tr><td>PPO, ratio 1.5, A = +2</td><td class="eq">2.4</td></tr><tr><td>PPO, ratio 1.5, A = −2</td><td class="eq">−3.0</td></tr></table>'),
     dict(h="Landing with thrust", body='<table><tr><td>no baseline</td><td class="eq">3 of 5 runs learn</td></tr><tr><td>with critic</td><td class="eq">5 of 5, slowly</td></tr><tr><td>PPO</td><td class="eq">5 of 5, by update 50–75</td></tr><tr><td>steps per landing</td><td class="eq">~30 vs 50–60</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Returns are noisy: always use a baseline.</li><li>Data must come from the current policy.</li><li>Runs differ: train several seeds.</li><li>Only the actor flies; the critic stays behind.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>dist = Normal(actor(s), log_std.exp()); a = dist.sample()\nadv = r + gamma * critic(s2) * (1 - done) - critic(s)     # or GAE\nratio = (dist_new.log_prob(a) - logp_old).exp()\nloss = -min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean() + 0.5 * value_loss</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Section 1 is plain NumPy; the rest needs PyTorch, "
          "so run it in Colab or on your own computer.")

REF = open(os.path.join(HERE, "l41_pg_ref.py")).read()
CORE = REF.split('if __name__=="__main__":')[0].replace("import numpy as np, torch, torch.nn as nn, time, json, sys\ntorch.set_num_threads(2)\n", "").rstrip()

C1 = '''import numpy as np, time

# Three routes home: mean minutes and spread. Reward = minus the time, in tens of minutes.
MEAN, SD = np.array([30.0, 25.0, 28.0]), np.array([2.0, 8.0, 1.0])

def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

def learn_routes(trips=300, lr=0.1, baseline=True, seed=0):
    rng = np.random.default_rng(seed); pref = np.zeros(3); avg = 0.0
    for t in range(1, trips + 1):
        p = softmax(pref); a = rng.choice(3, p=p)
        r = -(MEAN[a] + SD[a] * rng.normal()) / 10
        avg += (r - avg) / t
        g = r - avg if baseline else r
        pref += lr * g * (np.eye(3)[a] - p)          # REINFORCE for a softmax policy
    return softmax(pref)

for base in (False, True):
    print("baseline" if base else "no baseline", [learn_routes(baseline=base, seed=s).round(2) for s in range(3)])'''

C2 = '''import torch, torch.nn as nn
torch.set_num_threads(2)
''' + CORE + '''

print("a random actor before training: soft landings, steps =", evaluate(Policy(), 300))'''

C3 = '''results = {}
for alg in ("plain", "reinforce", "ppo"):
    t = time.perf_counter(); pol, curve = train(alg, seed=0)
    results[alg] = pol
    print(f"{alg:>9}: {time.perf_counter() - t:4.0f} s | soft landings every 25 updates: {[round(c[1][0], 2) for c in curve]} | final {evaluate(pol)}")'''

C4 = '''actor = results["ppo"]
W = [p.detach().numpy() for n, p in actor.named_parameters() if n.startswith("mu.")]
def thrust(h, v):
    x = np.tanh(W[0] @ np.array([h / 20, v / 4], np.float32) + W[1]); x = np.tanh(W[2] @ x + W[3])
    return float(np.clip((W[4] @ x + W[5])[0], -2, 2))

print("learned thrust (m/s², + brakes) at three speeds and five heights:")
for v in (-3, -1, 0):
    print(f"  falling at {-v} m/s:", [thrust(h, v) for h in (1, 3, 6, 10, 15)])
times = []
for _ in range(2000):
    t = time.perf_counter(); thrust(12.0, -1.0); times.append(time.perf_counter() - t)
print("actor weights:", sum(w.size for w in W) + 1, "| one decision:", round(1e6 * float(np.median(times)), 1), "µs")'''

NOTEBOOK = [
 ("md", "## 1. REINFORCE on three routes\n\nA softmax policy over three routes, learning from noisy trip times, with and without a baseline."),
 ("code", C1),
 ("md", "## 2. The landing task with continuous thrust\n\n32 drones at once; the actor gives the centre of a bell curve of thrusts, the critic a value."),
 ("code", C2),
 ("md", "## 3. Three ways to train\n\nPlain REINFORCE, REINFORCE with the critic as a baseline, and PPO, one run each (about a minute in all). Your numbers may differ a little from the page."),
 ("code", C3),
 ("md", "## 4. Edge corner: what the drone carries"),
 ("code", C4),
 ("md", "## Try changing this\n\n- In section 3, train PPO with `clip=0.5` and then `clip=0.05`. Which learns faster, which more steadily?\n- Train each method with seeds 1 to 4 and count the runs that learn.\n- In `train`, set `epochs=1` for PPO. How much of its speed came from reusing each batch?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l41_yt.py"))

F = "../lessons/41-policy-gradients/"
TERMS = [
 dict(id="policy-gradient", name="Policy gradient", also="REINFORCE", defn="A family of methods that adjust a policy’s weights directly, making actions that led to higher returns more likely.",
      phys="With two routes at 0.5/0.5, a return of +1 for route A and a step of 0.4 move the chances to 0.60 and 0.40.", first=(F + "#why", "Lesson 41 · 1 Learn the policy itself"), rel=["baseline", "ppo", "policy"]),
 dict(id="baseline", name="Baseline", also="reward baseline", defn="A value subtracted from the return in a policy-gradient update, so that actions are pushed by how much better than usual they did; it reduces noise without changing the direction on average.",
      phys="Without one, two of five landing runs never learned; with a learned baseline, all five did.", first=(F + "#reinforce", "Lesson 41 · 2 REINFORCE"), rel=["policy-gradient", "advantage"]),
 dict(id="actor-critic", name="Actor-critic", also="A2C, advantage actor-critic", defn="A method that trains a policy (the actor) together with a value estimate (the critic), and uses the critic to score the actor’s actions.",
      phys="On the drone only the 4,418-weight actor flies; the critic stays behind after training.", first=(F + "#ac", "Lesson 41 · 3 Actor and critic"), rel=["advantage", "ppo"]),
 dict(id="advantage", name="Advantage", also="advantage estimate, GAE", defn="How much better an action did than the state’s usual value: the reward plus the discounted value of the next state, minus the value of this one.",
      phys="A positive advantage makes the action more likely; a negative one, less.", first=(F + "#ac", "Lesson 41 · 3 Actor and critic"), rel=["actor-critic", "td-error"]),
 dict(id="ppo", name="PPO", also="Proximal Policy Optimization", defn="A policy-gradient method that clips the ratio of new to old action chances, so that one update cannot move the policy far, and reuses each batch of experience for several passes.",
      phys="In the course’s landing task PPO learned in 50 to 75 updates and landed in about 30 steps, against 100 to 150 updates and 50 to 60 steps without the clip.", first=(F + "#ppo", "Lesson 41 · 4 PPO"), rel=["policy-gradient", "actor-critic"]),
]
