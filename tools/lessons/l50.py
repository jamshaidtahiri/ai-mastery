"""Lesson 50 · Learned control and sim-to-real.
Experiment (course machine, NumPy, /home/user/s8/l50: env.py, train.py, exp.py): Lesson 46's drone (simulated at 200 Hz, controller at 50 Hz)
asked to climb from the ground to 2 m and hold it for 8 s. Controllers: Lesson 46's PID (10, 6, 6 in newtons, written here in units of the
hover thrust); a learned network with 3 inputs (height error, speed, running error sum), 16 tanh units and 1 output (thrust), 81 weights,
trained by simple random search (Mania, Guy and Recht 2018): 16 random directions, both signs, best 8 kept, 300 rounds, 32 simulated flights a
round, cost = the error added up over the flight. Trained either in the perfect simulator (1.2 kg, motors 0.05 s, no noise, no delay) or on
randomised drones (0.9 to 1.5 kg, motors 0.03 to 0.12 s, noise up to 0.05 m, up to 40 ms late). Three training seeds each, five noise seeds per
test. Training took 12 to 13 s (perfect) and 18 to 20 s (randomised). Results (holding error RMS over the last 4 s; cost): see l50_results.json
"summary". Perfect-sim network: best of all where it was trained (cost 1.10 against PID 2.31) but 0.175 m swinging at 120 ms delay, 0.887 m
with 0.3 s motors, 0.432 m on the combined test drone. Randomised network: 0.009 m at home, 0.005 / 0.168 / 0.064 m on the same three. PID:
0.035 to 0.094 m everywhere, slowest to settle (inside 5 cm after 4.65 s, against 0.9 to 1.2 s for the perfect-sim network and 1.15 to 3.0 s for the randomised one; l50_results.json "settle"). One decision of the network: 9.4 us in NumPy. SmolVLA (Shukor et al., arXiv 2506.01844):
Apache-2.0, about 0.5B parameters on its model card, "designed to be trained on a single GPU and deployed on consumer-grade GPUs or even CPUs".
Reading: Lynch and Park, Modern Robotics, chapter 11, Robot Control (title checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l50_results.json")))
ST = R["settle"]
SM = R["summary"]; NOM, RND, PID = SM["nom"], SM["rand"], SM["pid"]
H0 = "nominal (as trained)"; CB = "1.45 kg, motors 0.15 s, noise 0.06 m, 80 ms late"
TS = [r["seconds"] for r in R["train"]["nom"]]; TR = [r["seconds"] for r in R["train"]["rand"]]

def f(v, d=3): return f"{v:.{d}f}".replace("-", "−")

S = []
S.append(dict(id="why", toc="Learning to control", h2="Can a controller be learned instead of designed?", body=f'''
  <p>Every controller in this stage was designed: we chose PID, picked three gains, checked the results. Stage 7 showed another way: let an agent try, score each try, and improve from the scores. Can the same work for a drone? It can, and it is how some of the most agile flying and walking robots are now controlled. But it has a catch that has occupied roboticists for years: the controller learns in a simulator, and the simulator is not the real drone.</p>
  <p>Think of learning to ride on a friend’s motorbike, then getting on yours. The brakes bite sooner, the clutch is heavier, it leans differently. A good rider adjusts in a minute; a rider who learned one bike’s exact feel can be dangerous on another. This lesson measures exactly that, with numbers: the <a href="{G}sim-to-real-gap">sim-to-real gap</a>, and the standard way to narrow it.</p>
'''))

S.append(dict(id="setup", toc="A learned controller", h2="The set-up: a small network, trained by trial", body=f'''
  <p>Same drone as Lesson 46, same task: climb from the ground to 2 m and hold it. The learned controller is a small neural network (Lessons 19 and 20) that looks at three numbers, the height error, the vertical speed and the running sum of the error, and outputs the thrust. It has 16 hidden units and {R["params"]} weights in all; it has no idea what P, I or D are.</p>
  <p>Its score is the error added up over an 8-second flight: smaller is better, and climbing fast counts. To train it we use <a href="{G}random-search-rl">simple random search</a> (Mania, Guy and Recht, 2018), the plainest kind of reinforcement learning: nudge all 81 weights in a random direction, fly once with the nudge added and once with it subtracted, and move the weights towards whichever did better. Do that for 16 directions at once, keep the best 8, repeat for 300 rounds. Each round flies 32 simulated drones side by side. Training took about {min(TS):.0f} seconds on the course machine.</p>
  <p>It is cruder than Lesson 41’s PPO, but for 81 weights and a cheap simulator it works well, and you can read every line of it.</p>
'''))

STEPS = stepper_html("arssteps", "Worked example: one round of random search",
    "Two weights instead of 81, so it fits on the screen. The contours show the cost; lower is better. Press Play, or use Back and Next.",
    "Step-through of random search: try plus and minus a random direction, compare the costs, step towards the better one", viewbox="0 0 420 300")

S.append(dict(id="round", toc="One round by hand", h2="One round, step by step", body=f'''
  {STEPS}
  <p>Nothing in the method knows about physics or derivatives. It only needs to fly the drone and read a score, which is why it works with any simulator, and why it needs thousands of flights: {300 * 32:,} for one training run here, cheap in simulation and unthinkable on a real drone.</p>
'''))

S.append(dict(id="home", toc="At home in the simulator", h2="In its own simulator, it beats PID", body=f'''
  <p>Trained in the perfect simulator (exactly 1.2 kg, motors exactly 0.05 s, no noise, no delay), averaged over three training runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>controller</th><th>cost (error × time)</th><th>highest point</th><th>holding error</th><th>inside 5 cm of 2 m after</th></tr></thead><tbody>
   <tr><td>PID from Lesson 46</td><td class="num">{f(PID[H0]["cost"],2)}</td><td class="num">{f(PID[H0]["peak"],2)} m</td><td class="num">{f(PID[H0]["hold"])} m</td><td class="num">{ST["pid"]:.2f} s</td></tr>
   <tr><td>network, learned in the perfect simulator</td><td class="num"><b>{f(NOM[H0]["cost"],2)}</b></td><td class="num">{f(NOM[H0]["peak"],2)} m</td><td class="num"><b>{f(NOM[H0]["hold"])} m</b></td><td class="num"><b>{min(ST["nom"]):.1f} to {max(ST["nom"]):.1f} s</b></td></tr>
  </tbody></table></div>
  <p>The learned controller is inside 5 cm of the target after about a second, where the PID, which overshoots to {f(PID[H0]["peak"],2)} m, needs {ST["pid"]:.2f} s; then it sits still to the millimetre. (The time is measured on one noise-free flight per training run.) It found something no three-gain PID can do: push hard early, brake at exactly the right moment for this drone. That last phrase is the problem.</p>
  {quizbox("q1")}
'''))

ROWS = ["40 ms late", "120 ms late", "motors 0.2 s", "motors 0.3 s", "weak battery (1.3 x weight)", "sensor noise 0.1 m", "1.8 kg", CB]
S.append(dict(id="gap", toc="The reality gap", h2="The reality gap, measured", body=f'''
  <p>A real drone is never the simulator. The motors age, the battery sags, the sensors are noisier, the link adds delay. So test each controller on drones that differ from the one it learned on (holding error over the last 4 s, averaged; the worst of three training runs for the networks in brackets):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>the “real” drone</th><th>PID</th><th>learned in the perfect sim</th><th>learned on varied drones</th></tr></thead><tbody>
   <tr><td>exactly as simulated</td><td class="num">{f(PID[H0]["hold"])}</td><td class="num">{f(NOM[H0]["hold"])}</td><td class="num">{f(RND[H0]["hold"])}</td></tr>
   {"".join(f'<tr><td>{r}</td><td class="num">{f(PID[r]["hold"])}</td><td class="num">{f(NOM[r]["hold"])} ({f(SM["nom_worst"][r])})</td><td class="num">{f(RND[r]["hold"])} ({f(SM["rand_worst"][r])})</td></tr>' for r in ROWS)}
  </tbody></table></div>
  <p>The controller that was best at home is the worst away from it. At 120 ms of delay it swings by {f(NOM["120 ms late"]["hold"],2)} m; with motors six times slower than it learned, {f(NOM["motors 0.3 s"]["hold"],2)} m; on the combined “real” drone, {f(NOM[CB]["hold"],2)} m. It had learned the exact timing of one imaginary drone. The PID, slow and dull, stays within {f(min(PID[r]["hold"] for r in ROWS),3)} to {f(max(PID[r]["hold"] for r in ROWS),3)} m everywhere, because its few gains could not memorise anything.</p>
'''))

S.append(dict(id="random", toc="Domain randomisation", h2="Closing the gap: train on many drones", body=f'''
  <p>The fix is surprisingly simple. Instead of one perfect drone, give every training flight a different one: weight anywhere from 0.9 to 1.5 kg, motors from 0.03 to 0.12 s, sensor noise up to 5 cm, readings up to 40 ms late. This is <a href="{G}domain-randomisation">domain randomisation</a>. A controller that must work on all of them cannot rely on the quirks of any one, and the real drone, with luck, is just one more variation.</p>
  <p>The last column of the table shows the result. The randomised network gives up a little at home (cost {f(RND[H0]["cost"],2)} against {f(NOM[H0]["cost"],2)}) and in exchange holds {f(RND["120 ms late"]["hold"])} m at 120 ms delay, {f(RND[CB]["hold"])} m on the combined drone, and stays close to the PID on most tests, while still settling sooner at home ({min(ST["rand"]):.1f} to {max(ST["rand"]):.1f} s inside 5 cm, against the PID’s {ST["pid"]:.2f} s). It even handled conditions outside what it trained on (120 ms, 0.2 s motors), within limits: with 0.3 s motors, 2.5 times slower than its slowest training drone (0.12 s), it swings by {f(RND["motors 0.3 s"]["hold"],2)} m, worse than the PID.</p>
  <p>Three lessons from the table carry over to every learned controller:</p>
  <ul>
   <li><b>Test away from home.</b> A score in the training simulator says almost nothing about the real machine.</li>
   <li><b>Randomise what you are unsure of</b>, generously, and measure how wide the range has to be.</li>
   <li><b>Keep a simple controller as a baseline and a backup.</b> Real systems often let the learned policy give setpoints or a small correction on top of a PID, with a failsafe (Lesson 49) that takes over if anything looks wrong.</li>
  </ul>
  {quizbox("q2")}
'''))

S.append(dict(id="vla", toc="Vision-language-action models", h2="Where this is heading: vision-language-action models", body=f'''
  <p>Our network saw three numbers. The newest robot controllers see camera images and read an instruction in plain words, and output motor commands: <a href="{G}vision-language-action-model">vision-language-action models</a> (VLAs), built on the vision-language models of Lesson 37. Ask “pick up the red cup and put it in the box” and the same model handles the seeing, the understanding and the moving.</p>
  <p>Most are large, but a small open one exists: <b>SmolVLA</b> (Shukor and others, 2025), released under the Apache-2.0 licence, about half a billion parameters according to its model card. Its paper says it is “designed to be trained on a single GPU and deployed on consumer-grade GPUs or even CPUs”. It controls robot arms from camera views and the arm’s joint readings; it does not fly drones. We did not run it here (its weights are on a site this course machine cannot reach), so we give no speed of our own.</p>
  <p>Everything in this lesson applies to VLAs too, more so: they learn from data recorded on particular robots in particular rooms, and the gap to a new robot or a new room is the first thing to measure.</p>
'''))

S.append(dict(id="lab", toc="Gap lab", h2="Try it: take each controller somewhere new", body='''
  <p>The three controllers from the table, running in your browser with the trained weights. Change the drone and watch who copes.</p>
  <div class="ctl"><label for="gm">Weight</label><input type="range" id="gm" min="0.8" max="2" step="0.05" value="1.2"><output id="gmo" class="num">1.20 kg</output></div>
  <div class="ctl"><label for="gl">Motor lag</label><input type="range" id="gl" min="0.02" max="0.35" step="0.01" value="0.05"><output id="glo" class="num">0.05 s</output></div>
  <div class="ctl"><label for="gd">Delay</label><input type="range" id="gd" min="0" max="7" step="1" value="0"><output id="gdo" class="num">0 ms</output></div>
  <div class="ctl"><label for="gn">Sensor noise</label><input type="range" id="gn" min="0" max="0.12" step="0.01" value="0"><output id="gno" class="num">0 m</output></div>
  <svg id="gplot" viewBox="0 0 440 260" width="440" role="img" aria-label="Height over eight seconds for the three controllers"></svg>
  <div class="res" id="gres" aria-live="polite"></div>
  <ol class="try">
   <li>Leave everything as simulated. Which controller gets to 2 m first, and which overshoots?</li>
   <li>Raise the motor lag to 0.3 s. Which controller starts to swing, and which barely notices?</li>
   <li>Find a drone on which the randomised network does worse than the PID.</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a learned controller is small", body=f'''
  <ul>
   <li><b>{R["params"]} weights</b> take 324 bytes as 32-bit floats. One decision took {R["mlp_us"]} µs in NumPy on the course machine (an Intel Xeon at 2.10 GHz), mostly NumPy’s fixed cost; written out in C on a flight controller it is a few hundred multiplications.</li>
   <li><b>Training is the expensive part</b>, and it is cheap here: {min(TS):.0f} to {max(TS):.0f} s for the perfect simulator, {min(TR):.0f} to {max(TR):.0f} s with randomised drones, all on a CPU. Larger policies (camera inputs, many joints) need GPUs and hours, which is why learned controllers are trained on a desktop and only <i>run</i> on the drone.</li>
   <li><b>A VLA is the opposite extreme:</b> half a billion parameters instead of 81, so on a small board it runs at a few decisions per second at best, and a fast PID loop underneath still keeps the machine stable.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where learned control is used, and the cautions", body='''
  <ul>
   <li><b>Agile flight and walking:</b> drone racing and legged robots use policies trained in simulation with heavy randomisation, run on board.</li>
   <li><b>Manipulation:</b> robot arms learning to grasp varied objects, increasingly with VLAs.</li>
   <li><b>Tuning helpers:</b> learning PID gains, or a small correction on top of a classical controller, keeps most of the predictability.</li>
  </ul>
  <p>Two cautions. A learned controller comes with no guarantee: it can do something strange in a situation it never met, and you cannot read its reasons from its weights. So keep it inside a cage of simple checks (limits on thrust and tilt, a geofence, a failsafe that hands back to a PID). And a simulator that leaves out something important, such as wind gusts or a ground effect near landing, trains a controller that knows nothing of it; randomise what you are unsure of and test where it matters.</p>
'''))

ROUTE = [("Learning a controller", "Sections 1–4 · the idea, the set-up, one round, at home", ["why", "setup", "round", "home"]),
         ("Away from home", "Sections 5–7 · the reality gap, randomisation, VLAs", ["gap", "random", "vla"]),
         ("Try and size it", "Sections 8–10, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["How does simple random search improve the network?", ["It works out the gradient of the cost with backpropagation through the simulator", "It tries a random nudge both ways and moves towards the better one", "It copies the PID gains", "It asks a person which flight was better"], 1, "Only flights and scores are needed.",
   ["No derivatives are used.", None, "It knows nothing of PID.", "The score is computed."]],
  ["In its own simulator the learned network beat PID. What did it do differently?", ["It used a much larger thrust limit than the PID was allowed", "It pushed hard, then braked at the right moment", "It flew to a lower height", "It skipped the climb"], 1, "That exact timing is also its weakness.",
   ["Both share the same limit.", None, "Both aim at 2 m.", "Both climb from the ground."]],
 ],
 "q2": [
  ["The network trained in the perfect simulator swung by 0.43 m on the combined test drone. Why?", ["The network has far too few weights to fly a drone at all", "It learned the exact timing of one imaginary drone", "The PID interfered", "The test was broken"], 1, "Domain randomisation brought it to 0.06 m.",
   ["81 weights fly the simulated drone well.", None, "Each controller flew alone.", "The PID passed the same test."]],
  ["What does domain randomisation change?", ["It adds random noise to the network’s weights after training is done", "Every training flight uses a different drone", "It trains on real flights", "It removes the simulator"], 1, "A policy that works on many cannot rely on one’s quirks.",
   ["It changes the drones, not the weights.", None, "Still all simulated.", "The simulator is the point."]],
 ],
 "final": [
  ["What is the sim-to-real gap?", ["The delay between the simulator and the screen", "The loss when a controller from simulation meets the real machine", "The size difference between two drones", "The time to copy a policy"], 1, "Here: from 0.001 m at home to 0.43 m on the combined drone.",
   ["Not about display.", None, "Size is one cause, not the gap.", "Copying is instant."]],
  ["What did the learned network take as its inputs?", ["A camera image of the drone and an instruction written in words", "The height error, the vertical speed and the running error sum", "The PID’s output", "Nothing"], 1, "Three numbers in, one thrust out.",
   ["That is a VLA.", None, "It replaces the PID.", "It needs inputs to act."]],
  ["Why does the PID barely change between test drones?", ["Because it was secretly retrained on each test drone first", "Three gains are too few to memorise one drone", "It ignores the sensors", "It runs faster"], 1, "Few parameters, cautious behaviour.",
   ["It was never retrained.", None, "It uses them.", "All run at 50 Hz."]],
  ["Which result shows the randomised network has limits?", ["It was worse than PID in the simulator it was trained in", "With 0.3 s motors it swings more than the PID", "It never climbed", "It needs a GPU"], 1, "Randomisation covers what you randomised, and a little more.",
   ["It was better there.", None, "It climbs fast.", "It trained on a CPU."]],
  ["How many simulated flights did one training run use?", ["300", "9,600", "81", "96,000"], 1, "300 rounds × 32 flights.",
   ["That is the rounds.", None, "That is the weights.", "Ten times too many."]],
  ["What is a vision-language-action model?", ["A model that writes descriptions of robot videos", "A model that turns images and words into robot actions", "A PID with a camera", "A simulator"], 1, "SmolVLA is a small open one for arms.",
   ["It acts, it does not only describe.", None, "It is a learned network.", "It is a controller."]],
  ["What do the SmolVLA paper and model card say about its size and hardware?", ["About 70 billion parameters that need a whole data centre to run", "About 0.5 billion parameters, for consumer GPUs or CPUs", "81 weights", "It runs only on drones"], 1, "We could not measure it ourselves here.",
   ["Far smaller.", None, "That is our network.", "It controls arms."]],
  ["A learned controller goes on a real drone. What should surround it?", ["Nothing; if it worked in simulation it will work on the real drone", "Limits, a geofence and a failsafe back to a PID", "A bigger network", "A second learned controller"], 1, "Keep the cage of simple checks.",
   ["The table shows otherwise.", None, "Size is not safety.", "Two unknowns are not safer."]],
 ],
}

STEPSJS = r'''
const AS=[['Where we are','Two weights, at the dot. Contours show the cost: lower towards the centre.','θ = (0.2, 0.9)'],
 ['A random direction','Pick a random direction d.','d = (0.6, −0.8)'],
 ['Try both ways','Fly with θ + σd and with θ − σd, and read both costs.','cost(θ + σd) = 2.1,  cost(θ − σd) = 3.4'],
 ['Step towards the better','The plus side scored lower, so step along +d, by an amount that grows with the difference.','θ ← θ + step × (3.4 − 2.1) × d'],
 ['Many directions','Do this for 16 directions at once, keep the best 8, average their steps, and repeat for 300 rounds.','one round = 32 flights']];
function drawArs(st){const cx=300,cy=150;let h='';for(let r=30;r<=180;r+=30)h+=`<ellipse cx="${cx}" cy="${cy}" rx="${r*1.3}" ry="${r}" style="fill:none;stroke:var(--line2)"/>`;
 h+=`<circle cx="${cx}" cy="${cy}" r="5" style="fill:var(--ok)"/><text x="${cx+8}" y="${cy-8}" style="font:12px var(--f-body);fill:var(--mute)">lowest cost</text>`;
 const p=[120,95],d=[0.6,0.8],s=45;h+=`<circle cx="${p[0]}" cy="${p[1]}" r="7" style="fill:var(--acc)"/>`;
 if(st>=1)h+=`<line x1="${p[0]-d[0]*s}" y1="${p[1]-d[1]*s}" x2="${p[0]+d[0]*s}" y2="${p[1]+d[1]*s}" style="stroke:var(--mute);stroke-dasharray:4 4"/>`;
 if(st>=2){h+=`<circle cx="${p[0]+d[0]*s}" cy="${p[1]+d[1]*s}" r="6" style="fill:var(--ok)"/><text x="${p[0]+d[0]*s+8}" y="${p[1]+d[1]*s+4}" style="font:600 12px var(--f-mono);fill:var(--ink)">2.1</text>`;h+=`<circle cx="${p[0]-d[0]*s}" cy="${p[1]-d[1]*s}" r="6" style="fill:var(--hot)"/><text x="${p[0]-d[0]*s+8}" y="${p[1]-d[1]*s+4}" style="font:600 12px var(--f-mono);fill:var(--ink)">3.4</text>`}
 if(st>=3)h+=`<line x1="${p[0]}" y1="${p[1]}" x2="${p[0]+d[0]*80}" y2="${p[1]+d[1]*80}" style="stroke:var(--acc);stroke-width:3"/><circle cx="${p[0]+d[0]*80}" cy="${p[1]+d[1]*80}" r="7" style="fill:var(--acc)"/>`;
 if(st>=4){const q=[p[0]+d[0]*80,p[1]+d[1]*80];h+=`<polyline points="${q[0]},${q[1]} ${q[0]+40},${q[1]-5} ${q[0]+75},${q[1]-20} ${cx-10},${cy+5}" style="fill:none;stroke:var(--acc);stroke-width:2;stroke-dasharray:3 3"/>`}
 return h}
AM.stepper('arssteps',{steps:AS,draw:drawArs});
'''

LABJS = r'''
const $=id=>document.getElementById(id),WN=@@WN@@,WR=@@WR@@,GR=9.81,DRG=0.3,DT=0.005,CE=4,T=8;
function mlp(w,o){let s=0;for(let j=0;j<16;j++){let a=w[48+j];for(let i=0;i<3;i++)a+=o[i]*w[i*16+j];s+=Math.tanh(a)*w[64+j]}return 1+s+w[80]}
const pid=o=>1+1.7*o[0]+1.0*o[2]+1.0*o[1];
function rnd(s){return()=>{s=(s*16807)%2147483647;return s/2147483647}}
function gauss(r){let u=0;while(u===0)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())}
function fly(pol,mass,lag,delay,noise){const g=rnd(2024);let z=0,v=0,th=0,u=0,I=0,hist=[];for(let i=0;i<8;i++)hist.push([0,0]);const zs=[];let hold=0,nh=0;
 for(let k=0;k<T/DT;k++){if(k%CE===0){hist.unshift([z+noise*gauss(g),v+2*noise*gauss(g)]);hist.pop();const m=hist[delay],e=2-m[0];I=Math.max(-5,Math.min(5,I+e*DT*CE));u=Math.max(0,Math.min(2,pol([e/2,-m[1]/2,I/2])))*1.2*GR}
  th+=DT/lag*(u-th);const f=th-mass*GR-DRG*mass*v;v+=f/mass*DT;z+=v*DT;if(z<0){z=0;v=Math.max(v,0)}if(k*DT>=4){hold+=(z-2)**2;nh++}if(k%10===0)zs.push(z)}
 return{zs,hold:Math.sqrt(hold/nh),peak:Math.max(...zs)}}
function draw(){const m=+$('gm').value,l=+$('gl').value,d=+$('gd').value,n=+$('gn').value;$('gmo').textContent=m.toFixed(2)+' kg';$('glo').textContent=l.toFixed(2)+' s';$('gdo').textContent=(d*20)+' ms';$('gno').textContent=n.toFixed(2)+' m';
 const C=[['PID','var(--mute)',fly(pid,m,l,d,n)],['learned, perfect sim','var(--hot)',fly(o=>mlp(WN,o),m,l,d,n)],['learned, varied drones','var(--acc)',fly(o=>mlp(WR,o),m,l,d,n)]];
 const N=C[0][2].zs.length,X=i=>40+i/(N-1)*390,Y=a=>225-a*60;let h='';for(let a=0;a<=3.5;a+=0.5)h+=`<line x1="40" y1="${Y(a)}" x2="430" y2="${Y(a)}" style="stroke:var(--line)"/><text x="34" y="${Y(a)+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${a}</text>`;
 for(let s=0;s<=8;s+=2)h+=`<text x="${X(s/T*(N-1))}" y="243" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${s} s</text>`;
 h+=`<line x1="40" y1="${Y(2)}" x2="430" y2="${Y(2)}" style="stroke:var(--ok);stroke-dasharray:5 4"/>`;
 C.forEach(([nm,c,r])=>h+=`<polyline points="${r.zs.map((a,i)=>X(i)+','+Y(Math.min(a,3.6))).join(' ')}" style="fill:none;stroke:${c};stroke-width:2.2"/>`);$('gplot').innerHTML=h;
 $('gres').innerHTML=C.map(([nm,c,r])=>`<div><span style="color:${c}">${nm}</span><b class="num">holds ±${r.hold.toFixed(3)} m, peak ${r.peak.toFixed(2)} m</b></div>`).join('')}
['gm','gl','gd','gn'].forEach(i=>$(i).oninput=draw);draw();
'''.replace("@@WN@@", json.dumps(R["weights"]["nom"])).replace("@@WR@@", json.dumps(R["weights"]["rand"]))

LESSON = dict(
    num=50, slug="50-learned-control", stage=8, stage_name="Robotics and control", concept="learnedctrl",
    title="Learned control and sim-to-real", short="Learned control and sim-to-real",
    lede="Train a small network to fly the drone by trial and error in a simulator, watch it beat the hand-tuned PID, then take it to drones that differ from the one it learned on. You will measure the reality gap, close it by training on many drones at once, and meet the vision-language-action models that control robot arms from words and pictures.",
    minutes=50, needs="needs Lessons 41 and 49",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-50-learned-control.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; training takes about a minute there (about 15 s on a laptop).",
    nb_intro="Now build it yourself: many drones simulated at once, a small network controller, simple random search, training in a perfect and in a randomised simulator, and the reality-gap table.",
    keyterms=[("sim-to-real-gap", "sim-to-real gap"), ("domain-randomisation", "domain randomisation"), ("random-search-rl", "random search"), ("vision-language-action-model", "vision-language-action model")],
    prev=("Lesson 49 · ROS 2, PX4 and simulation", "How the parts are wired, and tested.", "../49-ros2-px4-sim/"),
    next=("Stage 8 project · Hold a simulated drone at a height", "Put the stage together.", "../../projects/stage-8-hold-height/"),
    next_text="Stage 8 is complete: frames, control, estimation, planning, the software that joins them and controllers that learn. The optional project puts Lessons 46 and 47 together. Then Stage 9 turns to knowledge: reading documents into pieces an agent can search.",
    read='Lynch and Park, <a href="https://hades.mech.northwestern.edu/index.php/Modern_Robotics"><i>Modern Robotics</i></a> (free preprint PDF), chapter 11, Robot Control, for the classical side; and the SmolVLA paper, <a href="https://arxiv.org/abs/2506.01844">arXiv 2506.01844</a>, for where learned control is heading. See the <a href="../../sources/#src-modrob">sources page</a>.',
)

CHEAT = dict(
    lede="A learned controller, random search, the reality gap and domain randomisation. Prints on one sheet.",
    key_aria="random search moves the weights by the step size times the difference in reward between the plus and minus tries, times the direction",
    key=[(None, "θ ← θ + α Σ (r₊ − r₋) d", "Random search", "16 directions, best 8, 300 rounds"), ("Randomise", "every flight a different drone", "Close the gap", "0.43 m → 0.06 m on the test drone")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A controller can be learned in simulation by <a href="../../../glossary/#random-search-rl">trial and score</a>. It can beat a hand-tuned one at home and fail on a slightly different real machine: the <a href="../../../glossary/#sim-to-real-gap">sim-to-real gap</a>. <a href="../../../glossary/#domain-randomisation">Domain randomisation</a> trains on many variations so the real one is just another.</p>'),
     dict(h="Holding error (m)", body='<table><tr><td></td><td>PID</td><td>perfect</td><td>varied</td></tr><tr><td>home</td><td>0.035</td><td>0.001</td><td>0.009</td></tr><tr><td>120 ms late</td><td>0.036</td><td>0.175</td><td>0.005</td></tr><tr><td>motors 0.3 s</td><td>0.046</td><td>0.887</td><td>0.168</td></tr><tr><td>combined</td><td>0.046</td><td>0.432</td><td>0.064</td></tr></table>'),
     dict(h="Sizes", body='<table><tr><td>our network</td><td class="eq">81 weights</td></tr><tr><td>one decision</td><td class="eq">~9 µs NumPy</td></tr><tr><td>training</td><td class="eq">12–20 s CPU</td></tr><tr><td>SmolVLA</td><td class="eq">~0.5 B, Apache-2.0</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Test away from the training simulator.</li><li>Randomise what you are unsure of.</li><li>Keep a PID and a failsafe around it.</li><li>No guarantees from weights.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>d = rng.standard_normal((16, n))                    # random search, one round\nr_plus, r_minus = score(theta + s * d), score(theta - s * d)\nbest = top 8 by max(r_plus, r_minus)\ntheta += step / (8 * std) * ((r_plus - r_minus)[best, None] * d[best]).sum(0)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy, so all of it runs in the browser lab; the two training cells take about a minute each there.")

ENV = open(os.path.join(HERE, "l50_env_ref.py")).read()
TRN = open(os.path.join(HERE, "l50_train_ref.py")).read()
C1 = ENV.strip() + '''

rng = np.random.default_rng(0)
o = rollout(pid_policy, (1.7, 1.0, 1.0), 1, rng)
print(f"Lesson 46's PID: cost {o['cost'][0]:.2f}, holding error {o['hold_rms'][0]:.3f} m, highest {o['peak'][0]:.2f} m")'''
C2 = "def ars" + TRN.split("def ars")[1].split('if __name__')[0].rstrip() + '''

import time
t = time.time(); theta_perfect, _ = ars(False, seed=0, iters=300); print(f"trained in the perfect simulator in {time.time() - t:.0f} s")
o = rollout(mlp, theta_perfect, 1, np.random.default_rng(0))
print(f"learned network at home: cost {o['cost'][0]:.2f}, holding error {o['hold_rms'][0]:.3f} m, highest {o['peak'][0]:.2f} m")'''
C3 = '''t = time.time(); theta_varied, _ = ars(True, seed=0, iters=300); print(f"trained on randomised drones in {time.time() - t:.0f} s")'''
C4 = '''TESTS = {"as simulated": {}, "120 ms late": dict(delay=6), "motors 0.3 s": dict(lag=0.3), "weak battery": dict(umax=1.3),
         "1.8 kg": dict(mass=1.8), "combined": dict(mass=1.45, lag=0.15, noise=0.06, delay=4)}
def hold(policy, params, **kw):
    return np.mean([rollout(policy, params, 1, np.random.default_rng(s), **kw)["hold_rms"][0] for s in range(5)])
print(f"{'test drone':<14}{'PID':>8}{'perfect':>10}{'varied':>9}")
for name, kw in TESTS.items():
    print(f"{name:<14}{hold(pid_policy, (1.7, 1.0, 1.0), **kw):8.3f}{hold(mlp, theta_perfect, **kw):10.3f}{hold(mlp, theta_varied, **kw):9.3f}")'''

NOTEBOOK = [
 ("md", "## 1. Many drones at once, and a network controller\n\n`rollout` flies a whole batch of drones side by side; each can have its own weight, motor lag, noise and delay."),
 ("code", C1),
 ("md", "## 2. Simple random search, in the perfect simulator"),
 ("code", C2),
 ("md", "## 3. The same, on randomised drones"),
 ("code", C3),
 ("md", "## 4. The reality-gap table"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Widen the randomisation to motors from 0.03 to 0.3 s. Does the varied network now pass the 0.3 s test? What does it lose at home?\n- Train with 4 hidden units instead of 16 (change `H` and `NP`). Is the perfect-sim network still brittle?\n- Add a gust (a downward push for half a second at 5 s) to the tests. Which controller copes best?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l50_yt.py"))

F = "../lessons/50-learned-control/"
TERMS = [
 dict(id="sim-to-real-gap", name="Sim-to-real gap", also="reality gap", defn="The loss of performance when a controller or model trained in simulation is used on the real system, because the simulation differs from reality.",
      phys="A network that held 2 m to the millimetre in its simulator swung by 0.43 m on a slightly heavier, slower, noisier drone.", first=(F + "#why", "Lesson 50 · 1 Can a controller be learned?"), rel=["domain-randomisation", "software-in-the-loop"]),
 dict(id="random-search-rl", name="Random search (for control)", also="augmented random search, ARS", defn="A simple reinforcement-learning method that improves a policy by trying random changes to its parameters in both directions and moving towards the better-scoring side.",
      phys="300 rounds of 32 simulated flights taught an 81-weight network to fly the course’s drone in about 12 seconds.", first=(F + "#setup", "Lesson 50 · 2 The set-up"), rel=["policy-gradient", "sim-to-real-gap"]),
 dict(id="domain-randomisation", name="Domain randomisation", also="dynamics randomisation", defn="Training in simulation with the uncertain parts of the world (mass, delays, friction, lighting, noise) changed at random every episode, so that the learned policy works across all of them.",
      phys="Training on drones of 0.9 to 1.5 kg with varied motors cut the error on a test drone from 0.43 to 0.06 m.", first=(F + "#random", "Lesson 50 · 6 Closing the gap"), rel=["sim-to-real-gap"]),
 dict(id="vision-language-action-model", name="Vision-language-action model", also="VLA", defn="A model that takes camera images and an instruction in words, often with the robot’s own sensor readings, and outputs robot actions.",
      phys="SmolVLA, an open Apache-2.0 model of about half a billion parameters, controls robot arms this way.", first=(F + "#vla", "Lesson 50 · 7 Vision-language-action models"), rel=["sim-to-real-gap"]),
]
