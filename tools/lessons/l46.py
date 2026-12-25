"""Lesson 46 · Feedback control and PID.
Experiment (course machine, NumPy, /home/user/s8/l46/exp.py with sim.py): a drone's height. Mass 1.2 kg, gravity 9.81, air drag 0.3 per
second times mass times speed, motors that follow the command with a 0.05 s lag, thrust between 0 and twice the weight (23.5 N); it starts
on the ground and is asked to hold 2 m. Simulated in steps of 2.5 ms; the controller runs at 400 Hz unless stated.
P only (Kp 10): it never settles. With the 0.05 s motor lag the swing grows until the ground and the thrust limits catch it, and the drone
bounces between the ground and 1.68 m (average over the last 2 s 1.11 m short; at rest it would need weight / Kp = 1.18 m). Kp 40: the same,
between the ground and 3.5 m, 75% overshoot. The swing dies out only below a gain between 7.5 and 8 (Kp 7 settles 1.68 m short, = 11.77/7,
after a few minutes; Kp 8 keeps a 1.06 m swing for 400 s). PI (10, 6): no lasting error but 97% overshoot and swinging. PID (10, 6, 6):
1.7% overshoot, inside 5 cm by 2.38 s, no lasting error. Height noise 0.05 m: raw derivative saturates the motors (thrust spread 11.5 N, the
drone sits 0.49 m low); derivative smoothed over 0.05 s: 2.98 s, thrust spread 5.9 N. Loop rate: 400 Hz to about 7 Hz barely matters;
5 Hz overshoots 10%, 4 Hz never settles. Held on the ground for 3 s: with anti-windup it peaks at 2.08 m, without at 4.40 m.
A 5 N downdraught for 0.5 s at 6 s: 0.28 m dip, back within 5 cm at 9.5 s. Feedforward of the hover thrust with PD: settles in 1.73 s;
10% heavier drone: 0.12 m short; PID copes with the heavier drone (1.2% overshoot, 2.57 s). One PID step in Python: about 0.2 us.
Reading: Astrom and Murray, Feedback Systems (first edition, free online), chapter 10, PID Control (titles checked on the book's wiki)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l46_results.json")))
RT = R["rates"]; H = R["hand"]

def f(v, d=2): return f"{v:.{d}f}".replace("-", "−")

S = []
S.append(dict(id="why", toc="Measure and correct", h2="Measure, compare, correct, repeat", body=f'''
  <p>Lesson 45 told us where the drone is. Now keep it there. Ask your drone to hover at 2 metres and you meet the problem every machine has: you cannot simply set the motors to “2 metres”. The thrust that holds it depends on its weight, the battery voltage, the air, a gust that arrives without warning. Fixed settings drift.</p>
  <p>The answer is <a href="{G}feedback-loop">feedback</a>. Measure the height, compare it with the height you want (the <a href="{G}setpoint">setpoint</a>), and change the thrust according to the difference, the <b>error</b>. Then do it again, hundreds of times a second. You do this when you ride your motorbike at a steady 60: glance at the speedometer, a little more throttle if you are slow, a little less if fast. Nobody calculates the exact throttle for a hill; the loop finds it.</p>
  <p>Our running example, simulated on the course machine: a 1.2 kg drone, motors that take 0.05 s to respond and can push at most twice its weight, a little air drag. It starts on the ground and is told to hold 2 m. Holding it still needs {R["hover_N"]} N of thrust, its weight.</p>
'''))

S.append(dict(id="p", toc="Proportional", h2="P: push in proportion to the error", body=f'''
  <p>The simplest rule: thrust proportional to the error. Two metres short, push hard; one centimetre short, push a little.</p>
  <p class="eq">u = K<sub>p</sub> · e,  e = setpoint − height</p>
  <p>With K<sub>p</sub> = 10 newtons per metre, the drone lifts off, but it never gets near 2 m and never goes still: in the last 2 seconds of a 10-second flight it bounces between the ground and {R["P"]["hi2"]:.2f} m, {f(-R["P"]["ss_err"])} m short on average. Simple arithmetic says where it would hang if it ever went still: to hold its weight of {R["hover_N"]} N, P needs an error of {R["hover_N"]} ÷ 10 = {f(R["droop_pred"])} m. No error, no thrust, so P alone can never sit exactly on the setpoint. This leftover is the <a href="{G}steady-state-error">steady-state error</a>.</p>
  <p>Why does it never go still? The motors take 0.05 s to answer, so every push arrives a little late, and a late push can feed a swing instead of calming it. In this simulation the swing dies out only when K<sub>p</sub> is below a value between 7.5 and 8. With K<sub>p</sub> = 7 it does go still, after a few minutes, {f(R["P7"]["pred"],2)} m short (11.77 ÷ 7), only about {R["P7"]["settled"]:.1f} m off the ground.</p>
  <p>Turn up the gain to K<sub>p</sub> = 40: at rest it would need only 11.77 ÷ 40 = 0.29 m of error, but it never rests. It shoots {R["P40"]["overshoot"]:.0f}% past its target and keeps swinging between the ground and {R["P40"]["hi2"]:.1f} m. A stronger push gets there faster and carries more speed into the target, and the motor lag means the correction always arrives a little late. Low gain is steady but far short; high gain would be closer but never settles. P alone cannot have both.</p>
'''))

S.append(dict(id="pid", toc="I and D", h2="I remembers, D looks ahead", body=f'''
  <p>Two more terms fix the two problems.</p>
  <ul>
   <li><b>I, the integral,</b> adds up the error over time. While the drone hangs short, the sum grows, and so does the push, until the error is gone. When the error is zero the integral stays where it got to, holding exactly the thrust the weight needs. It is the controller’s memory: “I have been low for a while, push more.” With K<sub>i</sub> = 6 the leftover vanishes, but the drone now overshoots by {R["PI"]["overshoot"]:.0f}%, because the memory keeps pushing after it arrives.</li>
   <li><b>D, the derivative,</b> uses how fast the error is changing. If the error is shrinking fast, the drone is about to arrive, so D eases off early, like letting go of the throttle before a red light. It is the brake.</li>
  </ul>
  <p class="eq">u = K<sub>p</sub> e + K<sub>i</sub> ∫ e dt + K<sub>d</sub> de/dt</p>
  <p>That is the <a href="{G}pid-controller">PID controller</a>, and with K<sub>p</sub> = 10, K<sub>i</sub> = 6, K<sub>d</sub> = 6 our drone climbs to 2 m with {R["PID"]["overshoot"]}% <a href="{G}overshoot">overshoot</a>, stays within 5 cm after {R["PID"]["settle"]} s (its <a href="{G}settling-time">settling time</a>) and ends with no error. Three numbers, no model of the drone. That is why PID runs inside nearly every drone, oven, cruise control and factory valve.</p>
'''))

STEPS = stepper_html("pidsteps", "Worked example: one PID step by hand",
    "Halfway up: the drone is at 1.50 m, it was at 1.48 m 0.02 s ago, and the error so far adds up to 1.2 metre-seconds. Gains 10, 6 and 6. Press Play, or use Back and Next.",
    "Step-through of one PID calculation: the three terms as bars, their sum, and the hover thrust for comparison", viewbox="0 0 420 300")

S.append(dict(id="hand", toc="One step by hand", h2="One step, by hand", body=f'''
  {STEPS}
  <p>The sum, {f(H["u"],1)} N, is well below the {R["hover_N"]} N that holds the drone up. So at this moment the controller is <i>braking</i>: the drone is rising at 1 m/s with half a metre to go, and D says it will overshoot if it keeps that speed. Each term has a plain job: P reacts to where you are, I to where you have been, D to where you are heading.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="real", toc="Real-world troubles", h2="What goes wrong on a real drone", body=f'''
  <p>The textbook PID is a starting point. Four problems appear the moment it meets hardware, and each has a standard fix. All measured on the same simulated drone.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>problem</th><th>what happens</th><th>fix</th><th>after the fix</th></tr></thead><tbody>
   <tr><td><b>Noisy sensor</b>: height read with ±5 cm of noise</td><td>D takes the slope of the noise, which is huge. The thrust command jumps by {f(R["noise_raw"]["u_std_last2"],1)} N (spread), the motors hit their limits, and the drone sits {f(-R["noise_raw"]["ss_err"])} m low.</td><td>Smooth the derivative over about 0.05 s.</td><td>Settles in {R["noise_filt"]["settle"]} s; thrust spread {f(R["noise_filt"]["u_std_last2"],1)} N.</td></tr>
   <tr><td><b>Integral windup</b>: held on the ground for 3 s</td><td>The integral keeps adding error the motors cannot act on. Released, the drone shoots up to {f(R["windup_False"]["maxz"])} m.</td><td><a href="{G}integral-windup">Anti-windup</a>: stop adding while the thrust is at its limit.</td><td>Peaks at {f(R["windup_True"]["maxz"])} m.</td></tr>
   <tr><td><b>Unknown weight</b>: 10% heavier than expected</td><td>With <a href="{G}feedforward">feedforward</a> of the expected hover thrust and only P and D, it settles fast ({R["ffPD"]["settle"]} s) when the weight is right, but hangs {f(-R["ffPD_heavy"]["ss_err"])} m short when it is wrong.</td><td>Keep I, so the loop learns the real weight.</td><td>PID: {R["PID_heavy"]["overshoot"]}% overshoot, {R["PID_heavy"]["settle"]} s, no error.</td></tr>
   <tr><td><b>Gusts</b>: a 5 N downdraught for half a second at 6 s</td><td>The drone drops {f(R["gust"]["dip"]*100,0)} cm.</td><td>Nothing extra: this is what feedback is for.</td><td>Back within 5 cm at {R["gust"]["back"]} s, 3 s after the gust ends.</td></tr>
  </tbody></table></div>
  <p>The last row is the point of the whole lesson. Nobody told the controller a gust was coming, or how strong. It saw the height fall and pushed back.</p>
'''))

S.append(dict(id="rate", toc="How fast to loop", h2="How fast must the loop run?", body=f'''
  <p>A computer runs the loop in steps: measure, compute, set the motors, wait. How long can it wait? Measured on the same drone with the same gains:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>loop rate</th><th>overshoot</th><th>inside 5 cm after</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{round(1/float(k))} Hz</td><td class="num">{v["overshoot"]}%</td><td class="num">{str(v["settle"]) + " s" if v["settle"] else "never in 10 s"}</td></tr>' for k, v in RT.items())}
  </tbody></table></div>
  <p>Height changes slowly, so this loop is happy down to about 7 Hz and falls apart only at 4 to 5 Hz. The rule of thumb is to sample many times faster than the quickest thing the loop must react to. A drone’s <i>tilt</i> changes in hundredths of a second, which is why flight controllers run their attitude loops at hundreds of hertz and their position loops much slower: fast loops inside slow ones, a <b>cascade</b>.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Tuning lab", h2="Try it: tune the hover yourself", body='''
  <p>The same drone, simulated in your browser for 10 seconds. Drag the gains and watch the height (blue) and the thrust command (grey).</p>
  <div class="ctl"><label for="pkp">K<sub>p</sub></label><input type="range" id="pkp" min="0" max="40" step="1" value="10"><output id="pkpo" class="num">10</output></div>
  <div class="ctl"><label for="pki">K<sub>i</sub></label><input type="range" id="pki" min="0" max="15" step="0.5" value="6"><output id="pkio" class="num">6</output></div>
  <div class="ctl"><label for="pkd">K<sub>d</sub></label><input type="range" id="pkd" min="0" max="15" step="0.5" value="6"><output id="pkdo" class="num">6</output></div>
  <div class="ctl"><label for="pnz">Sensor noise</label><input type="range" id="pnz" min="0" max="0.1" step="0.01" value="0"><output id="pnzo" class="num">0 m</output></div>
  <div class="ctl"><label for="phz">Loop rate</label><select id="phz"><option value="400">400 Hz</option><option value="50">50 Hz</option><option value="10">10 Hz</option><option value="5">5 Hz</option><option value="4">4 Hz</option></select>
   <label><input type="checkbox" id="paw" checked> anti-windup</label> <label><input type="checkbox" id="pgu"> gust at 6 s</label> <label><input type="checkbox" id="pho"> held down for 3 s</label></div>
  <svg id="pplot" viewBox="0 0 440 260" width="440" role="img" aria-label="Height and thrust over ten seconds"></svg>
  <div class="res" id="pres" aria-live="polite"></div>
  <ol class="try">
   <li>Set K<sub>i</sub> and K<sub>d</sub> to 0. Does it ever go still with K<sub>p</sub> = 10, or with 30? Watch the lowest and highest points.</li>
   <li>Bring back K<sub>i</sub> = 6 only. How big is the overshoot? Now add K<sub>d</sub> until it stops swinging.</li>
   <li>Tick “held down” and untick anti-windup. How high does it fly when released?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a PID costs almost nothing", body=f'''
  <ul>
   <li><b>One step is a few multiplications.</b> A PID step in plain Python took about {f(R["pid_step_us"],1)} µs on the course machine (an Intel Xeon at 2.10 GHz). At 400 Hz that is under a ten-thousandth of the processor. The flight controller on a real drone runs it in C on a small microcontroller, many loops at once.</li>
   <li><b>The whole 10-second simulation</b> took about {R["sim10s_ms"]:.0f} ms in Python: a tuning search over hundreds of gain settings fits in a few seconds on a laptop or a Raspberry Pi class board (it will be several times slower there; the ratios hold).</li>
   <li><b>Where the time really goes</b> on a drone is not the arithmetic but waiting for sensors, filtering their noise (Lesson 47) and keeping the loop on time. A loop that sometimes runs late behaves like a slower loop, and the table above shows where that ends.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where feedback control is used", body='''
  <ul>
   <li><b>Drones:</b> PX4 and other open autopilots stack PID loops: angular rate (fastest), attitude, velocity, position (slowest). Lesson 49 runs one in simulation.</li>
   <li><b>Your house and kitchen:</b> an oven holding 180 °C, a geyser’s thermostat, an inverter AC holding a room’s temperature.</li>
   <li><b>Vehicles:</b> cruise control, an electric motor’s speed controller, a camera gimbal holding a level horizon.</li>
   <li><b>Factories:</b> pressure, flow and temperature in pipes, millions of PID loops.</li>
  </ul>
  <p>Two cautions. Gains tuned in simulation are a first guess: the real drone has a different weight, motor lag and sensor noise, so retune with small steps, a tether and a hand near the kill switch. And PID only reacts to errors; when you know a lot about the machine, model-based control (Lesson 50 and later reading) can do better.</p>
'''))

ROUTE = [("The loop", "Sections 1–4 · feedback, P, I and D, one step by hand", ["why", "p", "pid", "hand"]),
         ("On a real drone", "Sections 5–6 · noise, windup, weight, gusts, loop rate", ["real", "rate"]),
         ("Try and size it", "Sections 7–9, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["With P only and K<sub>p</sub> = 10, why does the 1.2 kg drone stay short of 2 m on average?", ["The motors are too weak to lift it all the way up to 2 m", "Holding 11.8 N needs a lasting error of about 1.2 m", "The sensor is wrong", "P makes it overshoot"], 1, "Thrust = Kp × error, so holding the weight needs a lasting error. (It also never goes still: the motor lag keeps the swing going.)",
   ["They can push twice the weight.", None, "There is no noise in this run.", "With Kp 10 it never reaches the target."]],
  ["In the step by hand, the D term is −6 N. What does it mean?", ["The drone is falling fast and needs a much bigger push upwards", "The error is shrinking fast: about to arrive, so ease off", "The integral is negative", "The sensor failed"], 1, "The error fell from 0.52 to 0.50 m in 0.02 s: D brakes before arrival.",
   ["It is rising, not falling.", None, "I and D are separate terms.", "The readings are fine."]],
 ],
 "q2": [
  ["The drone is held on the ground for 3 s, then let go. Without anti-windup, what happens?", ["It stays on the ground until the whole controller is restarted", "It shoots to about 4.4 m: the integral grew while it was stuck", "It settles faster", "Nothing changes"], 1, "The stored error keeps pushing after release.",
   ["It flies.", None, "It settles later.", "Peak 4.40 m against 2.08 m."]],
  ["Our altitude loop works at 7 Hz. Why do flight controllers still run attitude loops at hundreds of hertz?", ["Because faster loops always use less battery power on any drone", "Tilt changes in hundredths of a second: it needs faster loops", "Because 7 Hz is illegal", "To heat the processor"], 1, "Sample many times faster than the quickest change the loop must catch.",
   ["Speed has little to do with battery use.", None, "There is no such rule.", "It is not about heat."]],
 ],
 "final": [
  ["What is the error in a feedback loop?", ["A fault somewhere in the control code", "The setpoint minus the measurement", "The sensor’s noise", "The motor’s lag"], 1, "Everything the controller does is computed from it.",
   ["That is a bug.", None, "Noise disturbs the measurement.", "Lag delays the response."]],
  ["What does the integral term remember?", ["The very first error the controller ever saw", "How much error there has been over time", "The highest point reached", "The last command it sent to the motors"], 1, "While the drone hangs short, the sum grows until the error is gone.",
   ["It sums them all, not one.", None, "That is not tracked.", "It sums errors, not commands."]],
  ["Which change removes P’s steady-state error?", ["A larger K<sub>p</sub>", "Adding an I term", "A faster loop", "A lighter sensor"], 1, "The integral holds the hover thrust with zero error.",
   ["It shrinks it and adds wobble.", None, "Rate does not change it.", "Weight of the sensor is not the issue."]],
  ["With PID (10, 6, 6), how does the climb to 2 m go?", ["It overshoots by almost 100% and keeps swinging", "1.7% overshoot, inside 5 cm by 2.4 s, no error", "It never leaves the ground", "It climbs but hangs 1.1 m short of the target"], 1, "D brakes the swing; I removes the leftover.",
   ["That was PI without D.", None, "It flies.", "That was P alone."]],
  ["Sensor noise of ±5 cm makes the thrust jump wildly. Which term is to blame, and the fix?", ["P; lower K<sub>p</sub> to zero and rely on the I term", "D; smooth the derivative", "I; remove it", "None; noise never matters"], 1, "The slope of noise is huge; smoothing over 0.05 s halved the thrust spread.",
   ["P scales noise; D scales its slope.", None, "I averages noise away.", "It made the drone sit 0.49 m low."]],
  ["What does feedforward add?", ["A second height sensor fitted to the drone", "The thrust you expect to need, before any error", "A faster processor", "More integral"], 1, "With the right weight PD and feedforward settle in 1.7 s; with the wrong one they hang short.",
   ["It uses a model, not a sensor.", None, "It is a term, not hardware.", "It is separate from I."]],
  ["A 5 N downdraught hits for half a second. What does the PID loop do?", ["It cannot react to anything it was not told about in advance", "The drone dips about 28 cm and is back within 5 cm 3 s later", "The drone falls to the ground", "It climbs to 4 m"], 1, "Feedback reacts to what it measures.",
   ["Reacting to the unknown is the point of feedback.", None, "It recovers.", "That was windup."]],
  ["One PID step takes about 0.2 µs in Python. What limits a real drone’s loop instead?", ["The square roots and divisions in the PID formula", "Waiting for sensors, filtering and keeping time", "The size of the gains", "Nothing; it can run at any rate"], 1, "The arithmetic is tiny; timing and sensing are the hard part.",
   ["A PID has no square roots.", None, "Gains are just numbers.", "Late loops act like slow ones."]],
 ],
}

HJ = json.dumps(H)
STEPSJS = r'''
const PS=[['The error','Setpoint 2.00 m, height 1.50 m: e = 0.50 m.','e = 2.00 − 1.50 = 0.50'],
 ['P','Push in proportion to the error.','P = 10 × 0.50 = 5.0 N'],
 ['I','The error so far adds up to 1.2 m·s: the memory adds its push.','I = 6 × 1.2 = 7.2 N'],
 ['D','The error went from 0.52 to 0.50 m in 0.02 s: shrinking at 1 m/s. D brakes.','D = 6 × (0.50 − 0.52) ÷ 0.02 = −6.0 N'],
 ['The command','Add them. 6.2 N is less than the 11.77 N that holds the drone up, so it slows its climb before it arrives.','u = 5.0 + 7.2 − 6.0 = 6.2 N']];
function drawPid(st){const vals=[['P',5.0,'var(--acc)'],['I',7.2,'var(--ok)'],['D',-6.0,'var(--hot)'],['sum',6.2,'var(--ink)']],Y0=180,sc=10;let h='';
 h+=`<line x1="20" y1="${Y0}" x2="400" y2="${Y0}" style="stroke:var(--line2)"/>`;
 h+=`<line x1="20" y1="${Y0-11.77*sc}" x2="400" y2="${Y0-11.77*sc}" style="stroke:var(--mute);stroke-dasharray:5 4"/><text x="400" y="${Y0-11.77*sc-6}" text-anchor="end" style="font:12px var(--f-body);fill:var(--mute)">hover 11.77 N</text>`;
 const show=[0,1,2,3,4][st];vals.forEach(([n,v,c],i)=>{const on=(i<3&&st>=i+1)||(i===3&&st>=4);const x=50+i*90,hgt=v*sc;
  h+=`<rect x="${x}" y="${v>0?Y0-hgt:Y0}" width="56" height="${Math.abs(hgt)}" rx="4" style="fill:${c};opacity:${on?0.8:0.08}"/>`;
  h+=`<text x="${x+28}" y="${Y0+(v>0?18:-hgt+18)}" text-anchor="middle" style="font:600 13px var(--f-body);fill:var(--ink);opacity:${on?1:0.3}">${n}</text>`;
  if(on)h+=`<text x="${x+28}" y="${v>0?Y0-hgt-6:Y0-6}" text-anchor="middle" style="font:600 13px var(--f-mono);fill:var(--ink)">${v.toFixed(1).replace('-','−')}</text>`});
 if(st===0)h+=`<text x="210" y="40" text-anchor="middle" style="font:600 15px var(--f-mono);fill:var(--ink)">e = 0.50 m</text>`;
 return h}
AM.stepper('pidsteps',{steps:PS,draw:drawPid});
'''

LABJS = r'''
const $=id=>document.getElementById(id),M=1.2,G=9.81,DR=0.3,TAU=0.05,UMAX=2*M*G,DT=0.0025,T=10;
function rnd(s){return()=>{s=(s*16807)%2147483647;return s/2147483647}}
function gauss(r){let u=0,v=0;while(u===0)u=r();v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function sim(kp,ki,kd,nz,hz,aw,gust,hold){const n=Math.round(T/DT),cd=1/hz,every=Math.max(1,Math.round(cd/DT)),r=rnd(12345);let z=0,v=0,th=0,u=0,I=0,prev=null,dl=0;const zs=[],us=[];
 for(let k=0;k<n;k++){const t=k*DT;if(k%every===0){const e=2-(z+nz*gauss(r));let d=prev===null?0:(e-prev)/cd;if(nz>0){const a=cd/(0.05+cd);dl+=a*(d-dl);d=dl}prev=e;
   const c=kp*e+ki*(I+e*cd)+kd*d;if(!aw||(c>0&&c<UMAX))I+=e*cd;u=Math.min(UMAX,Math.max(0,kp*e+ki*I+kd*d))}
  th+=DT/TAU*(u-th);let f=th-M*G-DR*M*v;if(gust&&t>=6&&t<6.5)f-=5;if(hold&&t<3)f-=30;v+=f/M*DT;z+=v*DT;if(z<0){z=0;v=Math.max(v,0)}if(k%10===0){zs.push(z);us.push(u)}}
 return{zs,us}}
function draw(){const kp=+$('pkp').value,ki=+$('pki').value,kd=+$('pkd').value,nz=+$('pnz').value,hz=+$('phz').value;
 $('pkpo').textContent=kp;$('pkio').textContent=ki;$('pkdo').textContent=kd;$('pnzo').textContent=nz.toFixed(2)+' m';
 const {zs,us}=sim(kp,ki,kd,nz,hz,$('paw').checked,$('pgu').checked,$('pho').checked),N=zs.length,X=i=>40+i/(N-1)*390,Y=z=>220-z*45,YU=u=>220-u/UMAX*180;let h='';
 for(let z=0;z<=4;z++)h+=`<line x1="40" y1="${Y(z)}" x2="430" y2="${Y(z)}" style="stroke:var(--line)"/><text x="34" y="${Y(z)+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${z} m</text>`;
 for(let s=0;s<=10;s+=2)h+=`<text x="${X(s/10*(N-1))}" y="238" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${s} s</text>`;
 h+=`<line x1="40" y1="${Y(2)}" x2="430" y2="${Y(2)}" style="stroke:var(--ok);stroke-dasharray:5 4"/>`;
 h+=`<polyline points="${us.map((u,i)=>X(i)+','+YU(u)).join(' ')}" style="fill:none;stroke:var(--mute);stroke-width:1;opacity:.6"/>`;
 h+=`<polyline points="${zs.map((z,i)=>X(i)+','+Y(Math.min(z,4.4))).join(' ')}" style="fill:none;stroke:var(--acc);stroke-width:2.5"/>`;
 $('pplot').innerHTML=h;const mx=Math.max(...zs),last=zs.slice(-Math.round(N/5)),ss=last.reduce((a,b)=>a+b,0)/last.length-2;let st=null;for(let i=N-1;i>=0;i--)if(Math.abs(zs[i]-2)>0.05){st=i<N-1?(i+1)*10*DT:null;break}
 $('pres').innerHTML=`<div><span>Highest point</span><b class="num">${mx.toFixed(2)} m</b></div><div><span>Inside 5 cm after</span><b class="num">${st===null?'never in 10 s':st.toFixed(2)+' s'}</b></div><div><span>Error over the last 2 s</span><b class="num">${ss.toFixed(3).replace('-','−')} m</b></div>`}
['pkp','pki','pkd','pnz','phz','paw','pgu','pho'].forEach(i=>$(i).oninput=draw);draw();
'''

LESSON = dict(
    num=46, slug="46-pid", stage=8, stage_name="Robotics and control", concept="pid",
    title="Feedback control and PID", short="Feedback control and PID",
    lede="Hold a drone at 2 metres with a loop that measures its height and corrects the thrust, hundreds of times a second. You will see why pushing in proportion to the error is not enough, add memory and a brake, work one PID step by hand, and meet the four troubles a real drone brings.",
    minutes=50, needs="needs Lesson 45",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-46-pid.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: the drone’s height as a simulation, P, PI and PID controllers, noise, windup, feedforward and the loop rate, each measured.",
    keyterms=[("feedback-loop", "feedback loop"), ("setpoint", "setpoint"), ("pid-controller", "PID controller"), ("steady-state-error", "steady-state error"), ("integral-windup", "integral windup"), ("feedforward", "feedforward")],
    prev=("Lesson 45 · Frames and kinematics", "Where things are, and how arms reach.", "../45-frames-kinematics/"),
    next=("Lesson 47 · The Kalman filter", "Turning noisy sensors into one good estimate.", "../47-kalman/"),
    next_text="Every loop here trusted its height sensor. Real sensors are noisy and drift. Lesson 47 combines a noisy barometer with an accelerometer into one estimate that is better than either: the Kalman filter.",
    read='Åström and Murray, <a href="https://www.cds.caltech.edu/~murray/amwiki/Main_Page.html"><i>Feedback Systems</i></a> (first edition, free online), chapter 10, PID Control. Chapters 6 and 7 (state and output feedback) come back after Lesson 47. See the <a href="../../sources/#src-fbs">sources page</a>.',
)

CHEAT = dict(
    lede="Feedback, the three PID terms, and the fixes a real drone needs. Prints on one sheet.",
    key_aria="the command is K p times the error plus K i times the integral of the error plus K d times the rate of change of the error",
    key=[(None, "u = K<sub>p</sub> e + K<sub>i</sub> ∫e dt + K<sub>d</sub> de/dt", "PID", "10, 6, 6: 1.7% overshoot, 2.4 s"), ("P alone", "e<sub>left</sub> = weight ÷ K<sub>p</sub>", "Droop", "11.77 ÷ 10 ≈ 1.2 m")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#feedback-loop">feedback loop</a> measures, compares with the <a href="../../../glossary/#setpoint">setpoint</a> and corrects, over and over. In a <a href="../../../glossary/#pid-controller">PID controller</a> P reacts to where you are, I to where you have been (removing the <a href="../../../glossary/#steady-state-error">steady-state error</a>), D to where you are heading (braking the <a href="../../../glossary/#overshoot">overshoot</a>).</p>'),
     dict(h="Our drone, 2 m", body='<table><tr><td>P 10</td><td class="eq">swings, ground to 1.7 m</td></tr><tr><td>P 40</td><td class="eq">75% over, swings</td></tr><tr><td>PI 10, 6</td><td class="eq">97% over</td></tr><tr><td>PID 10, 6, 6</td><td class="eq">1.7%, 2.4 s</td></tr></table>'),
     dict(h="Real troubles and fixes", body='<table><tr><td>noise</td><td>smooth D</td></tr><tr><td>windup</td><td>stop I at limits: 2.08 m not 4.40</td></tr><tr><td>unknown weight</td><td>keep I</td></tr><tr><td>slow loop</td><td>fails at 4–5 Hz here</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Gains from simulation are a first guess.</li><li>Tune on a tether, small steps.</li><li>Fast loops inside slow ones.</li><li>A late loop acts like a slow loop.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>e = setpoint - height\nI += e * dt                                    # skip while the motors are at a limit\nd = (e - prev) / dt; prev = e\nthrust = min(max(kp * e + ki * I + kd * d, 0), thrust_max)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy, so all of it runs in the browser lab.")

C1 = '''import numpy as np, time

M, GRAV, DRAG, TAU = 1.2, 9.81, 0.3, 0.05        # mass (kg), gravity, air drag (per second), motor lag (s)
UMAX, DT = 2 * M * GRAV, 0.0025                  # most thrust the motors give (N), simulation step (s)

def fly(controller, T=10.0, target=2.0, mass=M, ctrl_dt=DT, noise=0.0, push=None, seed=0):
    """Simulate the drone's height. controller(error, ctrl_dt) returns the thrust command in newtons.
    push(t) adds an outside force (a gust, a hand holding it down). Returns heights and commands."""
    rng = np.random.default_rng(seed); n = int(T / DT); every = max(1, round(ctrl_dt / DT))
    z = v = thrust = u = 0.0; zs = np.zeros(n); us = np.zeros(n)
    for k in range(n):
        if k % every == 0:
            u = float(np.clip(controller(target - (z + noise * rng.standard_normal()), ctrl_dt), 0, UMAX))
        thrust += DT / TAU * (u - thrust)                         # motors catch up with the command
        f = thrust - mass * GRAV - DRAG * mass * v + (push(k * DT) if push else 0.0)
        v += f / mass * DT; z += v * DT
        if z < 0: z, v = 0.0, max(v, 0.0)                         # the ground
        zs[k], us[k] = z, u
    return zs, us

def report(name, zs, target=2.0):
    t = np.arange(len(zs)) * DT; out = np.where(np.abs(zs - target) > 0.05)[0]
    settle = "never" if len(out) and out[-1] == len(zs) - 1 else f"{t[out[-1]] + DT:.2f} s" if len(out) else "0 s"
    print(f"{name:<22} highest {zs.max():5.2f} m   inside 5 cm after {settle:>7}   error at the end {zs[-int(2/DT):].mean() - target:+.3f} m")

print("hover thrust:", round(M * GRAV, 2), "N")'''

C2 = '''def P(kp):
    return lambda e, dt: kp * e

for kp in (10, 40):
    zs = fly(P(kp))[0]; last = zs[-int(2 / DT):]
    report(f"P, Kp {kp}", zs)
    print(f"   last 2 s: between {last.min():.2f} and {last.max():.2f} m (never goes still)")
print("predicted droop for Kp 10:", round(M * GRAV / 10, 3), "m")
zs = fly(P(7), T=200)[0]                                     # low gain: the swing dies out, slowly
print(f"Kp 7 after 200 s: {zs[-1]:.2f} m high, {2 - zs[-1]:.2f} m short; predicted {M * GRAV / 7:.2f} m short")'''

C3 = '''def PID(kp, ki, kd, anti_windup=True, smooth=None, feedforward=0.0):
    state = dict(I=0.0, prev=None, d=0.0)
    def step(e, dt):
        d = 0.0 if state["prev"] is None else (e - state["prev"]) / dt
        if smooth:                                                  # smooth the derivative over `smooth` seconds
            a = dt / (smooth + dt); state["d"] += a * (d - state["d"]); d = state["d"]
        state["prev"] = e
        trial = kp * e + ki * (state["I"] + e * dt) + kd * d + feedforward
        if not anti_windup or 0 < trial < UMAX:                     # stop adding while the motors are at a limit
            state["I"] += e * dt
        return kp * e + ki * state["I"] + kd * d + feedforward
    return step

report("PI 10, 6", fly(PID(10, 6, 0))[0])
report("PID 10, 6, 6", fly(PID(10, 6, 6))[0])'''

C4 = '''report("noise, raw D", fly(PID(10, 6, 6), noise=0.05)[0])
report("noise, smoothed D", fly(PID(10, 6, 6, smooth=0.05), noise=0.05)[0])
hold = lambda t: -30.0 if t < 3 else 0.0
for aw in (True, False):
    zs, _ = fly(PID(10, 6, 6, anti_windup=aw), T=12, push=hold)
    print(f"held down 3 s, anti-windup {aw!s:>5}: highest point {zs.max():.2f} m")
gust = lambda t: -5.0 if 6 <= t < 6.5 else 0.0
zs, _ = fly(PID(10, 6, 6), T=12, push=gust)
print(f"gust: dips {2 - zs[int(6 / DT):].min():.3f} m")
ff = M * GRAV
report("feedforward + PD", fly(PID(10, 0, 6, feedforward=ff))[0])
report("same, 10% heavier", fly(PID(10, 0, 6, feedforward=ff), mass=1.32)[0])
report("PID, 10% heavier", fly(PID(10, 6, 6), mass=1.32)[0])'''

C5 = '''for hz in (400, 50, 10, 7, 5, 4):
    report(f"loop at {hz} Hz", fly(PID(10, 6, 6), ctrl_dt=1 / hz)[0])

step = PID(10, 6, 6); t = time.perf_counter()
for _ in range(100000): step(0.1, DT)
print(f"one PID step: {(time.perf_counter() - t) / 100000 * 1e6:.2f} microseconds")
t = time.perf_counter(); fly(PID(10, 6, 6)); print(f"a 10-second flight: {(time.perf_counter() - t) * 1000:.0f} ms")'''

NOTEBOOK = [
 ("md", "## 1. The drone's height, as a simulation\n\nForces, a motor lag, a ground. The controller is any function from the error to a thrust."),
 ("code", C1),
 ("md", "## 2. P alone: droop and wobble"),
 ("code", C2),
 ("md", "## 3. PI and PID"),
 ("code", C3),
 ("md", "## 4. Real troubles: noise, windup, gusts, an unknown weight"),
 ("code", C4),
 ("md", "## 5. Loop rate, and the edge corner"),
 ("code", C5),
 ("md", "## Try changing this\n\n- Find the smallest `kd` that keeps the overshoot under 5% with `kp = 20, ki = 8`.\n- Make the motors slower (`TAU = 0.15`) and run section 3 again. What happens to PID 10, 6, 6?\n- Add a steady side wind as `push = lambda t: -2.0` and compare PD with PID."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l46_yt.py"))

F = "../lessons/46-pid/"
TERMS = [
 dict(id="feedback-loop", name="Feedback loop", also="closed-loop control", defn="A control scheme that measures the output, compares it with the wanted value and uses the difference to change the input, again and again.",
      phys="Your drone measures its height hundreds of times a second and changes the thrust each time.", first=(F + "#why", "Lesson 46 · 1 Measure, compare, correct"), rel=["setpoint", "pid-controller"]),
 dict(id="setpoint", name="Setpoint", also="reference, target", defn="The value a controller is asked to hold, such as a height, a speed or a temperature.",
      phys="2 m for the hovering drone; 180 °C for an oven.", first=(F + "#why", "Lesson 46 · 1 Measure, compare, correct"), rel=["feedback-loop"]),
 dict(id="pid-controller", name="PID controller", also="three-term controller", defn="A controller whose command is a weighted sum of the error (P), its running total (I) and its rate of change (D).",
      phys="Gains 10, 6 and 6 lift the 1.2 kg drone to 2 m with 1.7% overshoot in 2.4 s.", first=(F + "#pid", "Lesson 46 · 3 I remembers, D looks ahead"), rel=["feedback-loop", "integral-windup", "steady-state-error"]),
 dict(id="steady-state-error", name="Steady-state error", also="offset, droop", defn="The error left once a controlled system has settled; a proportional controller alone leaves one whenever holding the output needs effort.",
      phys="P alone with gain 7 lets the drone settle 1.68 m short of 2 m (11.77 N ÷ 7); higher gains never settle.", first=(F + "#p", "Lesson 46 · 2 P: push in proportion"), rel=["pid-controller"]),
 dict(id="overshoot", name="Overshoot", also="percent overshoot", defn="How far a response goes past its setpoint before coming back, usually as a percentage of the step.",
      phys="PI without D overshoots by 97%; adding D brings it to 1.7%.", first=(F + "#pid", "Lesson 46 · 3 I remembers, D looks ahead"), rel=["settling-time"]),
 dict(id="settling-time", name="Settling time", also="time to settle", defn="The time after which the response stays within a chosen band around the setpoint.",
      phys="The drone stays within 5 cm of 2 m after 2.4 s with PID 10, 6, 6.", first=(F + "#pid", "Lesson 46 · 3 I remembers, D looks ahead"), rel=["overshoot"]),
 dict(id="integral-windup", name="Integral windup", also="anti-windup, reset windup", defn="The build-up of the integral term while the actuator is at its limit and cannot act on the error, which causes a large overshoot later; anti-windup stops the build-up.",
      phys="Held down for 3 s, the drone shoots to 4.4 m without anti-windup and 2.08 m with it.", first=(F + "#real", "Lesson 46 · 5 What goes wrong"), rel=["pid-controller"]),
 dict(id="feedforward", name="Feedforward", also="open-loop term", defn="A part of the command computed from a model, ahead of any error, such as the thrust expected to hold the weight; feedback then corrects what the model gets wrong.",
      phys="Adding the expected 11.77 N hover thrust lets PD settle in 1.7 s, but a 10% heavier drone then hangs 12 cm short.", first=(F + "#real", "Lesson 46 · 5 What goes wrong"), rel=["feedback-loop", "pid-controller"]),
]
