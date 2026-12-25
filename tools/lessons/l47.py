"""Lesson 47 · State estimation and the Kalman filter.
Experiment (course machine, NumPy, /home/user/s8/l47/exp.py): a drone's height over 60 s (climb to 2 m, hold, climb to 5 m, hold, down to
1 m), simulated every 0.01 s. Sensors: an accelerometer at 100 Hz with noise 0.3 m/s^2 and a bias of 0.05 m/s^2; a barometer at 10 Hz
with noise 0.3 m. Barometer alone: RMS error 0.30 m. A 1-second moving average: 0.20 m, but up to 0.51 m behind during a climb.
Accelerometer alone, integrated twice: 2.2 m off after 10 s, 82 m after 60 s in our run (the bias alone gives 2.5 and 90 m by
half b t^2; the noise adds a spread of about 0.56 and 8.4 m over 200 runs). Kalman filter with height and speed: 0.17 m, but only 58.5%
of the time within its own two standard deviations, and it did better with a wrongly large process noise (q 3: 0.13 m), signs of a missing
cause. With the accelerometer bias as a third state: 0.10 m, 96% within two standard deviations, the bias estimated at 0.050 (true 0.05),
and q 0.3 (the true noise) is the best setting. Five noise seeds: 0.092 to 0.109 m. Barometer lost for 10 s: 3.74 m off for the two-state
filter, which claimed 0.77 m; 0.51 m for the three-state filter, which claimed 0.94 m. One filter step: 8.7 us with NumPy 2 x 2 arrays,
0.64 us written out in plain Python. Scalar worked example: estimate 10 (variance 4), reading 12 (variance 1): gain 0.8, new estimate 11.6,
variance 0.8. Reading: Labbe, Kalman and Bayesian Filters in Python (CC BY 4.0), chapters 1 to 8 (titles from the repository's notebooks)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l47_results.json")))
TU = R["tune"]; S3 = R["seeds3"]

def f(v, d=2): return f"{v:.{d}f}".replace("-", "−")

S = []
S.append(dict(id="why", toc="Noisy sensors", h2="Two bad sensors", body=f'''
  <p>Lesson 46’s controller trusted its height reading completely. Real drones measure height with two cheap sensors, and each is bad in its own way.</p>
  <ul>
   <li>A <b>barometer</b> reads air pressure, which falls as you climb. It never drifts, but every reading jumps around: in our simulated drone, by {f(R["baro_rms"])} m on average (RMS). Feed that straight to a PID and the motors twitch with every jump.</li>
   <li>An <b>accelerometer</b> measures acceleration very smoothly, a hundred times a second. Add it up once and you get speed, twice and you get height. But it carries a small constant error, a <a href="{G}sensor-bias">bias</a> of 0.05 m/s², and adding up turns a small error into a big one. The bias alone moves the height by ½ × 0.05 × t²: 2.5 m after 10 s, 90 m after a minute. The noise adds a drift of its own that can go either way (about ±0.6 m at 10 s and ±8 m at a minute); in our run the total came to {f(R["acc_only_err_10s"],1)} m after 10 s and {R["acc_only_err_60s"]:.0f} m after a minute.</li>
  </ul>
  <p>One is noisy but honest in the long run; the other is smooth but wanders. <a href="{G}sensor-fusion">Sensor fusion</a> combines them so that each covers the other’s weakness. You do it yourself on a dark road: you count your steps (smooth, drifting) and correct when you pass a lamp post you recognise (rare, but certain). The Kalman filter is the exact, optimal version of that habit.</p>
'''))

S.append(dict(id="average", toc="Why not average?", h2="Why not just average the barometer?", body=f'''
  <p>The first idea is to smooth the barometer: average the last second of readings. Measured, the average error falls from {f(R["baro_rms"])} m to {f(R["ma1s_rms"])} m. But averaging the past means always being half a second behind: while the drone climbs from 2 to 5 m, the average trails the true height by up to {f(R["ma1s_lag_climb"])} m. A controller fed that value would keep pushing after the drone had arrived.</p>
  <p>The barometer alone cannot know the drone is moving until the readings show it. The accelerometer knows at once. The trick is to let the accelerometer predict, and the barometer correct.</p>
'''))

S.append(dict(id="combine", toc="Combining two guesses", h2="Combining two uncertain numbers", body=f'''
  <p>Everything rests on one small calculation. Describe each piece of knowledge by a best guess and a spread: a <a href="{G}normal-distribution">Gaussian</a> with a mean and a variance (Lesson 5). Small variance means confident.</p>
  <p>Worked example. Your current estimate of the height is 10 m, with variance 4 (spread ±2 m). A new barometer reading says 12 m, with variance 1 (±1 m). Which to believe? Both, weighted by how much you trust them. The weight given to the reading is the <a href="{G}kalman-gain">Kalman gain</a>:</p>
  <p class="eq">K = P ÷ (P + R) = 4 ÷ (4 + 1) = {f(R["hand"]["K"],1)}</p>
  <p class="eq">new estimate = 10 + 0.8 × (12 − 10) = {f(R["hand"]["x"],1)} m,  new variance = (1 − 0.8) × 4 = {f(R["hand"]["P"],1)}</p>
  <p>Three things to notice. The answer lies between the two, nearer the one you trust more. The new variance, 0.8, is smaller than <i>both</i> 4 and 1: two uncertain sources together beat either alone. And K says it all: K near 1 means “trust the sensor”, K near 0 means “trust what I already had”.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("kfsteps", "Worked example: one cycle of the filter",
    "The filter keeps a best guess and a spread. Each cycle it predicts with the accelerometer, then corrects with the barometer. Press Play, or use Back and Next.",
    "Step-through of a Kalman filter cycle: a bell curve for the estimate widens when it predicts and narrows when a reading arrives", viewbox="0 0 420 280")

S.append(dict(id="loop", toc="Predict, then correct", h2="The loop: predict, then correct", body=f'''
  <p>The <a href="{G}kalman-filter">Kalman filter</a> repeats two steps.</p>
  <ul>
   <li><b>Predict</b> (every accelerometer reading, 100 times a second): move the estimate forward with the physics you know. Height grows by speed × time, speed by acceleration × time. The spread grows too, by the <a href="{G}process-noise">process noise</a> Q: you are less sure after guessing forward.</li>
   <li><b>Correct</b> (every barometer reading, 10 times a second): combine the prediction with the reading exactly as in the worked example, using the reading’s own spread, the <a href="{G}measurement-noise">measurement noise</a> R. The spread shrinks.</li>
  </ul>
  {STEPS}
  <p>For the drone the state is two numbers, height and vertical speed, so the spread becomes a 2 × 2 covariance matrix (Lesson 5) and the gain a column of two numbers. The barometer never measures speed, yet the filter corrects the speed too, because height and speed errors are linked: if the height keeps coming out too low, the speed must be too low. That link is in the off-diagonal entries of the matrix.</p>
  <p class="eq">predict: x ← F x + B a,  P ← F P Fᵀ + Q</p>
  <p class="eq">correct: K = P Hᵀ (H P Hᵀ + R)⁻¹,  x ← x + K (z − H x),  P ← (I − K H) P</p>
'''))

S.append(dict(id="results", toc="On our drone", h2="On our drone: when the model is missing something", body=f'''
  <p>Run on the 60-second flight, height errors (RMS, lower is better):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>method</th><th>error</th><th>catch</th></tr></thead><tbody>
   <tr><td>barometer alone</td><td class="num">{f(R["baro_rms"])} m</td><td>jumpy</td></tr>
   <tr><td>1 s moving average</td><td class="num">{f(R["ma1s_rms"])} m</td><td>up to {f(R["ma1s_lag_climb"])} m behind in a climb</td></tr>
   <tr><td>accelerometer alone</td><td class="num">{R["acc_only_err_60s"]:.0f} m off at the end</td><td>drifts away</td></tr>
   <tr><td>Kalman: height and speed</td><td class="num">{f(R["kf_rms"])} m</td><td>only {R["kf_in_2sd"]*100:.0f}% of the time inside its own ±2 spreads (should be about 95%)</td></tr>
   <tr><td>Kalman: height, speed and bias</td><td class="num"><b>{f(R["kf3_rms"])} m</b></td><td>{R["kf3_in_2sd"]*100:.0f}% inside ±2 spreads; bias found: {f(R["kf3_bias_end"],3)} (true 0.05)</td></tr>
  </tbody></table></div>
  <p>The two-state filter already halves the barometer’s error, but it is <b>overconfident</b>: it says “±9 cm” while the truth is outside twice that 40% of the time. The reason is that its model does not know about the accelerometer’s bias, so every prediction leans the same way and the corrections keep fighting it. Add the bias as a third number to estimate, and the filter works out the bias itself (0.050, against a true 0.05 it was never told), the error falls to {f(R["kf3_rms"])} m, three times better than the barometer, and its spread becomes honest. Over five different noise seeds the error stayed between {f(min(s["kf3"] for s in S3),3)} and {f(max(s["kf3"] for s in S3),3)} m.</p>
  <p>That is the most useful habit this lesson can give you: <b>check whether the filter’s claimed spread matches its real errors</b>. When it does not, the model is missing something.</p>
'''))

S.append(dict(id="tune", toc="Q, R and lost signal", h2="Tuning Q and R, and losing a sensor", body=f'''
  <p>Q and R say how much to trust the physics and the sensor. Set them wrong and the filter goes wrong in a way you can predict (two-state filter, errors in metres):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>setting</th><th>error</th><th>what it does</th></tr></thead><tbody>
   <tr><td>Q ten times too small (0.03)</td><td class="num">{f(TU["0.03"])} m</td><td>trusts its drifting prediction; ignores the barometer</td></tr>
   <tr><td>Q right (0.3)</td><td class="num">{f(TU["0.3"])} m</td><td></td></tr>
   <tr><td>R ten times too large (3)</td><td class="num">{f(TU["r3.0"])} m</td><td>the same mistake from the other side: distrusts the sensor</td></tr>
   <tr><td>R ten times too small (0.03)</td><td class="num">{f(TU["r0.03"])} m</td><td>follows the barometer more closely</td></tr>
  </tbody></table></div>
  <p>The last row looks better than the “right” setting, and so did a Q ten times too large ({f(TU["3.0"])} m). That is the overconfident two-state filter again: inflating the noise is a crude way of telling it its model is incomplete. With the bias in the model, the true Q of 0.3 is the best setting (errors {f(R["tune3"]["0.1"],3)}, {f(R["tune3"]["0.3"],3)} and {f(R["tune3"]["1.0"],3)} m for Q 0.1, 0.3 and 1.0). Fix the model before you tune.</p>
  <p><b>Losing a sensor.</b> Cover the barometer for 10 seconds and the filter keeps predicting from the accelerometer alone. The two-state filter ends {f(R["drop_err_end"],1)} m off while claiming ±{f(R["drop_sd_end"])} m; the three-state filter, having learned the bias, is {f(R["drop_err_end_bias"])} m off and claims ±{f(R["drop_sd_end_bias"])} m, an honest spread a controller can act on (for example, by slowing down).</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Filter lab", h2="Try it: fuse the sensors yourself", body='''
  <p>The same 60-second flight, simulated in your browser. Grey dots are barometer readings, the green line the truth, the blue line the filter.</p>
  <div class="ctl"><label for="ksb">Barometer noise</label><input type="range" id="ksb" min="0.05" max="1" step="0.05" value="0.3"><output id="ksbo" class="num">0.30 m</output></div>
  <div class="ctl"><label for="kq">Process noise Q</label><input type="range" id="kq" min="-2" max="1" step="0.1" value="-0.5"><output id="kqo" class="num">0.32</output></div>
  <div class="ctl"><label for="kr">Measurement noise R</label><input type="range" id="kr" min="-2" max="1" step="0.1" value="-0.5"><output id="kro" class="num">0.32</output></div>
  <div class="ctl"><label><input type="checkbox" id="kbias" checked> estimate the accelerometer bias</label> <label><input type="checkbox" id="kdrop"> barometer lost from 30 to 40 s</label></div>
  <svg id="kplot" viewBox="0 0 440 260" width="440" role="img" aria-label="True height, barometer readings and the filter's estimate over sixty seconds"></svg>
  <div class="res" id="kres" aria-live="polite"></div>
  <ol class="try">
   <li>Untick the bias. How does the error change, and how often is the truth inside the filter’s ±2 spreads?</li>
   <li>Set Q as small as it goes. Why does the blue line drift away from the dots?</li>
   <li>Tick “barometer lost”. Watch the shaded spread widen while the filter coasts on the accelerometer.</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: small matrices, written out", body=f'''
  <ul>
   <li><b>Small arrays are slow in NumPy.</b> One predict-and-correct step with 2 × 2 NumPy arrays took {f(R["step_numpy_us"],1)} µs on the course machine (an Intel Xeon at 2.10 GHz); the same step written out as plain Python numbers took {f(R["step_plain_us"],1)} µs, twenty times faster. Each NumPy call has a fixed cost that tiny matrices never pay back. Flight controllers write their filters out in C for the same reason.</li>
   <li><b>At 100 Hz</b> the written-out step uses about {R["step_plain_us"]*100:.0f} µs of every second. A small board will be slower but nowhere near its limit; the real costs are bigger states (position, speed, attitude, sensor biases: two dozen numbers) and many sensors.</li>
   <li><b>Keep the covariance healthy.</b> Rounding can make P lose its symmetry or go slightly negative over long flights; real filters use a symmetric update form and clamp the variances, the same lesson as the drifting rotation matrix of Lesson 45.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where state estimation is used", body='''
  <ul>
   <li><b>Drones and phones:</b> GPS (accurate but slow and sometimes lost), accelerometers and gyroscopes (fast but drifting), a magnetometer and a barometer, fused into position and attitude. Curved models, such as anything with rotations, use the <a href="../../glossary/#extended-kalman-filter">extended Kalman filter</a>, which straightens the model a little at each step.</li>
   <li><b>Navigation:</b> ships and aircraft keep estimating where they are between fixes; the Apollo guidance computer used a Kalman filter.</li>
   <li><b>Tracking:</b> following a car or a person across video frames (detections like Lesson 25’s are linked across frames with one small Kalman filter per object), or a vehicle on a radar screen.</li>
   <li><b>Anything slowly changing:</b> a battery’s state of charge from voltage and current, a patient’s heart rate from a noisy sensor.</li>
  </ul>
  <p>Two cautions. A Kalman filter is optimal only for the model you give it: wrong physics or a missing bias makes it confident and wrong, as the table showed. And a sensor that fails badly (a barometer in the downwash of the propellers, a GPS jumping 50 m) must be caught before it reaches the filter: real systems reject readings that fall far outside the predicted spread.</p>
'''))

ROUTE = [("The idea", "Sections 1–3 · two bad sensors, why averaging lags, combining two guesses", ["why", "average", "combine"]),
         ("The filter", "Sections 4–6 · predict and correct, our drone, tuning and lost signal", ["loop", "results", "tune"]),
         ("Try and size it", "Sections 7–9, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Your estimate is 10 m (variance 4), a reading says 12 m (variance 1). What is the Kalman gain?", ["0.2", "0.8", "0.25", "4"], 1, "K = 4 ÷ (4 + 1).",
   ["That is the weight on the old estimate.", None, "That is 1 ÷ 4.", "That is the old variance."]],
  ["After combining the two, the variance is 0.8. Why is it smaller than both 4 and 1?", ["Because the code divides by a mistake and the real spread is larger", "Two independent pieces of evidence beat either alone", "Because the reading was larger", "It is the average of 4 and 1 with a weight"], 1, "Combining information always narrows the spread.",
   ["It is the correct result.", None, "The size of the reading does not matter.", "A weighted average would sit between 1 and 4."]],
 ],
 "q2": [
  ["The two-state filter is inside its ±2 spreads only 58% of the time. What does that tell you?", ["The filter is working well and needs no change", "Its model misses something: the sensor bias", "The barometer is broken", "The drone is too heavy"], 1, "Adding the bias as a state brought it to 96%.",
   ["About 95% would be right.", None, "The barometer behaves as simulated.", "Weight is not in this filter."]],
  ["The barometer is lost for 10 s. What does a good filter do?", ["Freezes the last height it had until the readings come back", "Keeps predicting from the accelerometer; its spread grows", "Stops the drone at once", "Switches to the moving average"], 1, "The three-state filter was 0.51 m off and said ±0.94 m.",
   ["The drone keeps moving.", None, "It can keep going with a wider spread.", "There are no readings to average."]],
 ],
 "final": [
  ["What is sensor fusion?", ["Soldering two sensors onto one circuit board", "Combining sensors so each covers the other’s gaps", "Averaging the last second of one sensor", "Replacing a noisy sensor with a better one"], 1, "Smooth but drifting plus noisy but honest.",
   ["That is hardware.", None, "That lags.", "That is buying, not fusing."]],
  ["Why does a 1-second moving average of the barometer cause trouble in a climb?", ["It adds new noise of its own to every reading", "It lags: up to 0.51 m behind the true height", "It uses too much memory", "It needs the accelerometer"], 1, "Averaging the past means being behind the present.",
   ["It removes noise.", None, "It is tiny.", "It uses only the barometer."]],
  ["Integrating a slightly biased accelerometer twice gives what after a minute?", ["A height within a few centimetres of the true height", "About 90 m off: small errors grow when added up", "Exactly the barometer reading", "Zero, because the noise cancels out"], 1, "Bias × time² grows fast.",
   ["It drifts badly.", None, "They are separate sensors.", "It grows, it does not vanish."]],
  ["In the predict step, what happens to the spread P?", ["It always shrinks, because the physics is known exactly", "It grows by Q: guessing forward makes you less sure", "It is set to R", "It stays the same"], 1, "Only a reading shrinks it.",
   ["The physics is not exact.", None, "R belongs to the correction.", "Q is added."]],
  ["The barometer never measures speed. How does the filter correct the speed?", ["It cannot; the speed is only ever predicted from the motor commands", "Through the link between height and speed errors in the covariance", "By differentiating the barometer", "It asks the accelerometer"], 1, "Off-diagonal entries carry the link.",
   ["It does correct it.", None, "That would be noisy.", "The accelerometer predicts; it does not correct."]],
  ["Set Q ten times too small. What goes wrong?", ["The filter becomes far too jumpy and follows every reading", "It trusts its drifting guess and ignores the barometer", "Nothing", "It crashes"], 1, "Too little process noise means too much trust in the model.",
   ["That would be Q too large or R too small.", None, "Error rose from 0.17 to 1.36 m.", "It runs; it is just wrong."]],
  ["Adding the accelerometer bias as a third state did what?", ["It made no difference to the error or to the spread", "Error 0.10 m, an honest spread, the bias found", "It doubled the error", "It needed a third sensor"], 1, "The filter estimated a quantity no sensor measures.",
   ["It changed both.", None, "It cut it.", "Same two sensors."]],
  ["Why write a 2-state filter out as plain numbers instead of NumPy arrays on a small board?", ["Plain numbers are more accurate than NumPy arrays", "Tiny arrays pay NumPy’s fixed cost on every call", "NumPy cannot do matrices", "To save disk space"], 1, "Call overhead dominates tiny matrices.",
   ["Same accuracy.", None, "It can.", "It is about speed."]],
 ],
}

TR = json.dumps(R["trace"]); TB = json.dumps(R["trace_baro"])
STEPSJS = r'''
const KS=[['Start','The estimate: 10 m, spread ±2 m (variance 4).','x = 10, P = 4'],
 ['Predict','The accelerometer says the drone rose 0.5 m since. Move the guess; the spread grows by Q.','x = 10.5, P = 4 + 0.5 = 4.5'],
 ['A reading','The barometer says 12 m, spread ±1 m (variance 1).','z = 12, R = 1'],
 ['Gain','How much to trust the reading.','K = 4.5 ÷ (4.5 + 1) = 0.82'],
 ['Correct','Move towards the reading by K; the spread shrinks below both.','x = 10.5 + 0.82 × 1.5 = 11.73, P = 0.18 × 4.5 = 0.82']];
function bell(m,v,c,op){const s=Math.sqrt(v);let p='';for(let x=5;x<=16;x+=0.1){const y=Math.exp(-0.5*((x-m)/s)**2)/(s*Math.sqrt(2*Math.PI));p+=`${30+(x-5)*35},${230-y*380} `}return `<polyline points="${p}" style="fill:none;stroke:${c};stroke-width:3;opacity:${op}"/>`}
function drawKf(st){let h=`<line x1="30" y1="230" x2="415" y2="230" style="stroke:var(--line2)"/>`;for(let x=6;x<=16;x+=2)h+=`<text x="${30+(x-5)*35}" y="248" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${x} m</text>`;
 if(st===0)h+=bell(10,4,'var(--acc)',1);
 if(st>=1&&st<4)h+=bell(10,4,'var(--acc)',0.2)+bell(10.5,4.5,'var(--acc)',1);
 if(st>=2)h+=bell(12,1,'var(--mute)',st>=4?0.4:1);
 if(st===3)h+=`<text x="210" y="40" text-anchor="middle" style="font:600 15px var(--f-mono);fill:var(--ink)">K = 0.82</text>`;
 if(st>=4)h+=bell(10.5,4.5,'var(--acc)',0.2)+bell(11.73,0.82,'var(--ok)',1)+`<text x="${30+6.73*35}" y="40" text-anchor="middle" style="font:600 13px var(--f-body);fill:var(--ok)">new estimate</text>`;
 return h}
AM.stepper('kfsteps',{steps:KS,draw:drawKf});
'''

LABJS = r'''
const $=id=>document.getElementById(id),DT=0.01,N=6000;
function rnd(s){return()=>{s=(s*16807)%2147483647;return s/2147483647}}
function gauss(r){let u=0;while(u===0)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())}
const ramp=(t,t0,t1,a,b)=>{const s=Math.min(1,Math.max(0,(t-t0)/(t1-t0)));return a+(b-a)*(3*s*s-2*s*s*s)};
const Z=[],A=[];for(let k=0;k<N;k++){const t=k*DT;Z.push(t<20?ramp(t,0,5,0,2):t<40?ramp(t,20,25,2,5):ramp(t,40,46,5,1))}
for(let k=0;k<N;k++){const a=k>0&&k<N-1?(Z[k+1]-2*Z[k]+Z[k-1])/(DT*DT):0;A.push(a)}
function run(){const sb=+$('ksb').value,q=10**+$('kq').value,r=10**+$('kr').value,useB=$('kbias').checked,drop=$('kdrop').checked;
 $('ksbo').textContent=sb.toFixed(2)+' m';$('kqo').textContent=q.toFixed(2);$('kro').textContent=r.toFixed(2);
 const g=rnd(777);let x=[0,0,0],P=[[1,0,0],[0,1,0],[0,0,useB?0.1:0]];const est=[],sd=[],bar=[];let se=0,inside=0;
 const n=useB?3:2,b1=0.5*DT*DT,b2=DT;
 for(let k=0;k<N;k++){const t=k*DT,acc=A[k]+0.05+0.3*gauss(g);
  // predict: F=[[1,DT,-b1],[0,1,-DT],[0,0,1]] (bias column only if useB)
  const F=[[1,DT,useB?-b1:0],[0,1,useB?-DT:0],[0,0,1]],B=[b1,b2,0];
  x=[F[0][0]*x[0]+F[0][1]*x[1]+F[0][2]*x[2]+B[0]*acc,F[1][1]*x[1]+F[1][2]*x[2]+B[1]*acc,x[2]];
  const FP=F.map(row=>[0,1,2].map(j=>row[0]*P[0][j]+row[1]*P[1][j]+row[2]*P[2][j]));
  P=FP.map(row=>[0,1,2].map(j=>row[0]*F[j][0]+row[1]*F[j][1]+row[2]*F[j][2]));
  for(let i=0;i<3;i++)for(let j=0;j<3;j++)P[i][j]+=q*q*B[i]*B[j];if(useB)P[2][2]+=1e-8;
  const bt=k%10===0?Z[k]+sb*gauss(g):NaN;
  if(!isNaN(bt)&&!(drop&&t>=30&&t<40)){bar.push([t,bt]);const S=P[0][0]+r*r,K=[P[0][0]/S,P[1][0]/S,P[2][0]/S],y=bt-x[0];x=x.map((v,i)=>v+K[i]*y);const row0=P[0].slice();P=P.map((rw,i)=>rw.map((v,j)=>v-K[i]*row0[j]))}
  if(!useB){x[2]=0}
  const s=Math.sqrt(Math.max(P[0][0],0));est.push(x[0]);sd.push(s);se+=(x[0]-Z[k])**2;if(Math.abs(x[0]-Z[k])<2*s)inside++}
 const X=k=>40+k/(N-1)*390,Y=z=>225-z*36;let h='';
 for(let z=0;z<=6;z++)h+=`<line x1="40" y1="${Y(z)}" x2="430" y2="${Y(z)}" style="stroke:var(--line)"/><text x="34" y="${Y(z)+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${z}</text>`;
 for(let s=0;s<=60;s+=10)h+=`<text x="${X(s/DT)}" y="243" text-anchor="middle" style="font:11px var(--f-mono);fill:var(--mute)">${s} s</text>`;
 let up='',dn='';for(let k=0;k<N;k+=20){up+=`${X(k)},${Y(est[k]+2*sd[k])} `;dn=`${X(k)},${Y(est[k]-2*sd[k])} `+dn}
 h+=`<polygon points="${up}${dn}" style="fill:var(--acc);opacity:.15"/>`;
 bar.forEach(([t,b],i)=>{if(i%2===0)h+=`<circle cx="${X(t/DT)}" cy="${Y(b)}" r="1.6" style="fill:var(--mute);opacity:.6"/>`});
 h+=`<polyline points="${Z.filter((_,k)=>k%20===0).map((z,i)=>X(i*20)+','+Y(z)).join(' ')}" style="fill:none;stroke:var(--ok);stroke-width:2"/>`;
 h+=`<polyline points="${est.filter((_,k)=>k%20===0).map((z,i)=>X(i*20)+','+Y(z)).join(' ')}" style="fill:none;stroke:var(--acc);stroke-width:2"/>`;
 $('kplot').innerHTML=h;
 $('kres').innerHTML=`<div><span>Filter error (RMS)</span><b class="num">${Math.sqrt(se/N).toFixed(3)} m</b></div><div><span>Truth inside ±2 spreads</span><b class="num">${(inside/N*100).toFixed(0)}%</b></div><div><span>Bias estimate at the end</span><b class="num">${useB?x[2].toFixed(3):'not estimated'}</b></div>`}
['ksb','kq','kr','kbias','kdrop'].forEach(i=>$(i).oninput=run);run();
'''

LESSON = dict(
    num=47, slug="47-kalman", stage=8, stage_name="Robotics and control", concept="estimation",
    title="State estimation and the Kalman filter", short="The Kalman filter",
    lede="A barometer that jumps and an accelerometer that drifts: fuse them into one height you can fly by. You will combine two uncertain numbers by hand, run the predict-and-correct loop, find out what a filter does when its model is missing something, and lose a sensor in mid-flight.",
    minutes=55, needs="needs Lessons 13 and 45",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-47-kalman.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: the flight and its two sensors, the moving average and the drifting accelerometer, a scalar Kalman update, the two-state and three-state filters, tuning, a lost barometer and the timing.",
    keyterms=[("sensor-fusion", "sensor fusion"), ("kalman-filter", "Kalman filter"), ("kalman-gain", "Kalman gain"), ("process-noise", "process noise"), ("measurement-noise", "measurement noise"), ("sensor-bias", "sensor bias")],
    prev=("Lesson 46 · Feedback control and PID", "Holding a height with a loop.", "../46-pid/"),
    next=("Lesson 48 · Motion planning", "Grids, RRT and smooth paths around obstacles.", "../48-motion-planning/"),
    next_text="We can now hold a height on a good estimate. Lesson 48 decides where to go: planning a path around obstacles on a grid and in open space, and smoothing it into something a drone can fly.",
    read='Labbe, <a href="https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python"><i>Kalman and Bayesian Filters in Python</i></a> (free, CC BY 4.0, runnable notebooks), chapters 1 to 8: g-h filter, discrete Bayes, Gaussians, one-dimensional and multivariate Kalman filters, the maths, and designing filters. See the <a href="../../sources/#src-labbe">sources page</a>.',
)

CHEAT = dict(
    lede="Combining uncertain numbers, the predict-and-correct loop, and how to tell when a filter’s model is wrong. Prints on one sheet.",
    key_aria="the Kalman gain is the estimate's variance over the sum of the estimate's and the reading's variances; the new estimate moves towards the reading by the gain times the difference",
    key=[(None, "K = P ÷ (P + R)", "Gain", "4 ÷ (4 + 1) = 0.8"), ("Update", "x ← x + K (z − x),  P ← (1 − K) P", "Correct", "10 → 11.6, P 4 → 0.8")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#kalman-filter">Kalman filter</a> keeps a best guess and a spread. It <b>predicts</b> with the physics (spread grows by <a href="../../../glossary/#process-noise">Q</a>) and <b>corrects</b> with each reading (spread shrinks, weighted by the <a href="../../../glossary/#kalman-gain">gain</a> and <a href="../../../glossary/#measurement-noise">R</a>). Two uncertain sources together beat either alone.</p>'),
     dict(h="Our drone, 60 s", body='<table><tr><td>barometer</td><td class="eq">0.30 m</td></tr><tr><td>1 s average</td><td class="eq">0.20 m, lags 0.51</td></tr><tr><td>accelerometer</td><td class="eq">about 90 m off (½bt²)</td></tr><tr><td>KF height, speed</td><td class="eq">0.17 m, overconfident</td></tr><tr><td>KF + bias</td><td class="eq">0.10 m, honest</td></tr></table>'),
     dict(h="Tuning", body='<table><tr><td>Q too small</td><td>ignores sensor</td></tr><tr><td>R too large</td><td>same mistake</td></tr><tr><td>spread too narrow?</td><td>model missing something</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Check claimed spread against real errors.</li><li>Fix the model before tuning.</li><li>Reject wild readings first.</li><li>Tiny matrices: write them out.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>x = F @ x + B * accel;  P = F @ P @ F.T + Q          # predict\nS = P[0, 0] + r**2;  K = P[:, 0] / S                  # correct with the barometer\nx = x + K * (baro - x[0]);  P = P - np.outer(K, P[0])</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy, so all of it runs in the browser lab.")

C1 = '''import numpy as np, time

DT, T = 0.01, 60.0; n = int(T / DT); t = np.arange(n) * DT
def ramp(t0, t1, a, b):
    s = np.clip((t - t0) / (t1 - t0), 0, 1); return a + (b - a) * (3 * s**2 - 2 * s**3)
Z = np.where(t < 20, ramp(0, 5, 0, 2), np.where(t < 40, ramp(20, 25, 2, 5), ramp(40, 46, 5, 1)))   # true height
V = np.gradient(Z, DT); A = np.gradient(V, DT)                                                    # true speed, acceleration

def sensors(seed=0, acc_noise=0.3, bias=0.05, baro_noise=0.3, lost=None):
    rng = np.random.default_rng(seed)
    acc = A + bias + acc_noise * rng.standard_normal(n)                    # 100 Hz, with a constant bias
    baro = np.full(n, np.nan); idx = np.arange(0, n, 10)                   # 10 Hz
    baro[idx] = Z[idx] + baro_noise * rng.standard_normal(len(idx))
    if lost: baro[(t >= lost[0]) & (t < lost[1])] = np.nan
    return acc, baro

def rms(e): return float(np.sqrt(np.mean(e ** 2)))
acc, baro = sensors(); got = ~np.isnan(baro)
print(f"barometer alone: {rms(baro[got] - Z[got]):.3f} m")'''

C2 = '''held = baro.copy(); held[0] = 0.0
for k in range(1, n):
    if np.isnan(held[k]): held[k] = held[k - 1]
avg = np.convolve(held, np.ones(100) / 100)[:n]                           # last second of readings
print(f"1 s moving average: {rms(avg - Z):.3f} m, but up to {np.abs(avg - Z)[(t > 20) & (t < 26)].max():.2f} m behind in the climb")
v = np.cumsum(acc) * DT; z_acc = np.cumsum(v) * DT
print(f"accelerometer alone: {abs(z_acc[1000] - Z[1000]):.1f} m off after 10 s, {abs(z_acc[-1] - Z[-1]):.0f} m after 60 s")'''

C3 = '''def combine(x, P, z, R):
    K = P / (P + R)
    return x + K * (z - x), (1 - K) * P, K
print("estimate 10 (variance 4) with reading 12 (variance 1):", combine(10.0, 4.0, 12.0, 1.0))'''

C4 = '''def kalman(acc, baro, q=0.3, r=0.3, with_bias=False):
    if with_bias:
        F = np.array([[1, DT, -0.5 * DT * DT], [0, 1, -DT], [0, 0, 1]]); B = np.array([0.5 * DT * DT, DT, 0])
        x = np.zeros(3); P = np.diag([1.0, 1.0, 0.1]); Q = q**2 * np.outer(B, B) + np.diag([0, 0, 1e-8])
    else:
        F = np.array([[1, DT], [0, 1]]); B = np.array([0.5 * DT * DT, DT])
        x = np.zeros(2); P = np.eye(2); Q = q**2 * np.outer(B, B)
    est, spread, bias = np.zeros(n), np.zeros(n), 0.0
    for k in range(n):
        x = F @ x + B * acc[k]; P = F @ P @ F.T + Q                        # predict
        if not np.isnan(baro[k]):                                          # correct
            S = P[0, 0] + r * r; K = P[:, 0] / S
            x = x + K * (baro[k] - x[0]); P = P - np.outer(K, P[0])
        est[k], spread[k] = x[0], np.sqrt(P[0, 0])
    return est, spread, (x[2] if with_bias else None)

for wb in (False, True):
    est, sd, b = kalman(acc, baro, with_bias=wb)
    print(f"bias in the model {wb!s:>5}: error {rms(est - Z):.3f} m, truth inside 2 spreads {np.mean(np.abs(est - Z) < 2 * sd) * 100:.0f}% of the time" + (f", bias found {b:.4f}" if wb else ""))'''

C5 = '''for q in (0.03, 0.3, 3.0):
    print(f"two states, Q {q:<5}: {rms(kalman(acc, baro, q=q)[0] - Z):.3f} m    three states: {rms(kalman(acc, baro, q=q, with_bias=True)[0] - Z):.3f} m")
acc2, baro2 = sensors(lost=(30, 40)); k = int(39.99 / DT)
for wb in (False, True):
    est, sd, _ = kalman(acc2, baro2, with_bias=wb)
    print(f"barometer lost 10 s, bias in model {wb!s:>5}: {abs(est[k] - Z[k]):.2f} m off, claims +-{sd[k]:.2f} m")'''

C6 = '''def plain_step(z, v, p00, p01, p11, a, meas, q2=0.09, r2=0.09):
    z += v * DT + 0.5 * DT * DT * a; v += DT * a
    p00 += DT * (2 * p01 + DT * p11); p01 += DT * p11                    # (Q left out to keep it short)
    S = p00 + r2; k0, k1 = p00 / S, p01 / S; y = meas - z
    z += k0 * y; v += k1 * y; p11 -= k1 * p01; p01 -= k0 * p01; p00 -= k0 * p00
    return z, v, p00, p01, p11

st = (0.0, 0.0, 1.0, 0.0, 1.0); t0 = time.perf_counter()
for _ in range(100000): st = plain_step(*st, 0.1, 1.0)
plain = (time.perf_counter() - t0) / 100000
x = np.zeros(2); P = np.eye(2); F = np.array([[1, DT], [0, 1]]); B = np.array([0.5 * DT * DT, DT]); t0 = time.perf_counter()
for _ in range(20000):
    x = F @ x + B * 0.1; P = F @ P @ F.T; K = P[:, 0] / (P[0, 0] + 0.09); x = x + K * (1.0 - x[0]); P = P - np.outer(K, P[0])
print(f"one step: NumPy {(time.perf_counter() - t0) / 20000 * 1e6:.1f} us, plain Python {plain * 1e6:.2f} us")'''

NOTEBOOK = [
 ("md", "## 1. The flight and its two sensors"),
 ("code", C1),
 ("md", "## 2. Averaging lags; integrating drifts"),
 ("code", C2),
 ("md", "## 3. Combining two uncertain numbers"),
 ("code", C3),
 ("md", "## 4. The Kalman filter, with and without the bias"),
 ("code", C4),
 ("md", "## 5. Tuning, and a lost barometer"),
 ("code", C5),
 ("md", "## 6. Edge corner: tiny matrices, written out"),
 ("code", C6),
 ("md", "## Try changing this\n\n- Make the barometer twice as noisy (`baro_noise=0.6`). How much worse does the three-state filter get, compared with the barometer itself?\n- Give the accelerometer no bias (`bias=0`). Does the two-state filter become honest?\n- Reject barometer readings more than three spreads from the prediction. Add a fake 5 m spike at t = 15 s and compare."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l47_yt.py"))

F = "../lessons/47-kalman/"
TERMS = [
 dict(id="sensor-fusion", name="Sensor fusion", also="data fusion", defn="Combining readings from several sensors, with their different errors, into one estimate better than any of them alone.",
      phys="A drone fuses a jumpy barometer with a drifting accelerometer into a height good to about 10 cm.", first=(F + "#why", "Lesson 47 · 1 Two bad sensors"), rel=["kalman-filter", "sensor-bias"]),
 dict(id="sensor-bias", name="Sensor bias", also="offset", defn="A steady error that a sensor adds to every reading; small biases grow large when readings are added up over time.",
      phys="An accelerometer reading 0.05 m/s² too high puts a drone’s integrated height about 90 m off after a minute (½ × 0.05 × 60²).", first=(F + "#why", "Lesson 47 · 1 Two bad sensors"), rel=["sensor-fusion", "kalman-filter"]),
 dict(id="kalman-gain", name="Kalman gain", also="K", defn="The weight given to a new reading against the current estimate, worked out from their uncertainties: near 1 trusts the reading, near 0 trusts the estimate.",
      phys="An estimate with variance 4 and a reading with variance 1 give a gain of 0.8.", first=(F + "#combine", "Lesson 47 · 3 Combining two uncertain numbers"), rel=["kalman-filter", "measurement-noise"]),
 dict(id="kalman-filter", name="Kalman filter", also="linear quadratic estimator", defn="A method that keeps a best estimate and its uncertainty, predicting forward with a model and correcting with each measurement; it is optimal for linear models with Gaussian noise.",
      phys="With the accelerometer bias in its model it tracks the drone’s height to 0.10 m, three times better than the barometer.", first=(F + "#loop", "Lesson 47 · 4 Predict, then correct"), rel=["kalman-gain", "process-noise", "extended-kalman-filter"]),
 dict(id="process-noise", name="Process noise", also="Q", defn="How much uncertainty a Kalman filter adds at each prediction, for everything its model leaves out.",
      phys="Set ten times too small, the drone’s filter trusts its drifting prediction and its error rises from 0.17 to 1.36 m.", first=(F + "#loop", "Lesson 47 · 4 Predict, then correct"), rel=["measurement-noise", "kalman-filter"]),
 dict(id="measurement-noise", name="Measurement noise", also="R", defn="The uncertainty of each sensor reading, as a variance, which a Kalman filter uses to weigh the reading.",
      phys="The simulated barometer’s readings scatter by 0.3 m, so R is 0.3² = 0.09.", first=(F + "#loop", "Lesson 47 · 4 Predict, then correct"), rel=["process-noise", "kalman-gain"]),
 dict(id="extended-kalman-filter", name="Extended Kalman filter", also="EKF", defn="A Kalman filter for curved (non-linear) models, which straightens the model around the current estimate at each step.",
      phys="Estimating a drone’s attitude involves rotations, which are curved, so flight software uses this version.", first=(F + "#meaning", "Lesson 47 · 9 Where state estimation is used"), rel=["kalman-filter"]),
]
