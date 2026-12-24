"""Lesson 8 · Logistic regression. Every number recomputed in the notebook.
Data: ten motors, vibration 1.0-5.5 mm/s, failed within a month 0,0,0,1,0,1,0,1,1,1. Best fit w = 1.353, b = -4.399, boundary 3.25 mm/s."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="classify", toc="Yes or no", h2="Questions with a yes-or-no answer", body=f'''
  <p>A factory keeps ten motors. Each month a technician measures how much each one vibrates, in millimetres per second, and notes whether it failed within the next month:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:640px"><thead><tr><th>vibration (mm/s)</th><th>1.0</th><th>1.5</th><th>2.0</th><th>2.5</th><th>3.0</th><th>3.5</th><th>4.0</th><th>4.5</th><th>5.0</th><th>5.5</th></tr></thead><tbody>
   <tr><th>failed? (1 = yes)</th><td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>1</td><td>0</td><td>1</td><td>1</td><td>1</td></tr></tbody></table></div>
  <p>A new motor reads 3.8 mm/s. Should it be replaced? This is <a href="{G}classification">classification</a>: the answer is a category, here fail or not, rather than a number. Spam or not, fault or not, cat or dog are the same kind of question.</p>
  <p>Why not reuse Lesson 7 and fit a straight line to the 0s and 1s? A line keeps going: it would say a 9 mm/s motor fails with “probability” 1.6, and a 0.5 mm/s motor with −0.2. Neither makes sense. We want an answer that always stays between 0 and 1, so we can read it as a chance.</p>'''))

S.append(dict(id="sigmoid", toc="The sigmoid", h2="The sigmoid: squash any number into a chance", body=f'''
  <p>The fix is to compute a score as before, then squash it. The <a href="{G}sigmoid">sigmoid</a> function does the squashing:</p>
  <div class="eq">σ(z) = 1 ÷ (1 + e<sup>−z</sup>)</div>
  <p>It turns any number z into a number between 0 and 1. A big positive score becomes nearly 1, a big negative one nearly 0, and a score of 0 becomes exactly 0.5, the “cannot tell” point. Slide z and see:</p>
  <div class="lab2">
   <svg id="s1" class="fig2" viewBox="0 0 380 220" role="img" aria-label="The S-shaped sigmoid curve with the chosen score marked"></svg>
   <div>
    <div class="ctl"><label for="sz">Score z</label><input id="sz" type="range" min="-6" max="6" step="0.5" value="2"><output id="szo">2</output></div>
    <div class="res" id="sres" aria-live="polite"></div>
   </div>
  </div>
  <div class="scroll-x"><table class="wtab" style="max-width:520px"><thead><tr><th>z</th><th>−4</th><th>−2</th><th>0</th><th>1</th><th>2</th><th>4</th></tr></thead><tbody>
   <tr><th>σ(z)</th><td>0.018</td><td>0.119</td><td>0.5</td><td>0.731</td><td>0.881</td><td>0.982</td></tr></tbody></table></div>
  <p>Physical picture: a dimmer switch with soft ends. Turning the knob near the middle changes the light a lot; near the ends it barely changes, because it is already almost off or almost fully on.</p>'''))

S.append(dict(id="neuron", toc="One neuron", h2="Score, then squash: one artificial neuron", body=f'''
  <p>Put the two steps together. With one feature x the model is</p>
  <div class="eq">p = σ(w x + b)</div>
  <p>and with many features the score is a dot product, z = w·x + b, exactly the layer row from <a href="../02-matrices/#layer">Lesson 2</a>. A weighted sum passed through a squashing function is one artificial <a href="{G}neuron">neuron</a>. This model is called <a href="{G}logistic-regression">logistic regression</a>, an old name for a classifier.</p>
  <p>What do w and b mean? Turn p back into a score and you get the log of the <a href="{G}odds">odds</a>:</p>
  <div class="eq">z = ln( p ÷ (1 − p) )</div>
  <p>Odds of 3 to 1 means p = 0.75, z = ln 3 ≈ 1.1. So w is how much each extra mm/s of vibration raises the log-odds of failure. With w = 1.35, every extra 1 mm/s multiplies the odds of failure by e<sup>1.35</sup> ≈ 3.9.</p>'''))

STEP = stepper_html("lgsteps", "Worked example: one motor through the model",
    "A motor at 4 mm/s that did not fail, with a first guess w = 1, b = −3. Press Play, or use Back and Next.", "Step-through of one motor through score, sigmoid, loss and gradient", "0 0 440 200")
S.append(dict(id="loss", toc="The loss", h2="Grading a chance: the cross-entropy loss", body=f'''
  <p>How wrong is “73% chance of failure” for a motor that did not fail? Lesson 6 answered this: the surprise of what really happened, −ln of the chance the model gave it. For a yes-or-no label y (1 or 0) that is the <a href="{G}cross-entropy">cross-entropy</a>, also called log loss:</p>
  <div class="eq">loss = −[ y ln p + (1 − y) ln(1 − p) ]</div>
  <p>Only one of the two terms is ever switched on. If the motor failed (y = 1), loss = −ln p. If it did not, loss = −ln(1 − p).</p>
  {STEP}
  <p>The gradient is the best surprise in this lesson: after all the logs and exponentials, the slope of the loss for a weight is just the error times the input, <b>(p − y) × x</b>. The same simple form as for linear regression, because the sigmoid and the log cancel each other out.</p>
  {quizbox("q1")}'''))

S.append(dict(id="train", toc="Train it", h2="Train it: fit the S-curve to the motors", body=f'''
  <p>Average the gradient over all ten motors and step downhill, as in Lesson 4. Try fitting by hand with the sliders first, then let gradient descent do it.</p>
  <div class="lab2">
   <svg id="t1" class="fig2" viewBox="0 0 380 280" role="img" aria-label="The ten motors at 0 or 1 with the model's S-curve and the 0.5 boundary"></svg>
   <div>
    <div class="ctl"><label for="tw">Weight w</label><input id="tw" type="range" min="-1" max="3" step="0.05" value="1"><output id="two">1.00</output></div>
    <div class="ctl"><label for="tb">Bias b</label><input id="tb" type="range" min="-10" max="2" step="0.1" value="-3"><output id="tbo">−3.0</output></div>
    <div class="btns"><button id="ttrain" class="am-btn pri">Train 200 steps</button><button id="treset">Start again</button></div>
    <div class="res" id="tres" aria-live="polite"></div>
   </div>
  </div>
  <p>From w = 0, b = 0 (loss ln 2 ≈ 0.693, a coin flip for every motor) with η = 0.5, gradient descent reaches w = 1.35, b = −4.40 after about 1,000 steps, average loss 0.434. Unlike a straight line, there is no five-sum shortcut for logistic regression: walking downhill is how it is always fitted.</p>'''))

S.append(dict(id="boundary", toc="Deciding", h2="From a chance to a decision", body=f'''
  <p>The model gives a chance. A technician needs a yes or no. The usual rule: replace the motor if p ≥ 0.5. That happens when the score is 0, at x = −b ÷ w = 4.40 ÷ 1.35 ≈ <b>3.25 mm/s</b>. This cut-off is the <a href="{G}decision-boundary">decision boundary</a>. The new motor at 3.8 mm/s has p = σ(1.35 × 3.8 − 4.40) ≈ 0.68, so: replace it.</p>
  <p>With two features, say vibration v and temperature t, the boundary w₁v + w₂t + b = 0 is a straight line across the (v, t) map; with three it is a flat plane. Every point on one side is “fail”. That is why a single neuron is called a linear classifier.</p>
  <h3>The threshold is a choice</h3>
  <p>At 0.5 the model gets 8 of 10 motors right. It misses the motor at 2.5 mm/s that failed, and flags the one at 4.0 that did not. If a missed failure stops a production line, lower the threshold to 0.2: now every failing motor is flagged, at the cost of two false alarms (3.0 and 4.0 mm/s). The same trade-off as the alarm in the factory of <a href="../05-probability/#bayes">Lesson 5</a>; Lesson 9 measures it properly.</p>
  {quizbox("q2")}'''))

S.append(dict(id="softmax", toc="Many classes", h2="More than two classes: softmax", body=f'''
  <p>A photo can be a cat, a dog or a bird. Give each class its own row of weights and its own score, then turn the scores into chances that add up to 1 with <a href="{G}softmax">softmax</a>:</p>
  <div class="eq">p<sub>k</sub> = e<sup>z<sub>k</sub></sup> ÷ (e<sup>z<sub>1</sub></sup> + e<sup>z<sub>2</sub></sup> + …)</div>
  <p>Scores (2, 1, 0.1) become (0.659, 0.242, 0.099). Exponentials keep every chance positive and make bigger scores win by more. If the photo is a cat, the loss is −ln 0.659 ≈ 0.417: exactly the classifier loss from <a href="../06-information/#loss">Lesson 6</a>. With two classes, softmax is the sigmoid again.</p>
  <p>This is the last layer of almost every classifier, including a language model choosing its next token out of 100,000 or more.</p>
  {quizbox("q3")}'''))

S.append(dict(id="meaning", toc="Real world", h2="Where logistic regression works every day", body=f'''
  <div class="ex">
   <div><h3>Predictive maintenance</h3><p>Vibration, temperature and current in, chance of failure out: the motor example is a real industry habit, and the model is small enough to run on the sensor’s own microcontroller.</p></div>
   <div><h3>Spam filters</h3><p>Word counts in, chance of spam out. For years the best filters were logistic regression on word features.</p></div>
   <div><h3>Medical screening</h3><p>Risk scores that combine age, blood pressure and lab values are often logistic regressions, because each weight can be read as “this raises the odds by so much”.</p></div>
   <div><h3>Credit and fraud checks</h3><p>A bank flags a card payment when the chance of fraud passes its threshold, and sets that threshold by what a false alarm and a missed fraud each cost.</p></div>
   <div><h3>Inside every neural network</h3><p>Stage 4 stacks many neurons into layers; the last layer of a classifier is a softmax trained on cross-entropy, which is this lesson again.</p></div>
  </div>'''))

S.append(dict(id="whynotmse", toc="Why not squared error", num=False, fold=True, h2="Why not train with squared error?", body='''
  <p>You could put the sigmoid’s output into Lesson 7’s squared error. It works badly, for a clear reason. Say a motor failed (y = 1) but the model said p = 0.01: very sure and very wrong. With cross-entropy the slope of the loss for the score z is p − y = −0.99: a strong push.</p>
  <p>With squared error it is 2(p − y) × p(1 − p) ≈ −0.0196, about 50 times weaker, because the sigmoid is nearly flat at its ends. The model would learn slowest exactly when it is most wrong.</p>
  <p>Cross-entropy also gives one bowl-shaped valley for logistic regression, so gradient descent cannot get stuck in a wrong dip.</p>'''))

ROUTE = [("The idea", "Sections 1–3 · yes-or-no questions, the sigmoid, one neuron", ["classify", "sigmoid", "neuron"]),
         ("Learn it", "Sections 4–5 · the cross-entropy loss, then training", ["loss", "train"]),
         ("Use it", "Sections 6–7 · thresholds and boundaries, softmax", ["boundary", "softmax"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A motor failed (y = 1) and the model said p = 0.9. The loss −ln p is about…", ["0.105", "2.303", "0.9", "0.1"], 0, "−ln 0.9 ≈ 0.105: right and fairly sure, so a small loss.",
   [None, "That is −ln 0.1, the loss if the motor had not failed.", "The loss is −ln p, not p.", "That is 1 − p, not the loss."]],
  ["With p = 0.731, y = 0 and x = 4, the gradient of the loss for w is…", ["0.731", "−1.075", "2.924", "4.731"], 2, "(p − y) × x = 0.731 × 4 = 2.924.",
   ["That is the gradient for b; for w multiply by x.", "Check the sign: p − y = 0.731 − 0 is positive.", None, "Multiply the error by x; do not add."]],
 ],
 "q2": [
  ["With w = 1.35 and b = −4.40, where is the decision boundary?", ["at x = −4.40", "at x = 1.35", "at x ≈ 3.25", "at x = 0.5"], 2, "p = 0.5 when the score is 0: x = −b ÷ w = 4.40 ÷ 1.35 ≈ 3.25.",
   ["That is b itself.", "That is w itself.", None, "0.5 is the chance at the boundary, not the vibration."]],
  ["Missing a failing motor is very costly. What should you do with the threshold?", ["Lower it", "Raise it, so only sure cases are flagged", "Keep it at 0.5, the safe default", "Remove the bias from the model"], 0, "A lower threshold flags more motors, so fewer failures slip through, at the price of more false alarms.",
   [None, "That flags fewer motors and misses more failures.", "0.5 is only a default; costs should set it.", "The bias is learned; the threshold is your choice after training."]],
 ],
 "q3": [
  ["Softmax turns scores (2, 1, 0.1) into chances. Which is true?", ["They sum to 1, biggest score biggest", "They add up to 3.1, the sum of the scores", "They are all 1/3, since there are three", "The smallest score gets the biggest chance"], 0, "Softmax gives (0.659, 0.242, 0.099): positive, summing to 1, in the same order as the scores.",
   [None, "That is the sum of the scores, not of the chances.", "Only equal scores give equal chances.", "Bigger scores always win."]],
  ["Two features with weights w₁, w₂ and bias b. The boundary where p = 0.5 is…", ["a single point", "a curve shaped like an S", "a straight line on the (x₁, x₂) map", "a circle"], 2, "w₁x₁ + w₂x₂ + b = 0 is the equation of a line.",
   ["With one feature it is a point; with two it is a line.", "The S is the sigmoid along one direction, not the boundary.", None, "A single neuron cannot draw a circle; it needs more features or layers."]],
 ],
 "final": [
  ["Why not fit a straight line to 0/1 labels?", ["Lines take too long to fit", "Its values leave 0 to 1", "Lines need far more data", "A line has no bias term"], 1, "A line gives values below 0 and above 1, which cannot be chances; the sigmoid keeps every output between 0 and 1.",
   ["Speed is not the problem.", None, "The amount of data is not the issue.", "A line has an intercept, but still runs past 0 and 1."]],
  ["σ(0) equals…", ["0", "0.5", "1", "0.25"], 1, "1 ÷ (1 + e⁰) = 1 ÷ 2 = 0.5: a score of 0 means “cannot tell”.",
   ["σ never reaches 0.", None, "σ never reaches 1.", "e⁰ = 1, so the answer is 1 ÷ (1 + 1)."]],
  ["A logistic-regression model is…", ["a weighted sum through a sigmoid", "a decision tree of yes-or-no questions", "a straight line fitted with squared error", "a list of hand-written rules"], 0, "Score w·x + b, then squash with the sigmoid: one neuron.",
   [None, "Trees are Lesson 10.", "That is Lesson 7; here the output is squashed and the loss is cross-entropy.", "It learns weights, not rules."]],
  ["Odds of 3 to 1 against failure mean p(failure) is…", ["0.75", "0.33", "0.25", "3"], 2, "3 to 1 against: 1 failure for every 3 non-failures, so p = 1 ÷ 4 = 0.25.",
   ["That is 3 to 1 in favour.", "That divides 1 by 3 instead of by 4.", None, "Odds are not a probability; convert with p = odds ÷ (1 + odds)."]],
  ["A motor did not fail (y = 0) and the model said p = 0.99. Its loss is…", ["about 0.01", "about 4.6", "about 0.99", "exactly 0"], 1, "−ln(1 − 0.99) = −ln 0.01 ≈ 4.6: sure and wrong costs the most.",
   ["That would be the loss if it had failed.", None, "The loss is a log, not p.", "Only a correct, fully sure answer costs 0."]],
  ["For logistic regression with cross-entropy, the gradient for weight wⱼ is…", ["(p − y) × xⱼ", "p × xⱼ × (1 − p)", "(y − p)² × xⱼ", "σ(xⱼ) − y"], 0, "Error times the matching input: the sigmoid’s slope and the log cancel out.",
   [None, "The sigmoid’s slope p(1 − p) cancels against the log; the label y must appear.", "That is a squared error, not this gradient.", "The gradient is not the sigmoid of an input."]],
  ["The default threshold of 0.5 is…", ["fixed by the maths of the sigmoid", "a choice set by the cost of mistakes", "always the best choice for any task", "learned in training with w and b"], 1, "Lower it when misses are costly, raise it when false alarms are.",
   ["Any threshold between 0 and 1 is allowed.", None, "It is only best when both mistakes cost the same.", "Training learns w and b; the threshold is picked afterwards."]],
  ["Softmax is to many classes what ___ is to two.", ["the sigmoid", "the average", "the median", "the slope"], 0, "With two classes, softmax reduces to the sigmoid of the score difference.",
   [None, "The average does not turn scores into chances.", "The median does not turn scores into chances.", "A slope is a rate, not a squashing function."]],
 ],
}

JS_SIG = r'''
const $=id=>document.getElementById(id),svg=$('s1'),f=AM.fmt,sg=z=>1/(1+Math.exp(-z));
const X=z=>30+(z+6)*28,Y=p=>190-p*165;
function draw(){
 const z=+$('sz').value;$('szo').textContent=f(z,1);
 let h=`<line x1="30" y1="${Y(0.5)}" x2="366" y2="${Y(0.5)}" class="gr"/><line x1="${X(0)}" y1="20" x2="${X(0)}" y2="190" class="gr"/>`;
 [-6,-4,-2,0,2,4,6].forEach(v=>h+=`<text x="${X(v)}" y="208" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 [0,0.5,1].forEach(v=>h+=`<text x="24" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 let d='';for(let v=-6;v<=6.01;v+=0.1)d+=(d?'L':'M')+X(v).toFixed(1)+' '+Y(sg(v)).toFixed(1);
 h+=`<path d="${d}" fill="none" class="acc" stroke-width="3"/><line x1="${X(z)}" y1="190" x2="${X(z)}" y2="${Y(sg(z))}" class="hot" stroke-dasharray="4 3"/><line x1="30" y1="${Y(sg(z))}" x2="${X(z)}" y2="${Y(sg(z))}" class="hot" stroke-dasharray="4 3"/><circle cx="${X(z)}" cy="${Y(sg(z))}" r="7" class="fhot"/>`;
 svg.innerHTML=h;
 const p=sg(z);
 $('sres').innerHTML=`<div><span>σ(z)</span><b class="big">${f(p,3)}</b></div><div><span>Read as</span><b class="num">${f(p*100,1)}% chance of “yes”</b></div><div><span>Odds</span><b class="num">${p>0.5?f(p/(1-p),2)+' to 1 for':f((1-p)/p,2)+' to 1 against'}</b></div>`;
}
$('sz').addEventListener('input',draw);draw();
'''

JS_STEP = r'''
const S=[
 ['The motor','Vibration 4 mm/s; it did not fail, so y = 0. Start with w = 1, b = −3.','x = 4, y = 0'],
 ['Score','Weighted input plus bias.','z = 1 × 4 − 3 = <mark>1</mark>'],
 ['Squash','The sigmoid turns the score into a chance of failure.','p = σ(1) = 1 ÷ (1 + e<sup>−1</sup>) = <mark>0.731</mark>'],
 ['Loss','It did not fail, so the loss is the surprise of “no failure”.','loss = −ln(1 − 0.731) = −ln 0.269 = <mark>1.313</mark>'],
 ['Error','How far the chance is from the truth.','p − y = 0.731 − 0 = <mark>0.731</mark>'],
 ['Gradient','Error times input for w; the error alone for b. Both positive: lower w and b to lower this motor’s chance.','∂loss/∂w = 0.731 × 4 = <mark>2.924</mark> &nbsp; ∂loss/∂b = <mark>0.731</mark>'],
 ['All ten','Average the gradient over all ten motors and step. After about 1,000 steps:','w = <mark>1.35</mark>, b = <mark>−4.40</mark>, loss 0.434'],
];
const sg=z=>1/(1+Math.exp(-z));
function draw(st){
 const box=(x,lab,val,on)=>`<rect x="${x}" y="70" width="80" height="56" rx="10" style="fill:var(--bg2);stroke:${on?'var(--hot)':'var(--line2)'};stroke-width:${on?2.5:1.2}"/><text x="${x+40}" y="92" text-anchor="middle" class="mut" style="font-size:12px">${lab}</text><text x="${x+40}" y="114" text-anchor="middle" style="font:700 15px var(--f-mono);fill:var(--ink)">${val}</text>`;
 const ar=x=>`<line x1="${x}" y1="98" x2="${x+20}" y2="98" class="acc" stroke-width="2"/><path d="M${x+20} 93 L${x+27} 98 L${x+20} 103Z" class="facc"/>`;
 let h=box(4,'input x','4',st===0)+ar(86)+box(116,'score z',st>=1?'1':'?',st===1)+ar(198)+box(228,'chance p',st>=2?'0.731':'?',st===2)+ar(310)+box(340,'loss',st>=3?'1.313':'?',st===3);
 h+=`<text x="4" y="40" class="mut" style="font-size:12px">w = ${st>=6?'1.35':'1'}, b = ${st>=6?'−4.40':'−3'} · truth y = 0 (did not fail)</text>`;
 if(st>=4&&st<6)h+=`<path d="M380 135 C 380 175, 60 175, 44 135" fill="none" class="hot" stroke-width="2" stroke-dasharray="5 4"/><text x="212" y="190" text-anchor="middle" class="hot" style="font-size:12px">gradient flows back: (p − y) × x = ${st>=5?'2.924':'…'}</text>`;
 if(st>=6)h+=`<text x="212" y="180" text-anchor="middle" class="acc" style="font-size:13px">this motor now: p = σ(1.35 × 4 − 4.40) = ${sg(1.3534*4-4.3986).toFixed(3)}</text>`;
 return h;
}
AM.stepper('lgsteps',{steps:S,draw});
'''

JS_TRAIN = r'''
const $=id=>document.getElementById(id),svg=$('t1'),f=AM.fmt,sg=z=>1/(1+Math.exp(-z));
const x=[1,1.5,2,2.5,3,3.5,4,4.5,5,5.5],y=[0,0,0,1,0,1,0,1,1,1];
const L=(w,b)=>-x.reduce((s,xi,i)=>{const p=Math.min(1-1e-12,Math.max(1e-12,sg(w*xi+b)));return s+(y[i]?Math.log(p):Math.log(1-p))},0)/x.length;
const X=v=>30+v*55,Y=p=>240-p*200;
let steps=0;
function draw(){
 const w=+$('tw').value,b=+$('tb').value;$('two').textContent=f(w,2);$('tbo').textContent=f(b,1);
 let h=`<line x1="30" y1="${Y(0.5)}" x2="370" y2="${Y(0.5)}" class="gr" stroke-dasharray="4 4"/>`;
 [0,1,2,3,4,5,6].forEach(v=>h+=`<text x="${X(v)}" y="262" text-anchor="middle" class="mut" style="font-size:12px">${v}</text>`);
 [0,0.5,1].forEach(v=>h+=`<text x="24" y="${Y(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`);
 h+=`<text x="370" y="276" text-anchor="end" class="mut" style="font-size:12px">vibration mm/s</text><text x="34" y="30" class="mut" style="font-size:12px">chance of failure</text>`;
 let d='';for(let v=0;v<=6.01;v+=0.05)d+=(d?'L':'M')+X(v).toFixed(1)+' '+Y(sg(w*v+b)).toFixed(1);
 h+=`<path d="${d}" fill="none" class="acc" stroke-width="3"/>`;
 if(Math.abs(w)>1e-6){const bx=-b/w;if(bx>=0&&bx<=6.2)h+=`<line x1="${X(bx)}" y1="30" x2="${X(bx)}" y2="240" class="hot" stroke-width="2"/><text x="${X(bx)+4}" y="48" class="hot" style="font-size:12px">boundary ${f(bx,2)}</text>`}
 x.forEach((xi,i)=>{const p=sg(w*xi+b),ok=(p>=0.5)===(y[i]===1);h+=`<circle cx="${X(xi)}" cy="${Y(y[i])}" r="6" style="fill:${y[i]?'var(--hot)':'var(--bg)'};stroke:var(--ink);stroke-width:1.5"/>`;if(!ok)h+=`<circle cx="${X(xi)}" cy="${Y(y[i])}" r="10" fill="none" style="stroke:var(--bad)" stroke-width="2"/>`});
 svg.innerHTML=h;
 const right=x.filter((xi,i)=>(sg(w*xi+b)>=0.5)===(y[i]===1)).length;
 $('tres').innerHTML=`<div><span>Average loss</span><b class="big">${f(L(w,b),3)}</b></div><div><span>Right at 0.5</span><b class="num">${right} of 10</b></div><div><span>Steps trained</span><b class="num">${steps}</b></div><div><span>Best possible</span><b class="num">w 1.35, b −4.40, loss 0.434</b></div>`;
}
function train(n){let w=+$('tw').value,b=+$('tb').value;for(let k=0;k<n;k++){let gw=0,gb=0;x.forEach((xi,i)=>{const e=sg(w*xi+b)-y[i];gw+=e*xi/10;gb+=e/10});w-=0.5*gw;b-=0.5*gb}
 $('tw').value=w;$('tb').value=b;steps+=n;draw();$('two').textContent=f(w,2);$('tbo').textContent=f(b,2);}
['tw','tb'].forEach(i=>$(i).addEventListener('input',()=>{steps=0;draw()}));
$('ttrain').onclick=()=>train(200);$('treset').onclick=()=>{$('tw').value=1;$('tb').value=-3;steps=0;draw()};
draw();
'''

LESSON = dict(
    num=8, slug="08-logistic-regression", stage=2, stage_name="Classical machine learning and probabilistic models", concept="linreg",
    title="Logistic regression: one neuron that classifies", short="Logistic regression",
    lede="Will this motor fail next month? You will squash a score into a chance with the sigmoid, grade chances with cross-entropy, train an S-curve on ten motors, and choose where to draw the line between replace and keep.",
    minutes=50, needs="needs Lessons 6 and 7",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_SIG, JS_STEP, JS_TRAIN],
    notebook="lesson-08-logistic-regression.ipynb",
    nb_intro="Now type it yourself. The notebook draws the sigmoid, walks one motor through score, chance, loss and gradient, trains logistic regression by gradient descent, checks it against scikit-learn, moves the threshold, and computes softmax for three classes.",
    keyterms=[("classification", "classification"), ("sigmoid", "sigmoid"), ("neuron", "neuron"), ("logistic-regression", "logistic regression"), ("odds", "odds"), ("decision-boundary", "decision boundary"), ("softmax", "softmax")],
    prev=("Lesson 7 · Linear regression", "Fitting a line by minimising squared error.", "../07-linear-regression/"),
    next=("Lesson 9 · Evaluation", "Train, validate, test, and the metrics that matter.", "../09-evaluation/"),
    next_text="Next, Lesson 9: how to tell whether a model is really good, with held-out data, precision, recall and the fight against overfitting.",
    read='<a href="../../sources/#src-slp3">Jurafsky &amp; Martin, Speech and Language Processing</a>, chapter 4, Logistic Regression and Text Classification (the sigmoid, softmax, cross-entropy loss and gradient descent). Free; read it after the lesson.',
    nb_setup='''import sys
if sys.platform == "emscripten":          # JupyterLite: Python compiled to WebAssembly
    import piplite
    await piplite.install(["ipywidgets", "scikit-learn"])

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
import sklearn
print("NumPy", np.__version__, "| scikit-learn", sklearn.__version__, "| ipywidgets", widgets.__version__)''',
)

CHEAT = dict(
    lede="The sigmoid, one neuron, log-odds, cross-entropy, the decision boundary, thresholds and softmax on one page. Prints on one sheet.",
    key_aria="p equals sigma of w x plus b",
    key=[(None, "p", "Chance of yes", "between 0 and 1"), ("=", "σ", "Sigmoid", "squash"), ("(", "w·x + b )", "Score", "weighted sum plus bias")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#logistic-regression">Logistic regression</a> scores an example with w·x + b, squashes the score into a chance with the <a href="../../../glossary/#sigmoid">sigmoid</a>, and learns w and b by gradient descent on the <a href="../../../glossary/#cross-entropy">cross-entropy</a> loss. It is one <a href="../../../glossary/#neuron">neuron</a>.</p>'),
     dict(h="Formulas", body='<table><tr><td>Sigmoid</td><td class="eq">σ(z) = 1 ÷ (1 + e^−z)</td></tr><tr><td>Log-odds</td><td class="eq">z = ln(p ÷ (1 − p))</td></tr><tr><td>Loss</td><td class="eq">−[y ln p + (1−y) ln(1−p)]</td></tr><tr><td>Gradient</td><td class="eq">(p − y) xⱼ</td></tr><tr><td>Boundary</td><td class="eq">w·x + b = 0</td></tr><tr><td>Softmax</td><td class="eq">e^zₖ ÷ Σ e^zⱼ</td></tr></table>'),
     dict(h="Motor example", body='<table><tr><td>Best fit</td><td class="eq">w = 1.35, b = −4.40</td></tr><tr><td>Loss</td><td class="eq">0.434 (coin flip: 0.693)</td></tr><tr><td>Boundary</td><td class="eq">x = 4.40 ÷ 1.35 ≈ 3.25 mm/s</td></tr><tr><td>3.8 mm/s</td><td class="eq">p ≈ 0.68 → replace</td></tr><tr><td>At 0.5</td><td>8 of 10 right</td></tr><tr><td>Softmax</td><td class="eq">(2, 1, 0.1) → (0.659, 0.242, 0.099)</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>σ is a dimmer with soft ends.</li><li>w: how much one unit of input raises the log-odds; e^w multiplies the odds.</li><li>The boundary is a point, a line or a flat plane.</li><li>The threshold follows the cost of each mistake.</li></ul>'),
     dict(h="Watch out", body='<ul><li>p is a chance, not a decision.</li><li>Do not train a sigmoid with squared error.</li><li>A single neuron can only draw a straight boundary.</li><li>scikit-learn adds a penalty by default (Lesson 9).</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>sig = lambda z: 1 / (1 + np.exp(-z))\nfor step in range(1000):\n    p = sig(w * x + b)\n    w -= 0.5 * np.mean((p - y) * x); b -= 0.5 * np.mean(p - y)   # -> 1.35, -4.40\nfrom sklearn.linear_model import LogisticRegression\nLogisticRegression().fit(x[:, None], y)   # adds a small penalty by default</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the sigmoid, one motor by hand, "
          "training by gradient descent, scikit-learn, thresholds and softmax. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The motors and the sigmoid\n\nTen motors: vibration in mm/s and whether each failed within a month (1) or not (0)."),
 ("code", "x = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5])\ny = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1])\n\ndef sigmoid(z):\n    return 1 / (1 + np.exp(-z))\n\nfor z in [-4, -2, 0, 1, 2, 4]:\n    print(f\"sigmoid({z:>2}) = {sigmoid(z):.3f}\")\n\nzz = np.linspace(-6, 6, 200)\nplt.figure(figsize=(4.5, 2.6)); plt.plot(zz, sigmoid(zz), lw=3); plt.axhline(.5, color=\"gray\", ls=\":\")\nplt.xlabel(\"score z\"); plt.ylabel(\"sigmoid(z)\"); plt.grid(alpha=.3); plt.show()"),
 ("md", "## 2. One motor by hand\n\nThe motor at 4 mm/s did not fail. First guess w = 1, b = −3."),
 ("code", "w, b, xi, yi = 1.0, -3.0, 4.0, 0\nz = w * xi + b\np = sigmoid(z)\nloss = -(yi * np.log(p) + (1 - yi) * np.log(1 - p))\nprint(f\"score z = {z}, chance p = {p:.3f}, loss = {loss:.3f}\")\nprint(f\"error p - y = {p - yi:.3f}; gradient for w = {(p - yi) * xi:.3f}, for b = {p - yi:.3f}\")\n\n# check the gradient formula with a tiny nudge (Lesson 3)\ndef loss_one(w):\n    p = sigmoid(w * xi + b)\n    return -(yi * np.log(p) + (1 - yi) * np.log(1 - p))\nprint(\"numerical check:\", round((loss_one(1.0001) - loss_one(1.0)) / 0.0001, 3))"),
 ("md", "## 3. Train on all ten motors"),
 ("code", "def avg_loss(w, b):\n    p = sigmoid(w * x + b)\n    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))\n\nw, b, lr = 0.0, 0.0, 0.5\nprint(f\"start: loss {avg_loss(w, b):.4f} (ln 2 = {np.log(2):.4f})\")\nfor step in range(1, 1001):\n    p = sigmoid(w * x + b)\n    w, b = w - lr * np.mean((p - y) * x), b - lr * np.mean(p - y)\n    if step in (1, 10, 100, 1000):\n        print(f\"step {step:>4}: w = {w:.3f}, b = {b:.3f}, loss = {avg_loss(w, b):.4f}\")\nprint(\"chances:\", sigmoid(w * x + b).round(3))\nprint(f\"boundary: x = {-b / w:.2f} mm/s | new motor at 3.8: p = {sigmoid(w * 3.8 + b):.2f}\")"),
 ("code", "import inspect\nfrom sklearn.linear_model import LogisticRegression\n# scikit-learn 1.10 renamed the penalty setting from C to alpha = 1/C; this works with old and new versions\nNO_PENALTY = {\"alpha\": 0.0} if \"alpha\" in inspect.signature(LogisticRegression).parameters else {\"C\": 1e12}\nm = LogisticRegression(max_iter=10000, **NO_PENALTY).fit(x.reshape(-1, 1), y)\nprint(\"scikit-learn, no penalty: w =\", m.coef_[0][0].round(3), \"b =\", m.intercept_[0].round(3))\nm1 = LogisticRegression().fit(x.reshape(-1, 1), y)\nprint(\"scikit-learn default (a small penalty on big weights, Lesson 9): w =\", m1.coef_[0][0].round(3), \"b =\", m1.intercept_[0].round(3))"),
 ("code", "def plot_fit(w=1.35, b=-4.40):\n    g = np.linspace(0, 6, 200)\n    plt.figure(figsize=(5, 3.2))\n    plt.plot(g, sigmoid(w * g + b), lw=3)\n    plt.scatter(x, y, c=y, cmap=\"coolwarm\", edgecolor=\"k\", zorder=3)\n    plt.axhline(.5, color=\"gray\", ls=\":\")\n    plt.title(f\"loss {avg_loss(w, b):.3f}, boundary {-b / w:.2f} mm/s\" if w else f\"loss {avg_loss(w, b):.3f}\")\n    plt.xlabel(\"vibration mm/s\"); plt.ylabel(\"chance of failure\"); plt.show()\n\nwidgets.interact(plot_fit, w=(-1.0, 3.0, 0.05), b=(-10.0, 2.0, 0.1));"),
 ("md", "## 4. Moving the threshold"),
 ("code", "p = sigmoid(w * x + b)\nfor t in [0.5, 0.3, 0.2]:\n    flag = p >= t\n    tp = int(np.sum(flag & (y == 1))); fp = int(np.sum(flag & (y == 0)))\n    fn = int(np.sum(~flag & (y == 1))); tn = int(np.sum(~flag & (y == 0)))\n    print(f\"threshold {t}: flagged {x[flag]} | caught {tp} of 5 failures, {fp} false alarms, {fn} missed, {tp + tn} of 10 right\")"),
 ("md", "## 5. Softmax for three classes"),
 ("code", "scores = np.array([2.0, 1.0, 0.1])          # cat, dog, bird\nprobs = np.exp(scores) / np.exp(scores).sum()\nprint(\"softmax:\", probs.round(3), \"sum\", probs.sum())\nprint(\"loss if it is a cat:\", round(-np.log(probs[0]), 3))\n# with two classes softmax is the sigmoid of the difference\ns2 = np.array([1.5, 0.0])\nprint(\"two classes:\", (np.exp(s2) / np.exp(s2).sum()).round(4), \"sigmoid(1.5) =\", round(sigmoid(1.5), 4))"),
 ("md", "## Try changing this\n\n- Make the motor at 2.5 mm/s a non-failure. What happens to w as training runs longer? (When the classes can be split perfectly, w keeps growing: the reason for the penalty in Lesson 9.)\n- Add a second feature, temperature, with made-up values, and fit with scikit-learn. Print the two weights.\n- In section 5, add 10 to every score. Do the chances change?"),
]

F = "../lessons/08-logistic-regression/"
TERMS = [
 dict(id="classification", name="Classification", also="classifier", defn="Predicting a category, such as fail or not, spam or not, or cat, dog or bird, instead of a number.",
      phys="Deciding whether a motor vibrating at 3.8 mm/s should be replaced.", first=(F + "#classify", "Lesson 8 · 1 Yes or no"), rel=["logistic-regression", "softmax"]),
 dict(id="sigmoid", name="Sigmoid", also="logistic function, σ", defn="σ(z) = 1 ÷ (1 + e^−z): squashes any number into the range 0 to 1, with σ(0) = 0.5.",
      phys="A dimmer switch with soft ends: big changes in the middle, almost none near fully off or fully on.", first=(F + "#sigmoid", "Lesson 8 · 2 The sigmoid"), rel=["logistic-regression", "odds", "neuron"]),
 dict(id="neuron", name="Neuron", also="unit, perceptron (older, with a hard step)", defn="A weighted sum of inputs plus a bias, passed through a squashing or bending function. The building block of neural networks.",
      phys="Vibration in, score out, sigmoid, chance of failure: logistic regression is one neuron.", first=(F + "#neuron", "Lesson 8 · 3 One neuron"), rel=["sigmoid", "weight", "bias", "layer"]),
 dict(id="logistic-regression", name="Logistic regression", also="logit model, log-linear classifier", defn="A classifier that computes p = σ(w·x + b) and learns w and b by minimising cross-entropy.",
      phys="For ten motors: w = 1.35 per mm/s, b = −4.40, so failure becomes likely above about 3.25 mm/s.", first=(F + "#neuron", "Lesson 8 · 3 One neuron"), rel=["sigmoid", "cross-entropy", "decision-boundary"]),
 dict(id="odds", name="Odds and log-odds", also="logit", defn="Odds are p ÷ (1 − p); log-odds are their natural log. Logistic regression’s score is the log-odds.",
      phys="p = 0.75 is odds of 3 to 1; each extra mm/s of vibration multiplies the odds of failure by about 3.9.", first=(F + "#neuron", "Lesson 8 · 3 One neuron"), rel=["sigmoid", "logistic-regression"]),
 dict(id="decision-boundary", name="Decision boundary", also="threshold, cut-off", defn="The set of inputs where a classifier switches its answer, for example where p = 0.5. For one neuron it is a point, line or flat plane.",
      phys="3.25 mm/s: below it keep the motor, above it replace it.", first=(F + "#boundary", "Lesson 8 · 6 Deciding"), rel=["logistic-regression", "classification"]),
 dict(id="softmax", name="Softmax", also="normalised exponential", defn="Turns a list of scores into chances that are positive and add to 1: e^zₖ ÷ Σ e^zⱼ.",
      phys="Scores 2, 1, 0.1 for cat, dog, bird become 0.659, 0.242, 0.099. A language model uses it to choose its next token.", first=(F + "#softmax", "Lesson 8 · 7 Many classes"), rel=["sigmoid", "cross-entropy", "classification"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l08_yt.py"))
