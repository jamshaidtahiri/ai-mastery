"""Lesson 4 · Gradient descent. Every number recomputed in the notebook (data: 1-4 kg of rice at 150, 310, 440, 600 rupees)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="fog", toc="Downhill in fog", h2="Walking downhill in fog", body=f'''
  <p>You are on a hillside in thick fog and want to reach the bottom of the valley. You cannot see it. But you can feel which way the ground slopes under your feet. So you take a step downhill, feel again, take another step. Eventually you reach the bottom.</p>
  <p>That is how almost every AI model learns. The “height” is the model’s <a href="{G}loss">loss</a>: one number that says how wrong it is on the examples. The “position” is its weights. The slope under your feet is the <a href="../03-derivatives/#gradient">gradient from Lesson 3</a>. Stepping the other way from the gradient, again and again, is <a href="{G}gradient-descent">gradient descent</a>.</p>
  <div class="note"><p><b>Why not just look at every possible weight?</b> A tiny model with 1,000 weights tried at only 10 values each would need 10<sup>1000</sup> tries. Feeling the slope needs one calculation per step.</p></div>'''))

S.append(dict(id="loss", toc="The loss", h2="One weight: what does rice cost per kilo?", body=f'''
  <p>A shopkeeper’s receipts for rice: 1 kg cost 150 rupees, 2 kg cost 310, 3 kg cost 440, 4 kg cost 600. The model is one weight w, the price per kilo: predicted price = w × kg. Which w fits best?</p>
  <p>Start with a guess, w = 100. Then measure how wrong it is:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:600px"><thead><tr><th>kg</th><th>actual</th><th>predicted 100 × kg</th><th>error</th><th>error²</th></tr></thead><tbody>
   <tr><td>1</td><td>150</td><td>100</td><td>−50</td><td>2,500</td></tr><tr><td>2</td><td>310</td><td>200</td><td>−110</td><td>12,100</td></tr><tr><td>3</td><td>440</td><td>300</td><td>−140</td><td>19,600</td></tr><tr><td>4</td><td>600</td><td>400</td><td>−200</td><td>40,000</td></tr></tbody></table></div>
  <p>The average of the squared errors is (2,500 + 12,100 + 19,600 + 40,000) ÷ 4 = <b>18,550</b>. That is the <a href="{G}mean-squared-error">mean squared error</a>, our loss. Squaring makes every error count as positive and punishes big misses more than small ones.</p>
  <p>Draw the loss for every w and you get a valley. Its lowest point, w ≈ 149.67, has loss ≈ 49.17: no single price per kilo fits all four receipts exactly, but this one is closest.</p>'''))

STEP = stepper_html("gdsteps", "Worked example: one step by hand",
    "Start at w = 100 with learning rate η = 0.05. Press Play, or use Back and Next.", "Step-through of one gradient-descent step", "0 0 440 250")
S.append(dict(id="step", toc="One step", h2="The update rule and the learning rate", body=f'''
  <p>To step downhill we need the slope of the loss at w, from Lesson 3. For this loss it works out to dL/dw = average of 2 × error × kg. Then we move w a little the other way:</p>
  <div class="eq">w ← w − η × dL/dw</div>
  <p>The minus sign means “go downhill”. The <a href="{G}learning-rate">learning rate</a> η (say “eta”) is how big a step to take.</p>
  {STEP}
  {quizbox("q1")}'''))

S.append(dict(id="lab1", toc="Learning rate lab", h2="Try it: too small, just right, too big", body=f'''
  <p>Press Step to take one step at a time, or Run for 20. Then change the learning rate and start again.</p>
  <div class="lab2">
   <svg id="g1" class="fig2" viewBox="0 0 380 280" role="img" aria-label="The loss curve with the weight stepping downhill"></svg>
   <div>
    <div class="ctl"><label for="lr">Learning rate η</label><input id="lr" type="range" min="0" max="3" step="1" value="1"><output id="lro">0.05</output></div>
    <div class="btns"><button id="g1step" class="am-btn pri">Step</button><button id="g1run">Run 20</button><button id="g1reset">Start again</button></div>
    <div class="res" id="g1res" aria-live="polite"></div>
    <p class="small" id="g1note"></p>
   </div>
  </div>
  <div class="ex">
   <div><h3>η = 0.01: too small</h3><p>After 8 steps w is only 136.13 and the loss is still 1,423. It gets there, slowly.</p></div>
   <div><h3>η = 0.05: about right</h3><p>137.25, 146.56, 148.89 … after 8 steps w = 149.67, the bottom.</p></div>
   <div><h3>η = 0.13: bouncing</h3><p>100 → 196.85 → 104.84 → 192.25: it jumps across the valley each time and only slowly settles.</p></div>
   <div><h3>η = 0.14: too big</h3><p>Each jump lands higher up the far side: 204.3, 89.6, 215.8 … the loss grows. Training “blows up”.</p></div>
  </div>'''))

S.append(dict(id="two", toc="Two weights", h2="Two weights at once, and a ball that rolls", body=f'''
  <p>A real price has a fixed part too, like a bag fee. Model: price = w × kg + b. Now the loss depends on two weights, so it is a bowl over a map, like the hill in Lesson 3. The gradient has two parts and one step moves both: (w, b) ← (w, b) − η × ∇L.</p>
  <p>This bowl is a long, narrow valley. Plain gradient descent rushes to the valley floor, then crawls along it. <a href="{G}momentum">Momentum</a> lets the steps build up speed like a ball rolling downhill: it keeps a running total of recent gradients and steps along that.</p>
  <div class="lab2">
   <svg id="g2" class="fig2" viewBox="0 0 380 300" role="img" aria-label="Contour map of the loss over the two weights with two descent paths"></svg>
   <div>
    <div class="btns"><button id="g2run" class="am-btn pri">Run 60 steps</button><button id="g2reset">Clear</button></div>
    <div class="res" id="g2res" aria-live="polite"></div>
   </div>
  </div>
  <p>Both start at (w, b) = (100, 0). The best fit is w = 148, b = 5, loss 45. After 60 steps plain descent (η = 0.05) reaches about (146.6, 9.1), loss 47.8. With momentum (η = 0.02, keeping 0.9 of the last velocity) it overshoots first, then settles at about (148.0, 4.4), loss 45.3.</p>
  <div class="eq">v ← 0.9 v + ∇L &nbsp;&nbsp; then &nbsp;&nbsp; (w, b) ← (w, b) − η v</div>'''))

S.append(dict(id="batch", toc="Mini-batches", h2="Mini-batches: a few examples at a time", body=f'''
  <p>A real dataset can have millions of examples. Computing the exact gradient over all of them for every step is slow. Instead, take a small random <a href="{G}mini-batch">mini-batch</a>, say 32 examples, compute the gradient on those, step, and take the next batch. One pass through all the data is an <a href="{G}epoch">epoch</a>.</p>
  <p>With our four receipts at w = 100: the first two give a slope of −270, the last two give −1,220. Each batch alone is a noisy guess; their average, −745, is the full slope. The noise is usually fine, and can even help the model avoid getting stuck. This is called stochastic gradient descent (SGD).</p>
  {quizbox("q2")}'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this runs every day", body=f'''
  <div class="ex">
   <div><h3>Every model in this course</h3><p>Linear regression (Lesson 7), neural networks (Stage 4), and the language models of Stage 6 all learn with gradient descent or a close relative.</p></div>
   <div><h3>Adam, the default</h3><p>Most modern training uses <a href="{G}adam">Adam</a>: momentum plus a separate step size for each weight, so weights with big, noisy gradients take smaller steps. The fold below has its update.</p></div>
   <div><h3>Knowing when to stop</h3><p>Stop when the loss on held-out examples stops improving (Lesson 9), not when training loss is zero: a model that memorises the examples often does worse on new ones.</p></div>
   <div><h3>On a small board</h3><p>Training needs the forward pass, the gradient and the optimiser’s extra numbers (Adam keeps two per weight), so it takes several times the memory of just running a model. That is why the edge corners from Stage 4 train on a computer and only run on the board.</p></div>
   <div><h3>Valleys with more than one bottom</h3><p>Our bowl had one lowest point. Neural network losses have many dips and flat stretches; gradient descent finds a good low spot, not always the lowest one, and in practice that is usually enough.</p></div>
  </div>'''))

S.append(dict(id="adam", toc="Adam", num=False, fold=True, h2="The Adam update, written out", body='''
  <p>For each weight, Adam keeps a running average of its gradient g (like momentum) and of g² (how big the gradients usually are), then divides one by the square root of the other:</p>
  <div class="eq">m ← 0.9 m + 0.1 g &nbsp;&nbsp; s ← 0.999 s + 0.001 g²</div>
  <div class="eq">w ← w − η · m̂ / (√ŝ + ε)</div>
  <p>m̂ and ŝ are m and s corrected for starting at zero (divide by 1 − 0.9ᵗ and 1 − 0.999ᵗ after t steps), and ε is a tiny number such as 10⁻⁸ that avoids dividing by zero. The 0.9 and 0.999 are the usual defaults. The effect: each weight gets its own step size. The notebook runs Adam on the rice data.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · downhill in fog, and what “wrong” means", ["fog", "loss"]),
         ("One weight", "Sections 3–4 · one step by hand, then the learning-rate lab", ["step", "lab1"]),
         ("Real training", "Sections 5–6 · two weights, momentum, mini-batches", ["two", "batch"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["At w = 100 the slope dL/dw is −745. With η = 0.05, the next w is…", ["62.75", "137.25", "100.05", "845"], 1, "w − η × slope = 100 − 0.05 × (−745) = 100 + 37.25 = 137.25.",
   ["That adds the slope with the wrong sign. Minus a negative number is a plus.", None, "That adds η alone. Multiply η by the slope first.", "That subtracts the slope without the learning rate."]],
  ["The slope of the loss is negative. Which way should w move?", ["Down", "Up", "Stay", "It depends on η"], 1, "Negative slope: the loss falls as w grows, so increase w.",
   ["Moving down would climb the loss.", None, "A nonzero slope means you are not at the bottom yet.", "η sets the step size, not the direction."]],
 ],
 "q2": [
  ["One pass through every training example is called…", ["a step", "an epoch", "a batch", "a gradient"], 1, "An epoch is one full pass; it is made of many mini-batch steps.",
   ["A step uses one mini-batch.", None, "A batch is a small part of the data.", "The gradient is what each step computes."]],
  ["Why train on mini-batches instead of all the data per step?", ["Each step is far cheaper", "It is more exact than the full gradient", "It removes the need for a learning rate", "It finds a different, better model"], 0, "A batch gives a cheap, noisy estimate of the full gradient, and the noise is usually fine.",
   [None, "It is less exact per step, but far cheaper.", "You still need a learning rate.", "It aims at the same lowest point."]],
 ],
 "final": [
  ["Gradient descent moves the weights…", ["along the gradient, uphill", "opposite to the gradient", "at random, a little each step", "towards zero each step"], 1, "The gradient points uphill on the loss; step the other way to go down.",
   ["That climbs the loss.", None, "Random steps would wander; the gradient gives a direction.", "Zero weights are rarely the best fit."]],
  ["Predicted prices 100, 200 for actual 150, 310. Their mean squared error is…", ["80", "7,300", "6,300", "160"], 1, "Errors −50 and −110; squares 2,500 and 12,100; mean 7,300.",
   ["That averages the errors without squaring.", None, "Check the squares: 50² = 2,500, 110² = 12,100.", "That adds the errors."]],
  ["With η = 0.14 the loss on the rice data grows each step. What should you do?", ["Make η smaller", "Make η bigger", "Add more steps", "Change the data"], 0, "Too big a step jumps past the valley and higher up the far side.",
   [None, "That makes the jumps even bigger.", "More steps of the same size keep climbing.", "The data is fine; the step is too big."]],
  ["η = 0.01 after 8 steps leaves w at 136.13, far from 149.67. Why?", ["The steps are too small", "The loss has no lowest point", "The gradient is wrong", "The slope is positive"], 0, "Each step moves only 0.01 × the slope: safe but slow.",
   [None, "The bottom is at 149.67; η = 0.05 reaches it.", "The same gradient works fine with η = 0.05.", "At 136 the slope is still negative, so w keeps growing, slowly."]],
  ["What does momentum add to plain gradient descent?", ["A running total of recent gradients", "More data in every mini-batch", "A second loss that pulls weights to zero", "Random noise to escape bad spots"], 0, "Like a rolling ball: steps that keep pointing the same way add up and build speed.",
   [None, "Momentum changes the steps, not the data.", "There is still one loss.", "The noise comes from mini-batches, not momentum."]],
  ["At w = 100, batch 1 gives slope −270 and batch 2 gives −1,220. The full-data slope is…", ["−1,490", "−745", "−270", "−950"], 1, "The full slope is the average of equal-sized batch slopes: (−270 − 1,220) ÷ 2 = −745.",
   ["That adds them. The full slope averages over all examples.", None, "That is only batch 1.", "That subtracts them."]],
  ["What makes Adam different from plain gradient descent?", ["Its own step size for each weight", "It needs no gradient, only the loss", "It uses no learning rate at all", "It only works for a single weight"], 0, "Adam scales each weight’s step by how big its gradients usually are, and adds momentum.",
   [None, "It still uses gradients.", "It still has a learning rate η.", "It is built for millions of weights."]],
  ["When should training usually stop?", ["When the training loss is exactly zero", "When held-out loss stops improving", "After exactly one pass over the data", "Never: more training always helps"], 1, "The loss on held-out examples shows whether the model still improves on new data (Lesson 9).",
   ["Zero training loss often means memorising.", None, "One epoch is rarely enough, or sometimes too much.", "Training costs time and can start memorising."]],
 ],
}

JS_STEP = r'''
const k=[1,2,3,4],p=[150,310,440,600];
const S=[
 ['Guess','Start with a guess for the price per kilo.','w = 100'],
 ['Predict','Multiply each amount in kg by w: 100, 200, 300, 400.','errors = predicted − actual = <mark>−50, −110, −140, −200</mark>'],
 ['Loss','Square the errors and average them.','L = (2,500 + 12,100 + 19,600 + 40,000) ÷ 4 = <mark>18,550</mark>'],
 ['Slope','Average of 2 × error × kg: it is negative, so w should go up.','dL/dw = 2 × (−50×1 − 110×2 − 140×3 − 200×4) ÷ 4 = <mark>−745</mark>'],
 ['Step','Move against the slope by η = 0.05 times it.','w = 100 − 0.05 × (−745) = <mark>137.25</mark>'],
 ['Check','The new w has a much smaller loss.','L(137.25) ≈ <mark>1,205</mark>, down from 18,550'],
 ['Repeat','Two more steps: 146.56, then 148.89. The bottom is 149.67.','L: 18,550 → 1,205 → 122 → … → <mark>49.17</mark>'],
];
const W=[100,100,100,100,137.25,137.25,149.67],sc=440/250;
const X=w=>30+(w-80)*2.6,Yp=v=>215-v*0.3;
function draw(st){
 const w=W[st];let h='';
 for(let v=0;v<=600;v+=200)h+=`<line x1="20" y1="${Yp(v)}" x2="430" y2="${Yp(v)}" class="gr"/><text x="16" y="${Yp(v)+4}" text-anchor="end" class="mut" style="font-size:12px">${v}</text>`;
 h+=`<text x="430" y="240" text-anchor="end" class="mut" style="font-size:12px">bars: actual · dots: w × kg</text>`;
 k.forEach((kg,i)=>{const x=60+i*95;h+=`<rect x="${x}" y="${Yp(p[i])}" width="34" height="${215-Yp(p[i])}" rx="4" style="fill:var(--acc-soft)"/><text x="${x+17}" y="232" text-anchor="middle" class="mut">${kg} kg</text>`;
  if(st>=1){const pr=w*kg;h+=`<circle cx="${x+17}" cy="${Yp(pr)}" r="6" class="fhot"/>`;if(st>=1&&st<=3)h+=`<line x1="${x+17}" y1="${Yp(pr)}" x2="${x+17}" y2="${Yp(p[i])}" class="hot" stroke-width="2" stroke-dasharray="4 3"/>`;}});
 h+=`<text x="20" y="18" style="font:700 15px var(--f-mono)">w = ${w}</text>`;
 return h;
}
AM.stepper('gdsteps',{steps:S,draw});
'''

JS_LAB1 = r'''
const $=id=>document.getElementById(id),svg=$('g1'),f=AM.fmt,R=[0.01,0.05,0.13,0.14];
const k=[1,2,3,4],p=[150,310,440,600],L=w=>k.reduce((s,kg,i)=>s+(w*kg-p[i])**2,0)/4,dL=w=>k.reduce((s,kg,i)=>s+2*(w*kg-p[i])*kg,0)/4;
const X=w=>30+(w-60)*1.8,Y=l=>250-Math.sqrt(l)*1.12;
let w=100,path=[100];
function draw(){
 const lr=R[+$('lr').value];$('lro').textContent=lr;
 let c='';for(let u=60;u<=240;u+=1)c+=(c?'L':'M')+X(u).toFixed(1)+' '+Y(L(u)).toFixed(1);
 let h='';[60,100,150,200,240].forEach(u=>{h+=`<line x1="${X(u)}" y1="20" x2="${X(u)}" y2="250" class="gr"/><text x="${X(u)}" y="268" text-anchor="middle" class="mut" style="font-size:12px">${u}</text>`});
 h+=`<text x="372" y="268" text-anchor="end" class="mut" style="font-size:12px">w</text><text x="8" y="16" class="mut" style="font-size:12px">loss (height not to scale)</text>`;
 h+=`<path d="${c}" fill="none" class="acc" stroke-width="3"/>`;
 path.forEach((u,i)=>{if(i){const a=path[i-1];h+=`<line x1="${X(Math.max(55,Math.min(245,a)))}" y1="${Y(L(Math.max(55,Math.min(245,a))))}" x2="${X(Math.max(55,Math.min(245,u)))}" y2="${Y(L(Math.max(55,Math.min(245,u))))}" class="hot" stroke-width="1.2" opacity=".6"/>`}});
 path.forEach(u=>{if(u>=55&&u<=245)h+=`<circle cx="${X(u)}" cy="${Y(L(u))}" r="3" class="fhot" opacity=".5"/>`});
 if(w>=55&&w<=245)h+=`<circle cx="${X(w)}" cy="${Y(L(w))}" r="8" class="fink"/>`;
 svg.innerHTML=h;
 $('g1res').innerHTML=`<div><span>Steps taken</span><b class="big">${path.length-1}</b></div><div><span>Weight w</span><b class="big">${f(w,2)}</b></div><div><span>Loss</span><b class="big">${L(w)>1e6?'huge':f(L(w),1)}</b></div>`;
 $('g1note').textContent=(w<55||w>245)?'The weight has jumped off the picture: the learning rate is too big.':path.length>1?`Last slope ${f(dL(path[path.length-2]),1)} × η ${lr} = a move of ${f(-lr*dL(path[path.length-2]),2)}.`:'';
}
function step(){const lr=R[+$('lr').value];w=w-lr*dL(w);path.push(w);draw()}
$('g1step').onclick=step;$('g1run').onclick=()=>{for(let i=0;i<20;i++){const lr=R[+$('lr').value];w=w-lr*dL(w);path.push(w)}draw()};
$('g1reset').onclick=()=>{w=100;path=[100];draw()};$('lr').oninput=()=>{w=100;path=[100];draw()};
draw();
'''

JS_LAB2 = r'''
const $=id=>document.getElementById(id),svg=$('g2'),f=AM.fmt;
const k=[1,2,3,4],p=[150,310,440,600];
const L=(w,b)=>k.reduce((s,kg,i)=>s+(w*kg+b-p[i])**2,0)/4;
const g=(w,b)=>{let gw=0,gb=0;k.forEach((kg,i)=>{const e=w*kg+b-p[i];gw+=2*e*kg/4;gb+=2*e/4});return[gw,gb]};
const W0=95,W1=190,B0=-8,B1=32,X=w=>20+(w-W0)/(W1-W0)*350,Y=b=>280-(b-B0)/(B1-B0)*260;
function run(lr,beta,n){let t=[100,0],v=[0,0],P=[t.slice()];for(let i=0;i<n;i++){const q=g(...t);v=[beta*v[0]+q[0],beta*v[1]+q[1]];t=[t[0]-lr*v[0],t[1]-lr*v[1]];P.push(t.slice())}return P}
// contour ellipses of the quadratic loss around its minimum (148, 5): L = 45 + 7.5 dw² + 5 dw db + db²
function ell(c){let d='';for(let a=0;a<=6.3;a+=0.05){const ca=Math.cos(a),sa=Math.sin(a);
 // solve 7.5 x² + 5 x y + y² = c along direction (ca, sa)
 const q=7.5*ca*ca+5*ca*sa+sa*sa,r=Math.sqrt(c/q);d+=(d?'L':'M')+X(148+r*ca).toFixed(1)+' '+Y(5+r*sa).toFixed(1)}return d+'Z'}
let shown=false;
function draw(){
 let h=`<defs><clipPath id="g2c"><rect x="20" y="20" width="350" height="260"/></clipPath></defs><g clip-path="url(#g2c)">`;
 [5,20,60,150,400,1000,2500].forEach(c=>h+=`<path d="${ell(c)}" fill="none" style="stroke:var(--line2)"/>`);
 if(shown){[[run(0.02,0.9,60),'acc','momentum',1.5],[run(0.05,0,60),'hot','plain',3]].forEach(([P,c,n,sw])=>{h+=`<path d="${P.map((t,i)=>(i?'L':'M')+X(t[0]).toFixed(1)+' '+Y(t[1]).toFixed(1)).join('')}" fill="none" class="${c}" stroke-width="${sw}" opacity="${c==='acc'?0.7:1}"/>`;P.forEach(t=>h+=`<circle cx="${X(t[0])}" cy="${Y(t[1])}" r="2" class="f${c}"/>`)});}
 h+=`</g><circle cx="${X(148)}" cy="${Y(5)}" r="5" class="fink"/><circle cx="${X(100)}" cy="${Y(0)}" r="5" style="fill:none;stroke:var(--ink);stroke-width:2"/>`;
 [100,120,140,160,180].forEach(w=>h+=`<text x="${X(w)}" y="296" text-anchor="middle" class="mut" style="font-size:12px">${w}</text>`);
 [0,10,20,30].forEach(b=>h+=`<text x="16" y="${Y(b)+4}" text-anchor="end" class="mut" style="font-size:12px">${b}</text>`);
 h+=`<text x="372" y="16" text-anchor="end" class="mut" style="font-size:12px">w across · b up · ● best fit · ○ start</text>`;
 svg.innerHTML=h;
 if(shown){const a=run(0.05,0,60).pop(),m=run(0.02,0.9,60).pop();
  $('g2res').innerHTML=`<div><span style="color:var(--hot)">Plain, η = 0.05</span><b class="num">(${f(a[0],1)}, ${f(a[1],1)}) · loss ${f(L(...a),1)}</b></div><div><span style="color:var(--acc)">Momentum, η = 0.02</span><b class="num">(${f(m[0],1)}, ${f(m[1],1)}) · loss ${f(L(...m),1)}</b></div><div><span>Best possible</span><b class="num">(148, 5) · loss 45</b></div>`;}
 else $('g2res').innerHTML='<div><span>Press Run to draw both paths from (100, 0).</span></div>';
}
$('g2run').onclick=()=>{shown=true;draw()};$('g2reset').onclick=()=>{shown=false;draw()};draw();
'''

LESSON = dict(
    num=4, slug="04-gradient-descent", stage=1, stage_name="Math foundations", concept="optim",
    title="Gradient descent: how a model learns", short="Gradient descent",
    lede="A model starts out wrong. How does it get better on its own? You will measure how wrong a guess is, take one downhill step by hand, and watch the learning rate make training crawl, settle or blow up.",
    minutes=50, needs="needs Lesson 3",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB1, JS_LAB2],
    notebook="lesson-04-gradient-descent.ipynb",
    nb_intro="Now type it yourself. The notebook computes the loss and its slope for the rice data, runs gradient descent with four learning rates, fits price = w × kg + b with plain descent, momentum, mini-batches and Adam, and plots each path.",
    keyterms=[("loss", "loss"), ("mean-squared-error", "mean squared error"), ("gradient-descent", "gradient descent"), ("learning-rate", "learning rate"), ("momentum", "momentum"), ("mini-batch", "mini-batch"), ("epoch", "epoch"), ("adam", "Adam")],
    prev=("Lesson 3 · Derivatives", "The gradient this lesson walks down.", "../03-derivatives/"),
    next=("Lesson 5 · Probability", "Chance, distributions and Bayes’ rule.", "../05-probability/"),
    next_text="Next, Lesson 5: probability, the language a model uses when it is not sure.",
    read='<a href="../../sources/#src-mml">Mathematics for Machine Learning</a>, chapter 7, section 7.1 (optimisation using gradient descent, including momentum and stochastic gradient descent). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Loss, gradient descent, the learning rate, momentum, mini-batches and Adam on one page. Prints on one sheet.",
    key_aria="new weight equals old weight minus learning rate times slope of the loss",
    key=[(None, "w", "The weight", "after the step"), ("←", "w − η", "Step size", "the learning rate"), ("×", "dL/dw", "The slope", "of the loss at w")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A model’s <a href="../../../glossary/#loss">loss</a> measures how wrong it is. <a href="../../../glossary/#gradient-descent">Gradient descent</a> lowers it by stepping each weight a little against the gradient, over and over. The <a href="../../../glossary/#learning-rate">learning rate</a> sets the step size.</p>'),
     dict(h="Formulas", body='<table><tr><td>MSE loss</td><td class="eq">L = mean((prediction − actual)²)</td></tr><tr><td>Update</td><td class="eq">w ← w − η ∇L</td></tr><tr><td>Momentum</td><td class="eq">v ← β v + ∇L; w ← w − η v</td></tr><tr><td>Adam</td><td class="eq">w ← w − η m̂ / (√ŝ + ε)</td></tr><tr><td>Epoch</td><td>one pass over all examples</td></tr></table>'),
     dict(h="Rice example", body='<table><tr><td>Data</td><td>1, 2, 3, 4 kg → 150, 310, 440, 600</td></tr><tr><td>w = 100</td><td class="eq">loss 18,550, slope −745</td></tr><tr><td>One step, η 0.05</td><td class="eq">w = 137.25, loss ≈ 1,205</td></tr><tr><td>Bottom</td><td class="eq">w ≈ 149.67, loss ≈ 49.17</td></tr><tr><td>With bias</td><td class="eq">w = 148, b = 5, loss 45</td></tr></table>'),
     dict(h="Learning rate", body='<ul><li><b>Too small</b> (0.01): safe, slow.</li><li><b>About right</b> (0.05): reaches the bottom in a few steps.</li><li><b>Too big</b> (0.13): bounces across the valley.</li><li><b>Far too big</b> (0.14): each jump climbs higher; training blows up. Make η smaller.</li></ul>'),
     dict(h="What it means physically", body='<ul><li>Walking downhill in fog: feel the slope, step, repeat.</li><li>Momentum: a ball that builds up speed along a valley.</li><li>Mini-batch: a cheap, noisy estimate of the slope.</li><li>Stop when the loss on held-out data stops improving.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>k = np.array([1, 2, 3, 4.]); p = np.array([150, 310, 440, 600.])\nw, lr = 100.0, 0.05\nfor step in range(8):\n    slope = np.mean(2 * (w * k - p) * k)\n    w -= lr * slope        # 137.25, 146.56, ... -> 149.67</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the loss, one step by hand, "
          "the learning-rate lab, two weights with and without momentum, mini-batches and Adam. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The data and the loss\n\nRice receipts: 1 kg for 150 rupees, 2 kg for 310, 3 kg for 440, 4 kg for 600. Model: price = w × kg."),
 ("code", "kg = np.array([1, 2, 3, 4.0])\nprice = np.array([150, 310, 440, 600.0])\n\ndef loss(w):\n    return np.mean((w * kg - price) ** 2)          # mean squared error\n\ndef slope(w):\n    return np.mean(2 * (w * kg - price) * kg)     # dL/dw (Lesson 3)\n\nprint(\"errors at w = 100:\", 100 * kg - price)\nprint(\"loss at 100:\", loss(100), \"| slope at 100:\", slope(100))\nbest = (kg @ price) / (kg @ kg)\nprint(f\"lowest point: w = {best:.2f}, loss = {loss(best):.2f}\")"),
 ("md", "## 2. One step by hand"),
 ("code", "w, lr = 100.0, 0.05\nw_new = w - lr * slope(w)\nprint(f\"w = {w} - {lr} x ({slope(w)}) = {w_new}\")\nprint(f\"loss {loss(w):,.0f} -> {loss(w_new):,.1f}\")"),
 ("md", "## 3. The learning-rate lab\n\nEight steps with four learning rates."),
 ("code", "def descend(lr, steps=8, w=100.0):\n    ws = [w]\n    for _ in range(steps):\n        w = w - lr * slope(w)\n        ws.append(w)\n    return ws\n\nfor lr in [0.01, 0.05, 0.13, 0.14]:\n    ws = descend(lr)\n    print(f\"lr {lr:<5} w: {', '.join(f'{v:.2f}' for v in ws[:5])} ... {ws[-1]:.2f} | loss {loss(ws[-1]):,.1f}\")"),
 ("code", "def plot_lr(lr=0.05, steps=10):\n    ws = descend(lr, steps)\n    grid = np.linspace(60, 240, 300)\n    plt.figure(figsize=(5, 3.2))\n    plt.plot(grid, [loss(g) for g in grid], lw=3)\n    plt.plot(ws, [loss(v) for v in ws], \"o-\", color=\"crimson\", ms=4)\n    plt.xlim(55, 245); plt.ylim(0, 25000); plt.xlabel(\"w\"); plt.ylabel(\"loss\")\n    plt.title(f\"lr = {lr}: w ends at {ws[-1]:.2f}\"); plt.grid(alpha=.3); plt.show()\n\nwidgets.interact(plot_lr, lr=widgets.SelectionSlider(options=[0.01, 0.05, 0.13, 0.14], value=0.05), steps=(1, 30));"),
 ("md", "## 4. Two weights: price = w × kg + b\n\nPlain gradient descent against momentum, 60 steps each from (100, 0)."),
 ("code", "def grad2(t):\n    e = t[0] * kg + t[1] - price\n    return np.array([np.mean(2 * e * kg), np.mean(2 * e)])\n\ndef loss2(t):\n    return np.mean((t[0] * kg + t[1] - price) ** 2)\n\ndef run(lr, beta, steps=60):\n    t, v, path = np.array([100.0, 0.0]), np.zeros(2), []\n    for _ in range(steps):\n        path.append(t.copy())\n        v = beta * v + grad2(t)\n        t = t - lr * v\n    path.append(t.copy())\n    return np.array(path)\n\nbest = np.linalg.lstsq(np.c_[kg, np.ones(4)], price, rcond=None)[0]\nprint(\"best fit (w, b):\", best.round(2), \"loss\", round(loss2(best), 2))\nplain, mom = run(0.05, 0.0), run(0.02, 0.9)\nprint(\"plain    after 60:\", plain[-1].round(2), \"loss\", round(loss2(plain[-1]), 2))\nprint(\"momentum after 60:\", mom[-1].round(2), \"loss\", round(loss2(mom[-1]), 2))\n\nW, B = np.meshgrid(np.linspace(95, 190, 200), np.linspace(-8, 32, 200))\nZ = np.mean((W[..., None] * kg + B[..., None] - price) ** 2, axis=-1)\nplt.figure(figsize=(5, 3.6))\nplt.contour(W, B, Z, levels=[50, 65, 105, 195, 445, 1045, 2545], colors=\"lightgray\")\nplt.plot(*plain.T, \".-\", color=\"crimson\", label=\"plain, lr 0.05\")\nplt.plot(*mom.T, \".-\", color=\"navy\", label=\"momentum, lr 0.02\")\nplt.plot(*best, \"k*\", ms=12); plt.xlabel(\"w\"); plt.ylabel(\"b\"); plt.legend(); plt.show()"),
 ("md", "## 5. Mini-batches\n\nAt w = 100, each half of the data gives a different slope; their average is the full slope."),
 ("code", "for name, idx in [(\"batch 1 (1 kg, 2 kg)\", [0, 1]), (\"batch 2 (3 kg, 4 kg)\", [2, 3])]:\n    print(name, \"slope:\", np.mean(2 * (100 * kg[idx] - price[idx]) * kg[idx]))\nprint(\"full slope:\", slope(100))\n\nrng = np.random.default_rng(0)\nw = 100.0\nfor epoch in range(5):\n    for idx in rng.permutation(4).reshape(2, 2):          # 2 batches of 2 per epoch\n        w -= 0.05 * np.mean(2 * (w * kg[idx] - price[idx]) * kg[idx])\n    print(f\"epoch {epoch + 1}: w = {w:.2f}, loss = {loss(w):.2f}\")"),
 ("md", "## 6. Adam on the two-weight problem\n\nAdam keeps a running average of each weight's gradient (m) and of its square (s), and steps by m̂ / √ŝ."),
 ("code", "t = np.array([100.0, 0.0]); m = np.zeros(2); s = np.zeros(2)\nlr, b1, b2, eps = 2.0, 0.9, 0.999, 1e-8\nfor step in range(1, 501):\n    g = grad2(t)\n    m = b1 * m + (1 - b1) * g\n    s = b2 * s + (1 - b2) * g ** 2\n    mhat, shat = m / (1 - b1 ** step), s / (1 - b2 ** step)\n    t = t - lr * mhat / (np.sqrt(shat) + eps)\n    if step in (1, 10, 100, 500):\n        print(f\"step {step:>3}: (w, b) = {t.round(2)}, loss = {loss2(t):.2f}\")"),
 ("md", "Adam's learning rate here (2.0) is not comparable with plain descent's: Adam divides by the gradient's typical size, so η is roughly the size of each weight's step.\n\n## Try changing this\n\n- In section 3, find the largest learning rate that still settles (the edge is 2/15 ≈ 0.133 for this data).\n- In section 4, try momentum 0.5 and 0.99.\n- In section 5, use batches of 1 example. Is the path noisier?\n- In section 6, try `lr = 0.5` and `lr = 10`."),
]

F = "../lessons/04-gradient-descent/"
TERMS = [
 dict(id="loss", name="Loss", also="loss function, cost, error", defn="One number that says how wrong a model is on a set of examples. Training tries to make it small.",
      phys="The height of the hill in the fog: lower is better. For rice prices, the average squared error in rupees².", first=(F + "#fog", "Lesson 4 · 1 Downhill in fog"), rel=["mean-squared-error", "gradient-descent"]),
 dict(id="mean-squared-error", name="Mean squared error", also="MSE", defn="The average of the squared differences between predictions and true values. Squaring makes every error positive and punishes big misses more.",
      phys="Predicting 100 and 200 for prices of 150 and 310 gives errors −50 and −110, squares 2,500 and 12,100, MSE 7,300.", first=(F + "#loss", "Lesson 4 · 2 The loss"), rel=["loss"]),
 dict(id="gradient-descent", name="Gradient descent", also="GD, steepest descent", defn="Repeatedly move the weights a small step against the gradient of the loss: w ← w − η ∇L.",
      phys="Walking downhill in fog by feeling the slope; how almost every model in this course learns its weights.", first=(F + "#fog", "Lesson 4 · 1 Downhill in fog"), rel=["gradient", "learning-rate", "loss"]),
 dict(id="learning-rate", name="Learning rate", also="η, eta, step size", defn="The number that scales each gradient-descent step. Too small is slow; too big bounces or blows up.",
      phys="The length of your stride on the foggy hill: tiny steps take forever, huge leaps jump over the valley.", first=(F + "#step", "Lesson 4 · 3 One step"), rel=["gradient-descent"]),
 dict(id="momentum", name="Momentum", also="heavy ball", defn="Keep a running total of recent gradients (v ← β v + ∇L) and step along it, so consistent directions build up speed.",
      phys="A ball rolling down a long valley picks up speed instead of creeping.", first=(F + "#two", "Lesson 4 · 5 Two weights"), rel=["gradient-descent", "adam"]),
 dict(id="mini-batch", name="Mini-batch", also="batch, stochastic gradient descent (SGD)", defn="A small random subset of the training examples used to estimate the gradient for one step.",
      phys="Tasting a spoonful instead of the whole pot: cheaper and close enough.", first=(F + "#batch", "Lesson 4 · 6 Mini-batches"), rel=["epoch", "gradient-descent"]),
 dict(id="epoch", name="Epoch", also="pass", defn="One full pass through all the training examples, usually made of many mini-batch steps.",
      phys="Reading every page of the textbook once.", first=(F + "#batch", "Lesson 4 · 6 Mini-batches"), rel=["mini-batch"]),
 dict(id="adam", name="Adam", also="adaptive moment estimation", defn="An optimiser that combines momentum with a separate step size for each weight, scaled by how big that weight’s gradients usually are.",
      phys="The default way modern networks are trained. It keeps two extra numbers per weight, which costs memory.", first=(F + "#meaning", "Lesson 4 · 7 Real world"), rel=["momentum", "gradient-descent"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l04_yt.py"))
