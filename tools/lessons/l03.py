"""Lesson 3 · Derivatives, the chain rule and the gradient. Numbers recomputed in the notebook."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="rate", toc="Rate of change", h2="How fast is it changing?", body=f'''
  <p>You ride your motorbike at a steady 40 km/h. After 1 hour you have gone 40 km, after 2 hours 80 km. Distance grows by 40 for every hour: that 40 is a <b>rate of change</b>, how much the output moves when the input moves by 1.</p>
  <p>On a graph of distance against time, a steady rate is a straight line, and the rate is its <a href="{G}slope">slope</a>: rise ÷ run. From (1 h, 40 km) to (3 h, 120 km) the rise is 80 km and the run is 2 h, so the slope is 80 ÷ 2 = 40 km/h.</p>
  <div class="keybox"><div><h3>Slope in one line</h3><p>slope = (change in output) ÷ (change in input). Positive: going up. Zero: flat. Negative: going down.</p></div>
   <table class="ktab"><thead><tr><th></th><th>rise</th><th>run</th><th>slope</th></tr></thead><tbody><tr><th>bike</th><td>80 km</td><td>2 h</td><td>40</td></tr><tr><th>flat road</th><td>0 m</td><td>100 m</td><td>0</td></tr><tr><th>downhill</th><td>−5 m</td><td>100 m</td><td>−0.05</td></tr></tbody></table></div>
  {quizbox("q1")}'''))

S.append(dict(id="zoom", toc="Zoom in", h2="Zoom in on a curve: the derivative", body=f'''
  <p>Most things do not change at a steady rate. Take f(x) = x², the area of a square with side x. Going from side 3 to side 4 adds 7 to the area, but going from 1 to 2 adds only 3: the curve gets steeper as x grows.</p>
  <p>So we ask for the slope <b>at one point</b>. The trick: take a tiny step h, measure the slope across it, and make the step smaller and smaller. Try it.</p>
  <div class="lab2">
   <svg id="zm" class="fig2" viewBox="0 0 380 300" role="img" aria-label="The curve y = x squared with a short line across a small step and the tangent line"></svg>
   <div>
    <div class="ctl"><label for="zx">Point x</label><input id="zx" type="range" min="0.5" max="4" step="0.5" value="3"><output id="zxo">3</output></div>
    <div class="ctl"><label for="zh">Step size h</label><input id="zh" type="range" min="0" max="3" step="1" value="0"><output id="zho">1</output></div>
    <div class="res" id="zres" aria-live="polite"></div>
   </div>
  </div>
  <div class="scroll-x"><table class="wtab" style="max-width:560px"><thead><tr><th>step h</th><th>f(3 + h) − f(3)</th><th>÷ h = slope</th></tr></thead><tbody>
   <tr><td>1</td><td>16 − 9 = 7</td><td>7</td></tr><tr><td>0.1</td><td>9.61 − 9 = 0.61</td><td>6.1</td></tr><tr><td>0.01</td><td>9.0601 − 9 = 0.0601</td><td>6.01</td></tr><tr><td>0.001</td><td>9.006001 − 9 = 0.006001</td><td>6.001</td></tr></tbody></table></div>
  <p>The slopes settle on <b>6</b>. That limit is the <a href="{G}derivative">derivative</a> of f at 3, written f′(3) = 6 or df/dx = 6. In words: near side 3, growing the side by a tiny amount grows the area about 6 times as much. The line that touches the curve with that slope is the <a href="{G}tangent">tangent</a>.</p>
  <div class="note"><p><b>What a derivative means physically:</b> the rate at this instant. Your speedometer shows the derivative of distance with respect to time; a thermometer’s trend arrow shows the derivative of temperature.</p></div>'''))

S.append(dict(id="rules", toc="Shortcut rules", h2="Three shortcut rules", body=f'''
  <p>Shrinking h by hand works but is slow. For the curves in this course three rules do almost all the work:</p>
  <div class="cols">
   <div><h3>Power rule</h3><div class="eq">xⁿ → n·xⁿ⁻¹</div><p>x² → 2x, so at x = 3 the slope is 6, matching the table. x³ → 3x². A constant number on its own has slope 0, and x has slope 1.</p></div>
   <div><h3>Constant times</h3><div class="eq">c·f(x) → c·f′(x)</div><p>3x² → 3 × 2x = 6x. Making something 3 times bigger makes its change 3 times bigger.</p></div>
   <div><h3>Sum</h3><div class="eq">f + g → f′ + g′</div><p>3x² + 2x → 6x + 2. At x = 1 that is 8: check it with a tiny step, (f(1.0001) − f(1)) ÷ 0.0001 ≈ 8.0003.</p></div>
  </div>
  {quizbox("q2")}'''))

STEP = stepper_html("chsteps", "Worked example: a chain of two steps",
    "y = (2x + 1)². Inside, u = 2x + 1; outside, y = u². At x = 1, how fast does y change? Press Play, or use Back and Next.",
    "Step-through of the chain rule for y = (2x + 1) squared", "0 0 440 230")
S.append(dict(id="chain", toc="Chain rule", h2="The chain rule: changes passing along a chain", body=f'''
  <p>Three gears in a row: gear A turns gear B twice as fast, and gear B turns gear C three times as fast. How fast does C turn compared with A? 2 × 3 = 6 times. When one change feeds the next, <b>the rates multiply</b>. That is the <a href="{G}chain-rule">chain rule</a>.</p>
  {STEP}
  <h3 class="fh">Now the same thing as a formula</h3>
  <div class="eq">dy/dx = dy/du × du/dx</div>
  <p>For y = (2x + 1)²: dy/du = 2u and du/dx = 2, so dy/dx = 2u × 2 = 4(2x + 1). At x = 1 that is 12, and a tiny step agrees: ((2×1.001 + 1)² − 9) ÷ 0.001 ≈ 12.004.</p>
  <div class="note"><p><b>Why this matters for AI:</b> a neural network is a long chain of small steps. The chain rule, run backwards from the answer to every weight, is <b>backpropagation</b> (Lesson 20). The forward pass and backward pass in this example are the same pattern at tiny size.</p></div>
  {quizbox("q3")}'''))

S.append(dict(id="partial", toc="Many inputs", h2="Many inputs: partial derivatives", body=f'''
  <p>Most outputs depend on several inputs. A room heater’s bill depends on the temperature you set and the hours it runs. A <a href="{G}partial-derivative">partial derivative</a> asks how the output changes when <b>one</b> input moves and the others are held still.</p>
  <p>Take f(x, y) = x² + 3y. Hold y still and only the x² part changes: ∂f/∂x = 2x. Hold x still and only 3y changes: ∂f/∂y = 3. At (x, y) = (2, 1): ∂f/∂x = 4 and ∂f/∂y = 3. The curly ∂ just means “partial”: the other inputs are frozen.</p>
  <div class="note"><p><b>A layer from Lesson 2:</b> the overheating score is s = 0.5·t + 0·v + 0.3·a − 1. How does s change if the first weight w₁ = 0.5 moves? ∂s/∂w₁ = t, the temperature reading, which was 2.</p>
  <p>So nudging w₁ from 0.5 to 0.51 raises the score by 0.01 × 2 = 0.02, from 0.30 to 0.32. <b>The partial derivative of a dot product with respect to a weight is the matching input.</b> Lesson 4 uses exactly this to learn weights.</p></div>'''))

S.append(dict(id="gradient", toc="The gradient", h2="The gradient: an arrow pointing uphill", body=f'''
  <p>Put all the partial derivatives in a list and you have a vector, the <a href="{G}gradient">gradient</a>, written ∇f (say “grad f”):</p>
  <div class="eq">∇f = (∂f/∂x, ∂f/∂y)</div>
  <p>Picture f as the height of a hill. Standing at a point, ∇f is an arrow that points in the <b>steepest uphill direction</b>, and its length (Lesson 1) says how steep it is. Water runs the opposite way, along −∇f. Click or drag on the map: the bowl here is f(x, y) = x² + 2y², lowest at the centre.</p>
  <div class="lab2">
   <svg id="gm" class="fig2" viewBox="0 0 320 320" role="img" aria-label="A contour map of a bowl with the gradient arrow at the chosen point"></svg>
   <div class="res" id="gres" aria-live="polite"></div>
  </div>
  <p>At (2, 1): ∂f/∂x = 2x = 4 and ∂f/∂y = 4y = 4, so ∇f = (4, 4), length √32 ≈ 5.66. The arrow is always at right angles to the contour line through the point, because along a contour the height does not change at all.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where derivatives work every day", body=f'''
  <div class="ex">
   <div><h3>Speed and acceleration</h3><p>Speed is the derivative of distance; acceleration is the derivative of speed. A drone’s controller (Stage 8) reacts to both.</p></div>
   <div><h3>Fuel through a chain</h3><p>Litres per km × rupees per litre = rupees per km: the chain rule in your pocket. At 0.025 L/km and, say, 270 rupees per litre, each km costs 6.75 rupees.</p></div>
   <div><h3>Sensitivity</h3><p>How much does a circuit’s output voltage shift when one resistor drifts? That partial derivative tells an engineer which part to buy in a tighter tolerance.</p></div>
   <div><h3>Hill maps</h3><p>Contour lines on a hiking map are lines of equal height. The steepest climb crosses them at right angles: the gradient.</p></div>
   <div><h3>Learning</h3><p>A model’s error depends on thousands or billions of weights. The gradient of the error says how each weight should move to lower it. Lesson 4 walks downhill with it.</p></div>
  </div>'''))

S.append(dict(id="why", toc="Why", num=False, fold=True, h2="Why the power rule is true", body='''
  <p>For f(x) = x², expand (x + h)² = x² + 2xh + h². So the slope across a step h is ((x + h)² − x²) ÷ h = (2xh + h²) ÷ h = 2x + h. As h shrinks to 0, that becomes 2x.</p>
  <p>At x = 3 the steps 1, 0.1, 0.01 gave 7, 6.1, 6.01: exactly 6 + h. The same expansion for x³ gives 3x² + 3xh + h², which shrinks to 3x². Chapter 5 of the free MML book proves the general rule.</p>'''))

ROUTE = [("Slopes", "Sections 1–3 · rate of change, the derivative, three rules", ["rate", "zoom", "rules"]),
         ("Chains", "Section 4 · one worked example of the chain rule", ["chain"]),
         ("Many inputs", "Sections 5–6 · partial derivatives and the gradient", ["partial", "gradient"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A tank fills from 20 L to 50 L in 6 minutes at a steady rate. What is the slope?", ["5 L per minute", "30 L", "6 minutes", "8.3 L per minute"], 0, "Rise ÷ run = (50 − 20) ÷ 6 = 30 ÷ 6 = 5 L per minute.",
   [None, "30 L is the rise. Divide it by the run, 6 minutes.", "6 minutes is the run. Slope is rise ÷ run.", "That divides 50 by 6. Use the change, 50 − 20 = 30."]],
  ["A road drops 3 m over 60 m. Its slope is…", ["+0.05", "−0.05", "−20", "0"], 1, "−3 ÷ 60 = −0.05: negative because it goes down.",
   ["It goes down, so the sign is negative.", None, "That is 60 ÷ 3, upside down. Slope is rise ÷ run.", "Zero would be a flat road."]],
 ],
 "q2": [
  ["What is the derivative of x³?", ["3x³", "3x²", "x²", "x³ ÷ 3"], 1, "Power rule: bring the 3 down, lower the power by 1: 3x².",
   ["Lower the power by 1, from 3 to 2: 3x².", None, "Bring the 3 down in front as well: 3x².", "That divides by the power. Bring the 3 down and multiply: 3x²."]],
  ["f(x) = 3x² + 2x. What is f′(2)?", ["14", "16", "12", "8"], 0, "f′(x) = 6x + 2, so f′(2) = 12 + 2 = 14.",
   [None, "That is f(2) = 12 + 4. The question asks for the slope, f′(2) = 6×2 + 2.", "That forgets the + 2 from the 2x term.", "8 is the slope at x = 1, not x = 2."]],
 ],
 "q3": [
  ["Gear A turns B 3 times as fast, and B turns C 4 times as fast. C turns how many times as fast as A?", ["7", "12", "4/3", "1"], 1, "Rates along a chain multiply: 3 × 4 = 12.",
   ["Rates in a chain multiply, they do not add.", None, "That divides. Each gear speeds the next up, so multiply.", "The gears change the speed at each step."]],
  ["y = u² and u = 2x + 1. At x = 1 (so u = 3), what is dy/dx?", ["6", "18", "12", "9"], 2, "dy/du = 2u = 6 and du/dx = 2; multiply: 12.",
   ["6 is only dy/du. Multiply by du/dx = 2.", "That multiplies dy/du = 6 by u = 3. Multiply by du/dx = 2 instead.", None, "9 is the value of y, not how fast it changes."]],
 ],
 "final": [
  ["What does the derivative f′(x) tell you?", ["The value of f at the point x", "How fast f changes at x", "The area under f up to x", "Where f crosses zero"], 1, "It is the slope at that point: the rate of change right there.",
   ["That is f(x) itself.", None, "Areas are a different tool (integrals). The derivative is a slope.", "Zeros are where f(x) = 0, not where it changes."]],
  ["For f(x) = x², the slope across a step from 3 to 3.1 is 6.1. What is the exact slope at 3?", ["6.1", "6", "9", "3"], 1, "As the step shrinks the slopes go 7, 6.1, 6.01, … → 6 = 2 × 3.",
   ["That is across a step of 0.1. Shrink the step: it approaches 6.", None, "9 is f(3), the height, not the slope.", "Power rule: 2x, so 2 × 3 = 6."]],
  ["The derivative of 5x² is…", ["10x", "5x", "2x", "10x²"], 0, "Constant times power rule: 5 × 2x = 10x.",
   [None, "Bring the power 2 down too: 5 × 2x.", "The 5 stays in front: 5 × 2x = 10x.", "The power drops by one, from 2 to 1: 10x."]],
  ["y = (3x + 2)². Using the chain rule, dy/dx is…", ["2(3x + 2)", "6(3x + 2)", "3(3x + 2)²", "9x"], 1, "Outside 2u times inside 3: 2(3x + 2) × 3 = 6(3x + 2).",
   ["That forgets to multiply by the inside rate, 3.", None, "That keeps the square. The outside rate of u² is 2u.", "That only differentiates part of it. Use outside rate × inside rate."]],
  ["f(x, y) = x² + 3y. What is ∂f/∂y?", ["2x", "3", "2x + 3", "x²"], 1, "Hold x still: only 3y changes, at rate 3.",
   ["That is ∂f/∂x.", None, "That adds both partials. ∂f/∂y holds x still.", "x² does not change when only y moves."]],
  ["The gradient ∇f at a point is…", ["a single number giving the slope", "an arrow pointing steepest uphill", "an arrow pointing steepest downhill", "the lowest point of the surface"], 1, "A vector of partial derivatives that points steepest uphill; its length is the steepness.",
   ["It has one number per input, so it is a vector.", None, "Downhill is −∇f, the opposite way.", "The lowest point is where the gradient is zero."]],
  ["For a score s = w₁t + w₂v + b, what is ∂s/∂w₁?", ["w₁", "t", "b", "1"], 1, "Only w₁t changes when w₁ moves, at rate t: the matching input.",
   ["The weight’s own value does not matter for its rate; the input it multiplies does.", None, "The bias does not change with w₁.", "That would be ∂s/∂b."]],
  ["Why do neural networks need the chain rule?", ["To multiply the weight matrices together", "To trace the error back through every step", "To keep the numbers from growing too large", "To pick a good learning rate for each layer"], 1, "A network is a long chain of steps, and backpropagation is the chain rule applied backwards through it, so the error reaches every weight.",
   ["Matrix multiply is Lesson 2. The chain rule traces changes through the steps.", None, "It is about rates through a chain, not sizes.", "The learning rate is chosen separately (Lesson 4)."]],
 ],
}

JS_ZOOM = r'''
const $=id=>document.getElementById(id),svg=$('zm'),f=AM.fmt,H=[1,0.5,0.1,0.01];
const X=x=>40+x*72,Y=y=>270-y*12.4;
function upd(){
 const x=+$('zx').value,h=H[+$('zh').value],fx=x*x,fh=(x+h)*(x+h),sl=(fh-fx)/h,t=2*x;
 $('zxo').textContent=x;$('zho').textContent=h;
 let p='';for(let u=0;u<=4.5;u+=0.05)p+=(p?'L':'M')+X(u).toFixed(1)+' '+Y(u*u).toFixed(1);
 let g='';for(let i=0;i<=4;i++)g+=`<line x1="${X(i)}" y1="20" x2="${X(i)}" y2="270" class="gr"/><text x="${X(i)}" y="288" text-anchor="middle" class="mut">${i}</text>`;
 for(let v=0;v<=20;v+=5)g+=`<line x1="40" y1="${Y(v)}" x2="365" y2="${Y(v)}" class="gr"/><text x="32" y="${Y(v)+4}" text-anchor="end" class="mut">${v}</text>`;
 const tl=(u)=>fx+t*(u-x), sec=(u)=>fx+sl*(u-x);
 g+=`<line x1="${X(Math.max(0,x-1.2))}" y1="${Y(tl(Math.max(0,x-1.2)))}" x2="${X(Math.min(4.5,x+1.2))}" y2="${Y(tl(Math.min(4.5,x+1.2)))}" class="ink" stroke-width="1.5" stroke-dasharray="5 4"/>`;
 g+=`<path d="${p}" fill="none" class="acc" stroke-width="3"/>`;
 g+=`<line x1="${X(x-0.4)}" y1="${Y(sec(x-0.4))}" x2="${X(x+h+0.4)}" y2="${Y(sec(x+h+0.4))}" class="hot" stroke-width="2.5"/>`;
 g+=`<circle cx="${X(x)}" cy="${Y(fx)}" r="5" class="fink"/><circle cx="${X(x+h)}" cy="${Y(fh)}" r="5" class="fhot"/>`;
 svg.innerHTML=g;
 $('zres').innerHTML=`<div><span>Slope across the step (red)</span><b class="big">${f(sl,h<0.05?3:2)}</b><span class="num">(${f(fh,4)} − ${f(fx,2)}) ÷ ${h}</span></div><div><span>Exact slope 2x (dashed tangent)</span><b class="big">${f(t,0)}</b><span class="num">the gap is h = ${h}</span></div>`;
}
AM.sliders(['zx','zh'],upd);
'''

JS_CHAIN = r'''
const S=[
 ['Start with x','x = 1 goes in at the left.','x = 1'],
 ['Inside step','u = 2x + 1 = 3. This step’s rate: du/dx = 2 (u grows twice as fast as x).','u = 2×1 + 1 = <mark>3</mark>, du/dx = 2'],
 ['Outside step','y = u² = 9. This step’s rate: dy/du = 2u = 6.','y = 3² = <mark>9</mark>, dy/du = 2×3 = 6'],
 ['Walk back from y','Start at the answer with rate 1 (y changes as fast as itself).','dy/dy = 1'],
 ['Back through the square','Multiply by the outside rate, 6.','1 × 6 = <mark>6</mark>'],
 ['Back through 2x + 1','Multiply by the inside rate, 2. That is dy/dx.','6 × 2 = <mark>12</mark> = dy/dx'],
 ['Check with a tiny step','Move x from 1 to 1.001 and see how much y moves.','(3.002² − 9) ÷ 0.001 = 0.012004 ÷ 0.001 ≈ <mark>12.004</mark>'],
];
const bx=[30,165,300],lab=['x','u','y'],val=[1,3,9],op=['×2 +1','square'];
function draw(st){
 let h=`<defs><marker id="cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" class="fink"/></marker><marker id="cmh" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" class="fhot"/></marker></defs>`;
 const shown=[st>=0,st>=1,st>=2];
 bx.forEach((x,i)=>{h+=`<rect x="${x}" y="70" width="110" height="64" rx="12" style="fill:var(--bg2);stroke:var(--line2)"/><text x="${x+55}" y="96" text-anchor="middle" class="mut">${lab[i]}</text><text x="${x+55}" y="122" text-anchor="middle" style="font:700 20px var(--f-mono)">${shown[i]?val[i]:'?'}</text>`});
 op.forEach((o,i)=>{const a=bx[i]+110,b=bx[i+1];h+=`<line x1="${a+2}" y1="90" x2="${b-4}" y2="90" class="ink" stroke-width="2" marker-end="url(#cm)"/><text x="${(a+b)/2}" y="60" text-anchor="middle" style="font:600 13px var(--f-mono)">${o}</text>`;
  if(st>=1+i)h+=`<text x="${(a+b)/2}" y="78" text-anchor="middle" class="mut" style="font-size:12px">rate ${i?'6':'2'}</text>`;});
 if(st>=3){const back=[[bx[2]+55,'1'],[bx[1]+55,st>=4?'6':''],[bx[0]+55,st>=5?'12':'']];
  if(st>=4)h+=`<path d="M${bx[2]+20} 150 Q ${(bx[1]+bx[2])/2+55} 190 ${bx[1]+90} 150" fill="none" class="hot" stroke-width="2" marker-end="url(#cmh)"/>`;
  if(st>=5)h+=`<path d="M${bx[1]+20} 150 Q ${(bx[0]+bx[1])/2+55} 190 ${bx[0]+90} 150" fill="none" class="hot" stroke-width="2" marker-end="url(#cmh)"/>`;
  back.forEach(([x,t])=>{if(t)h+=`<text x="${x}" y="168" text-anchor="middle" class="fhot" style="font:700 15px var(--f-mono)">${t}</text>`});
  h+=`<text x="10" y="220" class="mut">backward: multiply the rates, from the answer to the input</text>`;}
 else h+=`<text x="10" y="220" class="mut">forward: compute the value at each step</text>`;
 return h;
}
AM.stepper('chsteps',{steps:S,draw});
'''

JS_GRAD = r'''
const $=id=>document.getElementById(id),svg=$('gm'),f=AM.fmt;
const S=48,O=160,X=x=>O+x*S,Y=y=>O-y*S,iX=px=>(px-O)/S,iY=py=>(O-py)/S;
let p=[2,1];
function draw(){
 let h=`<defs><marker id="ga" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" class="fhot"/></marker><marker id="gd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" class="facc"/></marker></defs>`;
 [1,2,4,6,9,12,16].forEach(c=>{h+=`<ellipse cx="${O}" cy="${O}" rx="${Math.sqrt(c)*S}" ry="${Math.sqrt(c/2)*S}" fill="none" class="gr" style="stroke:var(--line2)"/>`;if(c<=9)h+=`<text x="${O+Math.sqrt(c)*S+3}" y="${O-3}" class="mut" style="font-size:12px">${c}</text>`});
 h+=`<line x1="0" y1="${O}" x2="320" y2="${O}" class="ax" opacity=".5"/><line x1="${O}" y1="0" x2="${O}" y2="320" class="ax" opacity=".5"/>`;
 const g=[2*p[0],4*p[1]],k=0.18;
 h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(p[0]+g[0]*k)}" y2="${Y(p[1]+g[1]*k)}" class="hot" stroke-width="3" marker-end="url(#ga)"/>`;
 h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(p[0]-g[0]*k)}" y2="${Y(p[1]-g[1]*k)}" class="acc" stroke-width="3" stroke-dasharray="6 4" marker-end="url(#gd)"/>`;
 h+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="6" class="fink"/><text x="8" y="16" class="mut" style="font-size:12px">click or drag · red ∇f uphill · blue dashed downhill</text>`;
 svg.innerHTML=h;
 $('gres').innerHTML=`<div><span>Point (x, y)</span><b class="num">(${f(p[0],1)}, ${f(p[1],1)})</b></div><div><span>Height f = x² + 2y²</span><b class="num">${f(p[0]*p[0]+2*p[1]*p[1],2)}</b></div><div><span>Gradient ∇f = (2x, 4y)</span><b class="num" style="color:var(--hot)">(${f(g[0],1)}, ${f(g[1],1)})</b></div><div><span>Steepness, the length of ∇f</span><b class="num">${f(Math.hypot(...g),2)}</b></div>`;
}
function at(e){const r=svg.getBoundingClientRect(),q=e.touches?e.touches[0]:e;p=[Math.round(iX((q.clientX-r.left)*320/r.width)*10)/10,Math.round(iY((q.clientY-r.top)*320/r.height)*10)/10];p=p.map(v=>Math.max(-3,Math.min(3,v)));draw()}
let down=false;svg.addEventListener('pointerdown',e=>{down=true;at(e)});svg.addEventListener('pointermove',e=>{if(down)at(e)});addEventListener('pointerup',()=>down=false);
draw();
'''

LESSON = dict(
    num=3, slug="03-derivatives", stage=1, stage_name="Math foundations", concept="calculus",
    title="Derivatives, the chain rule and the gradient", short="Derivatives",
    lede="If you nudge one weight in a network a tiny bit, how much does the answer change? You will measure slopes by zooming in, multiply rates along a chain, and meet the gradient: the arrow that tells a model which way to change.",
    minutes=50, needs="needs Lessons 1 and 2",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_ZOOM, JS_CHAIN, JS_GRAD],
    notebook="lesson-03-derivatives.ipynb",
    nb_intro="Now type it yourself. The notebook measures slopes with shrinking steps, checks the shortcut rules, walks the chain-rule example forward and backward, computes partial derivatives of the Lesson 2 layer, and draws gradient arrows on a contour map.",
    keyterms=[("slope", "slope"), ("derivative", "derivative"), ("tangent", "tangent"), ("chain-rule", "chain rule"), ("partial-derivative", "partial derivative"), ("gradient", "gradient")],
    prev=("Lesson 2 · Matrices", "The layer whose weights we now learn to adjust.", "../02-matrices/"),
    next=("Lesson 4 · Gradient descent", "Walk downhill on the error, one step at a time.", "../04-gradient-descent/"),
    next_text="Next, Lesson 4: gradient descent, where the gradient from this lesson tells a model which way to change its weights, one small step at a time.",
    read='<a href="../../sources/#src-mml">Mathematics for Machine Learning</a>, chapter 5, sections 5.1 to 5.3 (differentiation, partial derivatives, gradients). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Slopes, derivatives, the chain rule, partial derivatives and the gradient on one page. Prints on one sheet.",
    key_aria="dy over dx equals dy over du times du over dx",
    key=[(None, "dy/dx", "The whole rate", "how fast the end changes with the start"), ("=", "dy/du", "Outside rate", "the last step"), ("×", "du/dx", "Inside rate", "the first step")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#derivative">derivative</a> is the slope at one point: how fast the output changes when the input moves a tiny bit. Rates along a chain multiply (the <a href="../../../glossary/#chain-rule">chain rule</a>). With many inputs, the partial derivatives form the <a href="../../../glossary/#gradient">gradient</a>, an arrow pointing steepest uphill.</p>'),
     dict(h="Rules", body='<table><tr><td>Slope</td><td class="eq">rise ÷ run</td></tr><tr><td>Derivative</td><td class="eq">f′(x) ≈ (f(x+h) − f(x)) ÷ h, h tiny</td></tr><tr><td>Power</td><td class="eq">xⁿ → n xⁿ⁻¹</td></tr><tr><td>Constant</td><td class="eq">c f → c f′ · a number alone → 0</td></tr><tr><td>Sum</td><td class="eq">f + g → f′ + g′</td></tr><tr><td>Chain</td><td class="eq">dy/dx = dy/du · du/dx</td></tr></table>'),
     dict(h="Worked numbers", body='<table><tr><td>x² at 3</td><td class="eq">steps 7, 6.1, 6.01 → 6</td></tr><tr><td>3x² + 2x at 1</td><td class="eq">6x + 2 = 8</td></tr><tr><td>(2x+1)² at 1</td><td class="eq">2u · 2 = 6 · 2 = 12</td></tr><tr><td>x² + 3y</td><td class="eq">∂/∂x = 2x, ∂/∂y = 3</td></tr><tr><td>x² + 2y² at (2,1)</td><td class="eq">∇f = (4, 4), length 5.66</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li><b>Derivative:</b> the speedometer reading, the rate right now.</li><li><b>Chain rule:</b> gears in a row; rates multiply.</li><li><b>Partial:</b> change one input, freeze the rest.</li><li><b>Gradient:</b> steepest uphill arrow on a hill map; water flows along −∇f.</li><li><b>For a weight:</b> ∂(w·x + b)/∂wⱼ = xⱼ, the matching input.</li></ul>'),
     dict(h="Watch out", body='<ul><li>f′(x) is a slope, not a height: for x² at 3, f = 9 but f′ = 6.</li><li>Rates in a chain multiply, they do not add.</li><li>The gradient points uphill; to lower an error, step the other way.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>f = lambda x: x**2\nh = 1e-3\n(f(3 + h) - f(3)) / h          # 6.001: a numerical derivative\ng = lambda x, y: x**2 + 2*y**2\ngrad = (2*2, 4*1)                # ∇g at (2, 1) = (4, 4)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: rate of change, "
          "zooming in to a derivative, the shortcut rules, the chain rule forward and backward, partial derivatives and the gradient. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Rate of change\n\nSlope = rise ÷ run. A bike at 40 km/h: from (1 h, 40 km) to (3 h, 120 km)."),
 ("code", "rise, run = 120 - 40, 3 - 1\nprint(\"slope:\", rise / run, \"km per hour\")"),
 ("md", "## 2. Zoom in: the derivative\n\nf(x) = x². Measure the slope across smaller and smaller steps h at x = 3."),
 ("code", "f = lambda x: x ** 2\nfor h in [1, 0.1, 0.01, 0.001, 1e-6]:\n    print(f\"h = {h:<8} slope = {(f(3 + h) - f(3)) / h:.6f}\")"),
 ("md", "The slopes settle on 6. Plot the curve, a step line and the tangent. Move the sliders."),
 ("code", "def zoom(x=3.0, h=1.0):\n    xs = np.linspace(0, 4.5, 200)\n    slope = (f(x + h) - f(x)) / h\n    plt.figure(figsize=(4.5, 3.4))\n    plt.plot(xs, f(xs), lw=3, label=\"f(x) = x²\")\n    plt.plot(xs, f(x) + 2 * x * (xs - x), \"k--\", lw=1, label=f\"tangent, slope {2 * x:.2f}\")\n    plt.plot(xs, f(x) + slope * (xs - x), \"r\", lw=1.5, label=f\"step line, slope {slope:.3f}\")\n    plt.scatter([x, x + h], [f(x), f(x + h)], c=[\"k\", \"r\"], zorder=3)\n    plt.ylim(-2, 21); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.show()\n\nwidgets.interact(zoom, x=(0.5, 4.0, 0.5), h=widgets.SelectionSlider(options=[1.0, 0.5, 0.1, 0.01], value=1.0));"),
 ("md", "## 3. The shortcut rules\n\nCheck each rule against a tiny step. `numeric` measures the slope; the rule gives it exactly."),
 ("code", "def numeric(fun, x, h=1e-6):\n    return (fun(x + h) - fun(x - h)) / (2 * h)    # a step on both sides is more accurate\n\nprint(\"x**3 at 2:      numeric\", round(numeric(lambda x: x**3, 2), 4), \"| rule 3x² =\", 3 * 2**2)\nprint(\"3x²+2x at 1:    numeric\", round(numeric(lambda x: 3*x**2 + 2*x, 1), 4), \"| rule 6x+2 =\", 6 * 1 + 2)\nprint(\"3x²+2x at 2:    numeric\", round(numeric(lambda x: 3*x**2 + 2*x, 2), 4), \"| rule 6x+2 =\", 6 * 2 + 2)"),
 ("md", "## 4. The chain rule, forward then backward\n\ny = (2x + 1)². Forward: compute each value. Backward: multiply the local rates from the answer back to x."),
 ("code", "x = 1.0\nu = 2 * x + 1          # inside step\ny = u ** 2             # outside step\ndu_dx = 2\ndy_du = 2 * u\nprint(f\"forward:  x = {x}, u = {u}, y = {y}\")\nrate = 1.0             # dy/dy\nrate *= dy_du; print(\"back through the square: \", rate)\nrate *= du_dx; print(\"back through 2x + 1:     \", rate, \"= dy/dx\")\nprint(\"check with a tiny step:  \", ((2 * 1.001 + 1) ** 2 - 9) / 0.001)"),
 ("md", "## 5. Partial derivatives\n\nf(x, y) = x² + 3y. Move one input at a time."),
 ("code", "fxy = lambda x, y: x**2 + 3*y\nh = 1e-6\nprint(\"df/dx at (2, 1):\", round((fxy(2 + h, 1) - fxy(2, 1)) / h, 4), \"(rule 2x = 4)\")\nprint(\"df/dy at (2, 1):\", round((fxy(2, 1 + h) - fxy(2, 1)) / h, 4), \"(rule 3)\")"),
 ("md", "The Lesson 2 layer: the overheating score s = 0.5·t + 0·v + 0.3·a − 1. The partial derivative with respect to a weight is the matching input."),
 ("code", "readings = np.array([2.0, 5.0, 1.0])\nw = np.array([0.5, 0.0, 0.3]); b = -1.0\ns = lambda w: w @ readings + b\nprint(\"score:\", round(s(w), 4))\nfor j in range(3):\n    w2 = w.copy(); w2[j] += 0.01\n    print(f\"nudge w{j+1} by 0.01 -> score changes by {s(w2) - s(w):.4f} = 0.01 x input {readings[j]}\")"),
 ("md", "## 6. The gradient on a hill map\n\nf(x, y) = x² + 2y². The gradient (2x, 4y) points uphill and crosses the contours at right angles."),
 ("code", "xs = np.linspace(-3, 3, 200)\nXg, Yg = np.meshgrid(xs, xs)\nZ = Xg**2 + 2 * Yg**2\nplt.figure(figsize=(4.2, 4.2))\nplt.contour(Xg, Yg, Z, levels=[1, 2, 4, 6, 9, 12, 16], cmap=\"Blues\")\nfor (px, py) in [(2, 1), (-1, 1), (1, -1.5), (-2.5, -0.5)]:\n    gx, gy = 2 * px, 4 * py\n    plt.arrow(px, py, 0.15 * gx, 0.15 * gy, color=\"crimson\", width=0.03)\n    print(f\"at ({px}, {py}): gradient ({gx}, {gy}), steepness {np.hypot(gx, gy):.2f}\")\nplt.gca().set_aspect(\"equal\"); plt.title(\"red arrows: gradient, uphill\"); plt.show()"),
 ("md", "## Try changing this\n\n- In section 2, try x = 1 and x = 4: does the settled slope equal 2x each time?\n- In section 3, check the derivative of `x**4` at 1 against the power rule.\n- In section 4, change x to 2. What should dy/dx be? (4(2x + 1) = 20.)\n- In section 6, change the bowl to `Xg**2 + Yg**2`. What happens to the arrows?"),
]

F = "../lessons/03-derivatives/"
TERMS = [
 dict(id="slope", name="Slope", also="rate of change, gradient of a line", defn="Rise ÷ run: how much the output changes for each unit the input changes. Positive goes up, zero is flat, negative goes down.",
      phys="A speed in km/h, a road’s steepness, litres per minute filling a tank.", first=(F + "#rate", "Lesson 3 · 1 Rate of change"), rel=["derivative"]),
 dict(id="derivative", name="Derivative", also="f′(x), df/dx, rate of change at a point", defn="The slope of a curve at one point: the limit of (f(x + h) − f(x)) ÷ h as the step h shrinks to zero. For x², it is 2x.",
      phys="The rate right now: the speedometer reading as the derivative of distance, a thermometer’s trend.", first=(F + "#zoom", "Lesson 3 · 2 Zoom in"), rel=["slope", "tangent", "chain-rule"]),
 dict(id="tangent", name="Tangent", also="tangent line", defn="The straight line that touches a curve at one point with the same slope as the curve there.",
      phys="The direction a car would go if the road stopped curving at that point.", first=(F + "#zoom", "Lesson 3 · 2 Zoom in"), rel=["derivative"]),
 dict(id="chain-rule", name="Chain rule", also="dy/dx = dy/du · du/dx", defn="When one change feeds the next, the rates multiply: the rate of y with respect to x is the outside rate times the inside rate.",
      phys="Gears in a row; litres per km times rupees per litre. Run backwards through a network, it is backpropagation.", first=(F + "#chain", "Lesson 3 · 4 Chain rule"), rel=["derivative", "gradient"]),
 dict(id="partial-derivative", name="Partial derivative", also="∂f/∂x", defn="The rate of change of a many-input function when one input moves and the others are held still.",
      phys="How a heating bill changes with the thermostat setting while the hours stay the same; how a score changes when one weight moves.", first=(F + "#partial", "Lesson 3 · 5 Many inputs"), rel=["derivative", "gradient"]),
 dict(id="gradient", name="Gradient", also="∇f, grad f", defn="The vector of all partial derivatives. It points in the steepest uphill direction, and its length is how steep.",
      phys="On a hill map, the steepest climb, crossing contour lines at right angles. Water flows along −∇f; a model learns by stepping along −∇ of its error.", first=(F + "#gradient", "Lesson 3 · 6 The gradient"), rel=["partial-derivative", "vector", "chain-rule"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l03_yt.py"))
