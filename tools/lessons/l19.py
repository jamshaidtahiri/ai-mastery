"""Lesson 19 · The neuron and its activations. Every number recomputed in the notebook (and /home/user/s4/l19calc.py).
Worked neuron: x = (0.6, 0.9), w = (2, -1.5), b = 0.4 -> z = 1.2 - 1.35 + 0.4 = 0.25; sigmoid 0.562, tanh 0.245, ReLU 0.25, GELU 0.150.
Table z = -2..2: sigmoid .119 .269 .5 .731 .881; tanh -.964 -.762 0 .762 .964; ReLU 0 0 0 1 2; GELU -.045 -.159 0 .841 1.955.
Sigmoid slope at most 0.25 (at z = 0); tanh slope at most 1.
Stacked linear: A = [[1,2],[0,1]], B = [[3,0],[1,1]] -> BA = [[3,6],[1,3]]; (BA)(1,1) = B(A(1,1)) = (9, 4).
XOR: h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1), y = h1 - 2 h2 -> 0, 1, 1, 0.
Parameters: 784->128: 100,480; 128->10: 1,290; total 101,770 = 407,080 bytes in float32.
Edge corner, measured Dec 24 2026 on the course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, NumPy 2.5.3 with OpenBLAS), medians:
784->128 ReLU layer, one input 6.6-7.9 us; 256 inputs 0.25-0.28 ms; ReLU 0.40 ms per million float32, sigmoid 1.6 ms, tanh 0.43-0.59 ms (two runs)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="neuron", toc="One neuron", h2="A neuron: a weighted vote, then a bend", body=f'''
  <p>Lesson 8 built logistic regression: multiply each input by a weight, add them up with a bias, and squash the total with the sigmoid. That is exactly one artificial <a href="{G}neuron">neuron</a>. Every neural network, from a drone’s obstacle detector to a large language model, is made of millions of these small units. This stage takes them apart and puts them back together.</p>
  <p>A neuron does two things:</p>
  <div class="eq">z = w₁x₁ + w₂x₂ + … + b = <b>w · x + b</b> &nbsp;&nbsp;then&nbsp;&nbsp; output = f(z)</div>
  <p>The first part is the dot product from Lesson 1 plus a <a href="{G}bias">bias</a>. The second part, f, is the <a href="{G}activation-function">activation function</a>: a bend applied to the total.</p>
  <h3>Worked example: should the drone take off?</h3>
  <p>Two inputs: battery charge x₁ = 0.6 (60%) and wind x₂ = 0.9 (in tens of km/h, so 9 km/h). Charge counts for take-off, wind against it: w₁ = 2, w₂ = −1.5. The bias b = 0.4 is how willing the neuron is before looking at anything.</p>
  <ul class="work">
   <li>Weighted sum: 2 × 0.6 + (−1.5) × 0.9 + 0.4 = 1.2 − 1.35 + 0.4 = <b>0.25</b></li>
   <li>With the sigmoid: 1 ÷ (1 + e<sup>−0.25</sup>) = <b>0.562</b>, a weak yes</li>
   <li>With ReLU, which keeps positive totals and turns negative ones into 0: <b>0.25</b></li>
  </ul>
  <p><b>Physical meaning.</b> The weights say how much each input counts and in which direction; the bias says how easily the neuron says yes; the activation decides how the answer grows. It is a committee that adds up weighted votes and then applies a rule to the total.</p>
  {quizbox("q1")}'''))

S.append(dict(id="activations", toc="Activation functions", h2="The common bends", body=f'''
  <p>Four activations do almost all the work in modern networks. Here is what each gives for the same totals z:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>z</th><th>−2</th><th>−1</th><th>0</th><th>1</th><th>2</th><th>shape</th></tr></thead><tbody>
   <tr><th>sigmoid 1 ÷ (1 + e<sup>−z</sup>)</th><td>0.119</td><td>0.269</td><td>0.5</td><td>0.731</td><td>0.881</td><td>S-curve from 0 to 1</td></tr>
   <tr><th>tanh</th><td>−0.964</td><td>−0.762</td><td>0</td><td>0.762</td><td>0.964</td><td>S-curve from −1 to 1</td></tr>
   <tr><th><a href="{G}relu">ReLU</a> max(0, z)</th><td>0</td><td>0</td><td>0</td><td>1</td><td>2</td><td>flat, then a straight line</td></tr>
   <tr><th>GELU</th><td>−0.045</td><td>−0.159</td><td>0</td><td>0.841</td><td>1.955</td><td>a smooth ReLU</td></tr>
  </tbody></table></div>
  <p>Sigmoid and tanh flatten out at both ends. ReLU never flattens on the right and is the cheapest to compute: one comparison. GELU is the smooth version used inside transformers (Stage 6).</p>
  <p>What matters for learning is the <b>slope</b> of each bend, because Lesson 20 passes slopes backwards through the network. The sigmoid’s slope is never more than <b>0.25</b> (at z = 0), and almost 0 far out on either side. ReLU’s slope is exactly 1 for any positive z. That one fact is a big reason ReLU took over: signals and slopes pass through it without shrinking.</p>
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The activation lab", h2="Try it: bend a neuron", body='''
  <p>This is one neuron with one input x. Pick an activation, then move the weight and the bias. The solid curve is the output f(w x + b) for x from −4 to 4; the dashed curve is its slope, how fast the output changes as x changes.</p>
  <div class="lab2">
   <div><svg id="ac" class="fig2" viewBox="0 0 360 260" role="img" aria-label="Output and slope of one neuron for inputs from minus 4 to 4"></svg></div>
   <div>
    <div class="btns" id="acf" role="group" aria-label="Activation function"></div>
    <div class="ctl"><label for="acw">Weight w</label><input id="acw" type="range" min="-3" max="3" step="0.1" value="1"><output id="acwo">1</output></div>
    <div class="ctl"><label for="acb">Bias b</label><input id="acb" type="range" min="-3" max="3" step="0.1" value="0"><output id="acbo">0</output></div>
    <div class="res" id="acres" aria-live="polite"></div>
   </div>
  </div>
  <p>Try the sigmoid with w = 3: the output jumps from 0 to 1 over a short stretch, almost a switch. A larger weight makes a sharper decision; the bias slides where it happens (at x = −b ÷ w). Now pick ReLU with b = −2: for every x below 2 the output is 0 and so is the slope. A neuron stuck there learns nothing, which is why it is called a <b>dead ReLU</b>.</p>'''))

XSTEP = stepper_html("xorsteps", "Worked example: two bends solve XOR",
    "XOR is 1 when exactly one input is 1. Press Play, or use Back and Next.",
    "Step-through of a two-neuron network computing XOR on the four corners of the unit square", "0 0 420 280")
S.append(dict(id="why", toc="Why bends matter", h2="Why the bend matters: stacking needs it", body=f'''
  <p>Without the activation, a neuron is only w · x + b, a straight-line rule. Stacking such layers does not help. Two layers that multiply by matrices A and then B are the same as one layer that multiplies by the single matrix BA (Lesson 2):</p>
  <div class="mathrow"><span>B(A x) = (BA) x</span></div>
  <p>With A = [[1, 2], [0, 1]] and B = [[3, 0], [1, 1]], BA = [[3, 6], [1, 3]], and for x = (1, 1) both ways give (9, 4). A hundred linear layers are still one straight-line rule. The bend between layers is what lets depth build curves and corners.</p>
  <p>The classic test is <b>XOR</b>: output 1 when exactly one of two inputs is 1. No single straight line separates (1, 0) and (0, 1) from (0, 0) and (1, 1), so no single neuron can do it. Two ReLU neurons in a <a href="{G}hidden-layer">hidden layer</a> can:</p>
  {XSTEP}
  <p>The hidden neurons turned the inputs into new features: “at least one is on” and “both are on”. The output neuron then needs only a straight-line rule on those features. That is what hidden layers do in every network: build features that make the final decision simple.</p>'''))

S.append(dict(id="layer", toc="A layer is a matrix", h2="A layer is a matrix, a network is a stack", body=f'''
  <p>Put many neurons side by side, each with its own weights, all reading the same inputs. Their weights form the rows of a matrix W, their biases a vector b, and the whole <a href="{G}layer">layer</a> is one line:</p>
  <div class="eq">h = f(W x + b)</div>
  <p>The activation is applied to each number separately. A network feeds one layer’s output into the next: x → h₁ → h₂ → … → output.</p>
  <h3>Worked example: counting what must be stored</h3>
  <p>A small digit reader takes a 28 × 28 image, 784 numbers, into a layer of 128 neurons, then 10 outputs, one per digit.</p>
  <ul class="work">
   <li>First layer: 784 × 128 weights + 128 biases = <b>100,480</b> <a href="{G}parameter">parameters</a></li>
   <li>Second layer: 128 × 10 + 10 = <b>1,290</b></li>
   <li>Total 101,770 numbers. Stored as 32-bit floats, 4 bytes each: 407,080 bytes, about <b>0.4 MB</b></li>
  </ul>
  <p>The first layer also costs 784 × 128 = 100,352 multiply-adds per image. Parameters set the memory; multiply-adds set the time. Both grow with width × width, which is why a layer twice as wide costs about four times as much.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: what one layer costs", body='''
  <div class="note edge">
  <p><b>Measured, not estimated.</b> On the machine that built this course (a cloud virtual machine, Intel Xeon at 2.10 GHz, 4 cores, NumPy 2.5.3 with OpenBLAS), on Dec 24 2026, the median of many runs, over two separate runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what</th><th>time</th></tr></thead><tbody>
   <tr><td>784 → 128 ReLU layer, one input</td><td>7 to 8 µs</td></tr>
   <tr><td>the same layer, 256 inputs at once</td><td>0.25 to 0.28 ms (about 1 µs each)</td></tr>
   <tr><td>ReLU on a million numbers</td><td>0.40 ms</td></tr>
   <tr><td>sigmoid on a million numbers</td><td>1.6 ms</td></tr>
   <tr><td>tanh on a million numbers</td><td>0.4 to 0.6 ms</td></tr>
  </tbody></table></div>
  <p>Two lessons for small hardware. Batching inputs together is six to eight times cheaper per input here, because the processor reuses each weight many times while it is in fast memory. And ReLU is about four times cheaper than the sigmoid, which needs an exponential for every number.</p>
  <p>A Raspberry Pi or a microcontroller will be slower, and the gaps between the rows can differ; the notebook times the same things on whatever machine runs it, so measure on your own board before trusting any number here.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where single neurons and small layers work", body='''
  <div class="ex">
   <div><h3>Feature detectors</h3><p>In a vision network each neuron of the first layers lights up for one pattern, an edge at one angle or a patch of one colour. Later neurons combine them into parts and objects (Stage 5).</p></div>
   <div><h3>Gates inside language models</h3><p>The feed-forward part of every transformer block is two layers with a GELU between them. Most of a model’s parameters sit there (Stage 6).</p></div>
   <div><h3>On a microcontroller</h3><p>A network of a few small layers fits in tens of kilobytes and reads a sensor, for example spotting a wake word or a motor that vibrates wrongly.</p></div>
   <div><h3>Control</h3><p>A drone’s learned controller is often a two-layer network mapping its state (angles, rates) to motor commands, small enough to run hundreds of times a second (Stage 8).</p></div>
  </div>'''))

S.append(dict(id="approx", toc="Any curve from bends", num=False, fold=True, h2="Any curve from enough bends", body='''
  <p>One ReLU neuron draws a hinge: flat, then a straight line. Add a few hinges with different bias values and weights, and the sum is a bent line that can follow any curve as closely as you like, given enough hinges. The same works for sigmoids, which add up to staircases.</p>
  <p>This is the <b>universal approximation</b> idea: one hidden layer that is wide enough can imitate any reasonable function. It says nothing about how many neurons that takes or how to find their weights; in practice deeper, narrower networks need far fewer neurons, and Lesson 20 shows how the weights are found.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · one neuron, and its activations", ["neuron", "activations"]),
         ("Play with it", "Section 3 · the activation lab", ["lab"]),
         ("Build up", "Sections 4–6 · why bends matter, layers, the edge corner", ["why", "layer", "edge"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A neuron has w = (2, −1.5), b = 0.4 and receives x = (0.6, 0.9). Its weighted sum z is…", ["0.25", "1.2", "0.562", "−0.15"], 0, "2 × 0.6 − 1.5 × 0.9 + 0.4 = 0.25.",
   [None, "That is only the first input’s part.", "That is the sigmoid of z, not z.", "That leaves out the bias."]],
  ["In a neuron, the bias…", ["is the input with the largest weight", "shifts how easily it says yes", "is the activation function itself", "is the neuron’s final output"], 1, "It is added to the weighted sum whatever the inputs are, so it shifts how easily the neuron says yes.",
   ["Inputs come with their own weights.", None, "The activation comes after the sum.", "The output comes after the activation."]],
 ],
 "q2": [
  ["The largest slope the sigmoid ever has is…", ["1", "0.25", "0.5", "it has no largest slope"], 1, "At z = 0: σ(0)(1 − σ(0)) = 0.5 × 0.5.",
   ["That is ReLU’s slope for positive z.", None, "That is the sigmoid’s value at 0, not its slope.", "It is greatest at z = 0."]],
  ["Why is ReLU so popular in deep networks?", ["It outputs probabilities", "Cheap, and slope 1 when positive", "It is smooth everywhere", "It never outputs zero"], 1, "One comparison, and its slope is 1 for every positive input, so signals pass back without shrinking.",
   ["Its outputs are not limited to 0 to 1.", None, "It has a corner at 0; GELU is the smooth one.", "It outputs 0 for every negative input."]],
 ],
 "q3": [
  ["A layer takes 64 inputs into 32 neurons. How many parameters does it have?", ["2,048", "2,080", "96", "64"], 1, "64 × 32 weights + 32 biases.",
   ["That leaves out the 32 biases.", None, "That adds the sizes instead of multiplying.", "That is only the inputs."]],
  ["Two layers with no activation between them are…", ["always better than one layer", "one layer in disguise", "impossible to train at all", "the same as adding a ReLU"], 1, "B(Ax) = (BA)x: the same as one layer with the product matrix, still a straight-line rule.",
   ["They add nothing a single layer could not do.", None, "They train, but gain nothing.", "ReLU adds the bend they lack."]],
 ],
 "final": [
  ["What does a single neuron compute?", ["w · x + b, then an activation", "The largest of its inputs", "A probability table over inputs", "The distance between two inputs"], 0, "A weighted sum of its inputs plus a bias, passed through an activation f.",
   [None, "That is a max, not a neuron.", "That is a Bayesian network part.", "That is k-NN’s idea."]],
  ["With x = (0.6, 0.9), w = (2, −1.5) and b = 0.4, ReLU gives…", ["0.25", "0", "0.562", "1"], 0, "z = 0.25 is positive, so ReLU keeps it.",
   [None, "ReLU gives 0 only for negative z.", "That is the sigmoid.", "ReLU does not cap at 1."]],
  ["Which activation outputs values between −1 and 1?", ["ReLU", "sigmoid", "tanh", "GELU"], 2, "tanh(±∞) = ±1.",
   ["ReLU has no upper limit.", "The sigmoid goes from 0 to 1.", None, "GELU has no upper limit either."]],
  ["Why can no single neuron compute XOR?", ["XOR needs negative weights", "No straight line splits them", "XOR has too many inputs", "Neurons cannot output 0"], 1, "One neuron draws one straight boundary, and no straight line separates (1, 0) and (0, 1) from (0, 0) and (1, 1).",
   ["Negative weights are allowed.", None, "It has only two.", "They can, with the right bias."]],
  ["In the XOR network, the hidden neuron h₂ = ReLU(x₁ + x₂ − 1) is 1 only when…", ["exactly one input is 1", "both inputs are 1", "both inputs are 0", "always"], 1, "1 + 1 − 1 = 1; any other corner gives 0 or less.",
   ["Then x₁ + x₂ − 1 = 0.", None, "Then it is −1, and ReLU gives 0.", "Three corners give 0."]],
  ["A 784 → 128 layer stored in 32-bit floats needs about…", ["100 KB", "0.4 MB", "4 MB", "128 bytes"], 1, "100,480 numbers × 4 bytes ≈ 402 KB.",
   ["That counts one byte per number.", None, "That is ten times too much.", "That is only the number of neurons."]],
  ["A neuron with sigmoid sits at z = 6. Its slope is about 0.0025. What does that mean for learning?", ["It learns fastest at that point", "It learns very slowly", "It outputs exactly 0 there", "Nothing: slope does not matter"], 1, "Changes to its weights barely change its output: a flat bend passes almost no signal back (Lesson 20).",
   ["The sigmoid is steepest at 0.", None, "It outputs about 0.998.", "The slope sets how fast it learns."]],
  ["On the course machine, 256 inputs through a 784 → 128 layer took about 0.25 ms, one input 7 to 8 µs. Why is the batch cheaper per input?", ["Batches use fewer of the weights", "Each weight is reused while in fast memory", "The batch skips the activation step", "It is a measuring error that varies"], 1, "Each weight is reused for many inputs while it sits in fast memory: about 1 µs per input instead of 7 or 8.",
   ["The weights are the same.", None, "Every input still gets the activation.", "The gap repeats run after run."]],
 ],
}

XOR = r'''
const PX=x=>60+x*150,PY=y=>230-y*150;
function grid(f,lab){let h='';for(let i=0;i<28;i++)for(let j=0;j<28;j++){const x=-0.2+i*1.4/28,y=-0.2+j*1.4/28,v=f(x,y);
 h+=`<rect x="${PX(x)}" y="${PY(y+1.4/28)}" width="${150*1.4/28+0.6}" height="${150*1.4/28+0.6}" style="fill:${v>0.5?'var(--acc)':'var(--hot)'};opacity:${Math.min(0.45,0.12+Math.abs(v-0.5)*0.25)}"/>`}return h}
function pts(lab){const P=[[0,0,0],[1,0,1],[0,1,1],[1,1,0]];let h='';
 P.forEach(([x,y,t],k)=>{h+=`<circle cx="${PX(x)}" cy="${PY(y)}" r="11" style="fill:${t?'var(--acc)':'var(--hot)'};stroke:var(--bg);stroke-width:2"/>`;
  if(lab)h+=`<text x="${PX(x)+(x?16:-16)}" y="${PY(y)+(y?-14:24)}" text-anchor="${x?'start':'end'}" style="font:600 12px var(--f-mono);fill:var(--ink)">${lab[k]}</text>`});return h}
function axes(){return `<path d="M${PX(-0.2)} ${PY(0)}H${PX(1.25)}M${PX(0)} ${PY(-0.2)}V${PY(1.25)}" style="stroke:var(--line);stroke-width:1.5"/><text x="${PX(1.25)}" y="${PY(0)+18}" text-anchor="end" style="font:600 12px var(--f-body);fill:var(--mute)">x₁</text><text x="${PX(0)-8}" y="${PY(1.2)}" text-anchor="end" style="font:600 12px var(--f-body);fill:var(--mute)">x₂</text>`}
const R=z=>Math.max(0,z);
const XS=[
 ['The task','Blue corners should give 1, red corners 0.','XOR(0,0) = 0 · XOR(1,0) = 1 · XOR(0,1) = 1 · XOR(1,1) = 0',()=>axes()+pts(['0','1','1','0'])],
 ['One line fails','Any straight line leaves at least one corner on the wrong side.','one neuron = one straight boundary',()=>axes()+`<path d="M${PX(-0.2)} ${PY(0.7)}L${PX(0.7)} ${PY(-0.2)}" style="stroke:var(--ink);stroke-width:2;stroke-dasharray:6 5"/>`+pts(['0','1','1','0'])+`<text x="${PX(1.25)}" y="${PY(1.22)}" text-anchor="end" style="font:600 12px var(--f-body);fill:var(--mute)">(1, 1) lands with the blue corners</text>`],
 ['Hidden h₁','h₁ = ReLU(x₁ + x₂): how many inputs are on.','h₁ = 0, 1, 1, 2',()=>axes()+grid((x,y)=>R(x+y)/2,0)+pts(['h₁=0','h₁=1','h₁=1','h₁=2'])],
 ['Hidden h₂','h₂ = ReLU(x₁ + x₂ − 1): on only when both are on.','h₂ = 0, 0, 0, 1',()=>axes()+grid((x,y)=>R(x+y-1),0)+pts(['h₂=0','h₂=0','h₂=0','h₂=1'])],
 ['Output','y = h₁ − 2 h₂. The regions now follow XOR.','<mark>y = 0, 1, 1, 0: all four right</mark>',()=>axes()+grid((x,y)=>R(x+y)-2*R(x+y-1),0)+pts(['y=0','y=1','y=1','y=0'])],
];
AM.stepper('xorsteps',{steps:XS.map(s=>[s[0],s[1],s[2]]),draw:st=>XS[st][3]()});
'''

LAB = r'''
const $=id=>document.getElementById(id);
const sg=z=>1/(1+Math.exp(-z)),th=z=>Math.tanh(z),ge=z=>0.5*z*(1+Math.tanh(Math.sqrt(2/Math.PI)*(z+0.044715*z*z*z)));
const F={step:['step',z=>z>=0?1:0,z=>0],sigmoid:['sigmoid',sg,z=>sg(z)*(1-sg(z))],tanh:['tanh',th,z=>1-th(z)**2],relu:['ReLU',z=>Math.max(0,z),z=>z>0?1:0],
 gelu:['GELU',ge,z=>{const h=1e-4;return (ge(z+h)-ge(z-h))/(2*h)}]};
let act='sigmoid';
const X=x=>40+(x+4)*38,Y=y=>200-y*40;
$('acf').innerHTML=Object.keys(F).map(k=>`<button data-k="${k}" aria-pressed="${k===act}">${F[k][0]}</button>`).join('');
$('acf').querySelectorAll('button').forEach(b=>b.onclick=()=>{act=b.dataset.k;$('acf').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
const fmt=v=>(Math.abs(v)<5e-4?0:v).toFixed(3);
function draw(){const w=+$('acw').value,b=+$('acb').value;$('acwo').textContent=w;$('acbo').textContent=b;const [nm,f,d]=F[act];
 let h='';for(let gx=-4;gx<=4;gx++)h+=`<line x1="${X(gx)}" y1="${Y(-1.5)}" x2="${X(gx)}" y2="${Y(4.5)}" style="stroke:var(--line);stroke-width:${gx?0.6:1.4}"/><text x="${X(gx)}" y="${Y(-1.5)+16}" text-anchor="middle" style="font:500 12px var(--f-mono);fill:var(--mute)">${gx}</text>`;
 for(let gy=-1;gy<=4;gy++)h+=`<line x1="${X(-4)}" y1="${Y(gy)}" x2="${X(4)}" y2="${Y(gy)}" style="stroke:var(--line);stroke-width:${gy?0.6:1.4}"/><text x="${X(-4)-6}" y="${Y(gy)+4}" text-anchor="end" style="font:500 12px var(--f-mono);fill:var(--mute)">${gy}</text>`;
 const clip=v=>Math.max(-1.5,Math.min(4.5,v));let p='',q='';
 for(let i=0;i<=320;i++){const x=-4+i*8/320,z=w*x+b;p+=(i?'L':'M')+X(x).toFixed(1)+' '+Y(clip(f(z))).toFixed(1);q+=(i?'L':'M')+X(x).toFixed(1)+' '+Y(clip(w*d(z))).toFixed(1)}
 h+=`<path d="${q}" style="fill:none;stroke:var(--acc);stroke-width:2;stroke-dasharray:6 4"/><path d="${p}" style="fill:none;stroke:var(--hot);stroke-width:3"/>`;
 h+=`<text x="${X(4)}" y="${Y(4.5)+12}" text-anchor="end" style="font:600 12px var(--f-body);fill:var(--hot)">output</text><text x="${X(4)}" y="${Y(4.5)+28}" text-anchor="end" style="font:600 12px var(--f-body);fill:var(--acc)">slope (dashed)</text>`;
 const z1=w*1+b;h+=`<circle cx="${X(1)}" cy="${Y(clip(f(z1)))}" r="5" style="fill:var(--ink)"/>`;
 $('ac').innerHTML=h;
 $('acres').innerHTML=`<div><span>At x = 1: z = w + b</span><b class="num">${fmt(z1)}</b></div><div><span>Output f(z)</span><b class="num">${fmt(f(z1))}</b></div><div><span>Slope at x = 1</span><b class="num">${fmt(w*d(z1))}</b></div>`;}
['acw','acb'].forEach(i=>$(i).oninput=draw);draw();
'''

LESSON = dict(
    num=19, slug="19-neuron", stage=4, stage_name="Neural networks and PyTorch", concept="neuron",
    title="The neuron and its activations", short="The neuron and its activations",
    lede="Every neural network is built from one small unit: a weighted vote followed by a bend. You will compute a neuron by hand, compare the four common bends, see why stacking needs them by solving XOR with two neurons, count what a layer stores, and measure what it costs on a processor.",
    minutes=45, needs="needs Lessons 1, 2 and 8",
    sections=S, route=ROUTE, quiz=QUIZ, js=[XOR, LAB],
    notebook="lesson-19-neuron.ipynb",
    nb_intro="Now type it yourself. The notebook computes the take-off neuron, tabulates and plots the four activations and their slopes, shows that two linear layers collapse into one, builds the XOR network, counts parameters, and times a layer and the activations on your own machine.",
    keyterms=[("neuron", "neuron"), ("activation-function", "activation function"), ("relu", "ReLU"), ("hidden-layer", "hidden layer"), ("parameter", "parameter")],
    prev=("Lesson 18 · Game search and MCTS", "The end of Stage 3.", "../18-game-search-mcts/"),
    next=("Lesson 20 · Backpropagation by hand", "How a network finds its weights.", "../20-backprop/"),
    next_text="Next, Lesson 20: backpropagation, the chain rule run backwards through the network, which is how every weight learns which way to move.",
    read='<a href="../../sources/#src-slp3">Jurafsky &amp; Martin, Speech and Language Processing</a>, chapter 6, Neural Networks, sections 6.1 to 6.3 (units, the XOR problem, feedforward networks). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="One neuron, the four common activations and their slopes, why layers need a bend, and what a layer costs. Prints on one sheet.",
    key_aria="output equals f of w dot x plus b",
    key=[(None, "output", "What it says", "after the bend"), ("=", "f( w · x + b )", "Weighted vote", "then the activation")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#neuron">neuron</a> adds up weighted inputs plus a bias, then applies an <a href="../../../glossary/#activation-function">activation function</a>. A <a href="../../../glossary/#layer">layer</a> is many neurons: h = f(Wx + b). Without the bend, stacked layers collapse into one straight-line rule.</p>'),
     dict(h="Activations at z = −2, 0, 2", body='<table><tr><td>sigmoid</td><td class="eq">0.119 · 0.5 · 0.881</td></tr><tr><td>tanh</td><td class="eq">−0.964 · 0 · 0.964</td></tr><tr><td><a href="../../../glossary/#relu">ReLU</a></td><td class="eq">0 · 0 · 2</td></tr><tr><td>GELU</td><td class="eq">−0.045 · 0 · 1.955</td></tr><tr><td>max slope</td><td>sigmoid 0.25 · tanh 1 · ReLU 1</td></tr></table>'),
     dict(h="Worked numbers", body='<table><tr><td>Take-off neuron</td><td class="eq">z = 0.25 · σ 0.562</td></tr><tr><td>XOR</td><td class="eq">h₁ − 2h₂ → 0, 1, 1, 0</td></tr><tr><td>784 → 128</td><td class="eq">100,480 parameters</td></tr><tr><td>784 → 128 → 10</td><td class="eq">101,770 · 0.4 MB</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>Weights: how much each input counts, and which way.</li><li>Bias: how easily the neuron says yes.</li><li>Hidden layers build new features that make the final decision simple.</li></ul>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz, NumPy: 784 → 128 layer ≈ 7 to 8 µs per input alone, ≈ 1 µs in a batch of 256.</li><li>ReLU ≈ 4 × cheaper than sigmoid.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Sigmoid and tanh go flat far from 0: slow learning.</li><li>A ReLU whose total is always negative is dead.</li><li>Parameters grow as width × width.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>import numpy as np\nrelu = lambda z: np.maximum(z, 0)\nW, b = np.random.randn(128, 784) * 0.05, np.zeros(128)\nh = relu(W @ x + b)            # one layer: matrix, bias, bend</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It uses only NumPy and matplotlib, so it runs in the browser lab too. "
          "It follows the lesson: one neuron, the activations, why the bend matters, XOR, counting parameters, and timing on your machine. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. One neuron by hand\n\nBattery 0.6, wind 0.9 (tens of km/h); weights 2 and −1.5; bias 0.4."),
 ("code", "x = np.array([0.6, 0.9]); w = np.array([2.0, -1.5]); b = 0.4\nz = w @ x + b\nsigmoid = lambda z: 1 / (1 + np.exp(-z))\nrelu = lambda z: np.maximum(z, 0)\ngelu = lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))\nprint(f\"z = {z:.2f} | sigmoid {sigmoid(z):.3f} | tanh {np.tanh(z):.3f} | ReLU {relu(z):.2f} | GELU {gelu(z):.3f}\")"),
 ("md", "## 2. The four activations and their slopes"),
 ("code", "zs = np.array([-2, -1, 0, 1, 2.0])\nfor name, f in [(\"sigmoid\", sigmoid), (\"tanh\", np.tanh), (\"ReLU\", relu), (\"GELU\", gelu)]:\n    print(f\"{name:>8}:\", \" \".join(f\"{v:7.3f}\" for v in f(zs)))\n\nzz = np.linspace(-4, 4, 401)\nslope = lambda f: np.gradient(f(zz), zz)          # numerical slope\nfig, ax = plt.subplots(1, 2, figsize=(10, 3.4))\nfor name, f in [(\"sigmoid\", sigmoid), (\"tanh\", np.tanh), (\"ReLU\", relu), (\"GELU\", gelu)]:\n    ax[0].plot(zz, f(zz), label=name); ax[1].plot(zz, slope(f), label=name)\nax[0].set_title(\"output\"); ax[1].set_title(\"slope\"); ax[0].legend(); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3)\nplt.show()\nprint(\"largest sigmoid slope:\", round(float(slope(sigmoid).max()), 4))"),
 ("md", "## 3. Without a bend, two layers are one"),
 ("code", "A = np.array([[1, 2], [0, 1]]); B = np.array([[3, 0], [1, 1]]); v = np.array([1, 1])\nprint(\"B @ (A @ v) =\", B @ (A @ v), \"| (B @ A) @ v =\", (B @ A) @ v, \"| B @ A =\", (B @ A).tolist())"),
 ("md", "## 4. XOR with two hidden ReLU neurons"),
 ("code", "X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])\nW1 = np.array([[1, 1], [1, 1]]); b1 = np.array([0, -1])     # h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1)\nw2 = np.array([1, -2]);            b2 = 0                   # y = h1 - 2 h2\nH = relu(X @ W1.T + b1); y = H @ w2 + b2\nfor xi, hi, yi in zip(X, H, y):\n    print(f\"x = {xi} -> h = {hi} -> y = {yi}\")"),
 ("code", "g = np.linspace(-0.2, 1.2, 141); gx, gy = np.meshgrid(g, g)\nyy = relu(gx + gy) - 2 * relu(gx + gy - 1)\nplt.figure(figsize=(4, 4)); plt.contourf(gx, gy, yy > 0.5, levels=1, alpha=.3, cmap=\"coolwarm_r\")\nplt.scatter(X[:, 0], X[:, 1], c=[0, 1, 1, 0], cmap=\"coolwarm_r\", s=200, edgecolor=\"k\"); plt.title(\"XOR regions from two neurons\"); plt.show()"),
 ("md", "## 5. Counting parameters and memory"),
 ("code", "def params(sizes):\n    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))\nfor sizes in [(784, 128), (128, 10), (784, 128, 10), (64, 32)]:\n    p = params(sizes); print(f\"{sizes}: {p:,} parameters = {p * 4:,} bytes in float32\")"),
 ("md", "## 6. Edge corner: time it on this machine\n\nThe lesson’s numbers come from the course machine. These are yours. In the browser lab Python runs as WebAssembly and will be slower; on a small board, slower again."),
 ("code", "import time, platform\ndef median_time(f, n):\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\nrng = np.random.default_rng(0)\nW = rng.standard_normal((128, 784)).astype(np.float32); bb = np.zeros(128, np.float32)\nx1 = rng.standard_normal(784).astype(np.float32); xb = rng.standard_normal((784, 256)).astype(np.float32)\nprint(\"machine:\", platform.machine(), platform.processor() or \"\", \"| NumPy\", np.__version__)\none = median_time(lambda: relu(W @ x1 + bb), 500); batch = median_time(lambda: relu(W @ xb + bb[:, None]), 50)\nprint(f\"784->128 layer: one input {one * 1e6:.1f} us | 256 inputs {batch * 1e3:.2f} ms = {batch / 256 * 1e6:.2f} us each\")\nv = rng.standard_normal(1_000_000).astype(np.float32)\nfor name, f in [(\"ReLU\", relu), (\"sigmoid\", sigmoid), (\"tanh\", np.tanh)]:\n    print(f\"{name:>8} on a million numbers: {median_time(lambda: f(v), 20) * 1e3:.2f} ms\")"),
 ("md", "## Try changing this\n\n- In section 1, find a wind value that makes the take-off neuron’s z exactly 0. What does the sigmoid say there?\n- Change the XOR output weights to `w2 = [1, -1]`. Which corner goes wrong, and why?\n- In section 6, time a 784 → 1024 layer. Is it about eight times slower than 784 → 128?"),
]

F = "../lessons/19-neuron/"
TERMS = [
 dict(id="activation-function", name="Activation function", also="activation, non-linearity", defn="The bend a neuron applies to its weighted sum, such as the sigmoid, tanh, ReLU or GELU. Without it, any stack of layers is equivalent to a single straight-line rule.",
      phys="The rule a committee applies to its vote total: a sharp yes or no (step), a confidence (sigmoid), or “only if positive” (ReLU).", first=(F + "#neuron", "Lesson 19 · 1 One neuron"), rel=["neuron", "relu", "sigmoid"]),
 dict(id="relu", name="ReLU", also="rectified linear unit, max(0, z)", defn="The activation max(0, z): zero for negative totals, the total itself for positive ones. Its slope is 1 for every positive input, and it costs one comparison.",
      phys="A valve that passes pressure one way and blocks it the other.", first=(F + "#activations", "Lesson 19 · 2 Activation functions"), rel=["activation-function", "neuron"]),
 dict(id="hidden-layer", name="Hidden layer", also="hidden units", defn="A layer of neurons between a network’s inputs and its outputs. Its outputs are new features learned from the data, not given by anyone.",
      phys="Two hidden neurons turn (x₁, x₂) into “at least one is on” and “both are on”, which makes XOR easy.", first=(F + "#why", "Lesson 19 · 4 Why bends matter"), rel=["layer", "neuron"]),
 dict(id="parameter", name="Parameter", also="learnable parameter, trainable weight", defn="A number the model learns from data: every weight and every bias. The parameter count sets how much memory the model needs.",
      phys="784 → 128 → 10 has 101,770 parameters, about 0.4 MB in 32-bit floats.", first=(F + "#layer", "Lesson 19 · 5 A layer is a matrix"), rel=["weight", "bias", "layer"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l19_yt.py"))
