"""Lesson 20 · Backpropagation by hand. Every number recomputed in the notebook (and /home/user/s4/l20calc.py).
One neuron: x = 1.5, w = 0.8, b = -0.2, target t = 1, loss (y - t)^2. z = 1.0, y = sigmoid(1) = 0.731, L = 0.0723.
Backward: dL/dy = 2(y - t) = -0.538; dy/dz = y(1 - y) = 0.197; dL/dz = -0.106; dL/db = -0.106; dL/dw = -0.106 x 1.5 = -0.159.
Finite differences agree to about 1e-10. One step with learning rate 1: w 0.959, b -0.094, loss 0.0723 -> 0.0428.
XOR, 2-2-1, tanh hidden, sigmoid output, mean cross-entropy, full batch:
 start W1 = [[0.6, -0.5], [-0.4, 0.7]], b1 = [0.1, 0.2], w2 = [0.5, 0.4], b2 = 0: loss 0.710.
 lr 0.1: 100 steps 0.689, 1000 steps 0.073 (4/4); lr 1: 100 steps 0.074 (4/4), 1000 steps 0.0033; lr 5: 100 steps 0.008; lr 10: jumps around (1.74 at 100, 2.72 at 500).
 identical start W1 = [[0.3, 0.3], [0.3, 0.3]], b1 = 0, w2 = [0.3, 0.3]: stuck, 3/4 right, loss 0.478 after 2000 steps at lr 1.
Sigmoid slopes <= 0.25: through 10 layers at most 0.25^10 = 9.5e-7.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, NumPy 2.5.3), 784-128-10 MLP, batch 64, median:
forward 125-147 us, forward + backward 250-283 us (ratio 1.9-2.1, three runs). Stored activations 1,050 numbers per example = 268,800 bytes for 64."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="question", toc="Which way to move", h2="The question: which way should each weight move?", body=f'''
  <p>Lesson 4 trained a model by <a href="{G}gradient-descent">gradient descent</a>: find the slope of the loss for each weight, then step each weight a little downhill. A network with 100,000 weights needs 100,000 slopes, at every step.</p>
  <p>The obvious way is to nudge one weight, run the network again and see how the loss changes. That costs two runs of the whole network <b>per weight</b>: 200,000 runs for one step. <a href="{G}backpropagation">Backpropagation</a> gets every slope in one backward sweep that costs about as much as one forward run. It is nothing more than the <a href="{G}chain-rule">chain rule</a> of Lesson 3, applied in a clever order: from the loss back towards the inputs, reusing each result on the way.</p>
  <p><b>Physical meaning.</b> Backpropagation is blame assignment. The error at the output is passed back through the network, and every weight receives its share: how much the loss would change if that weight changed a little.</p>'''))

STEP = stepper_html("bpsteps", "Worked example: one neuron, forward then backward",
    "Blue numbers are the forward pass; red numbers are slopes of the loss, passed backwards. Press Play, or use Back and Next.",
    "Step-through of the forward and backward pass through one sigmoid neuron with a squared-error loss", "0 0 440 250")
S.append(dict(id="graph", toc="A computation graph", h2="Forward, then backward, through a graph", body=f'''
  <p>Write the calculation as a chain of small steps, a <a href="{G}computation-graph">computation graph</a>. One neuron with input x = 1.5, weight w = 0.8, bias b = −0.2, a sigmoid, and a squared-error loss against the target t = 1:</p>
  <div class="eq">z = w x + b &nbsp;→&nbsp; y = σ(z) &nbsp;→&nbsp; L = (y − t)²</div>
  <p>The <b>forward</b> pass works left to right: z = 1.2 − 0.2 = 1.0, y = σ(1.0) = 0.731, L = (0.731 − 1)² = 0.0723. The <b>backward</b> pass works right to left. Each step multiplies the slope that arrives by its own local slope, which is the chain rule:</p>
  <ul class="work">
   <li>Loss: dL/dy = 2(y − t) = 2 × (−0.269) = <b>−0.538</b></li>
   <li>Sigmoid: its local slope is y(1 − y) = 0.197, so dL/dz = −0.538 × 0.197 = <b>−0.106</b></li>
   <li>Bias: z = wx + b changes one for one with b, so dL/db = <b>−0.106</b></li>
   <li>Weight: z changes by x = 1.5 for each unit of w, so dL/dw = −0.106 × 1.5 = <b>−0.159</b></li>
  </ul>
  {STEP}
  <p>Both slopes are negative: increasing w and b lowers the loss. One step with learning rate 1 moves w to 0.959 and b to −0.094, and the loss drops from 0.0723 to 0.0428. Notice what dL/dw is made of: the error that arrived at the neuron, times the input that fed the weight. A weight whose input was 0 gets no blame at all.</p>
  {quizbox("q1")}'''))

S.append(dict(id="layers", toc="Through whole layers", h2="Through whole layers at once", body=f'''
  <p>A layer is h = f(Wx + b) for a whole matrix W. The same three rules hold, written with vectors. Call δ the vector of slopes dL/dz arriving at the layer’s neurons:</p>
  <div class="ex">
   <div><h3>Weights</h3><p>dL/dW = δ xᵀ: each weight’s slope is the error at its neuron times its input. One outer product gives them all.</p></div>
   <div><h3>Biases</h3><p>dL/db = δ, the error at each neuron.</p></div>
   <div><h3>Pass it down</h3><p>dL/dx = Wᵀ δ, then times the slope of the activation below. The same weights that carried the signal forward carry the blame back.</p></div>
  </div>
  <p>So the backward pass is matrix products of the same sizes as the forward pass. That is why it costs about the same, and why the same fast matrix code serves both. One more saving: with a sigmoid output and the cross-entropy loss of Lesson 8, the slope at the output is simply <b>y − t</b>, the prediction minus the target. The XOR lab below uses exactly that.</p>'''))

S.append(dict(id="lab", toc="The training lab", h2="Try it: train XOR from a guess", body='''
  <p>A network with two hidden tanh neurons and one sigmoid output starts from fixed weights that get only two of the four XOR corners right. Each training step runs the forward pass on all four corners, backpropagates, and moves every weight downhill. The map shows the network’s answer everywhere in the square; blue means 1, red means 0.</p>
  <div class="lab2">
   <div><svg id="bx" class="fig2" viewBox="0 0 300 300" role="img" aria-label="The network's output over the unit square and the four XOR corners" style="max-width:330px"></svg></div>
   <div>
    <div class="btns" id="bxlr" role="group" aria-label="Learning rate"></div>
    <div class="btns" id="bxinit" role="group" aria-label="Starting weights"></div>
    <div class="res" id="bxres" aria-live="polite"></div>
    <div class="btns"><button id="bx1">1 step</button><button id="bx100" class="pri">100 steps</button><button id="bxreset">Start again</button></div>
   </div>
  </div>
  <p>With learning rate 1, about 100 steps get all four corners right. With 0.1 the same progress takes about ten times as long; with 10 the steps are too big and the loss jumps around. Then choose the identical start, where both hidden neurons begin with the same weights.</p>
  <p>They receive the same blame, change in the same way, and stay twins for ever, so the network can never use its second neuron and is stuck at three of four. That is why real networks start from small <b>random</b> weights.</p>'''))

S.append(dict(id="vanish", toc="Vanishing slopes", h2="When slopes vanish, and how to check them", body=f'''
  <p>Each layer multiplies the passing slope by its activation’s slope. The sigmoid’s slope is at most 0.25, so through ten sigmoid layers the blame reaching the first layer is at most 0.25<sup>10</sup> ≈ <b>0.000001</b> of what left the output. The early layers barely learn.</p>
  <p>This <a href="{G}vanishing-gradient">vanishing gradient</a> held deep networks back until the 2010s. The cures you will meet: ReLU, whose slope is 1 when active; careful starting weights; normalisation layers; and the shortcut (residual) connections of Stage 5 and 6, which give the blame a path with no multiplications at all.</p>
  <h3>Gradient checking</h3>
  <p>A slip in hand-written backprop gives wrong slopes, and the network still trains, just badly. The check is the slow way from section 1: nudge each weight by a tiny h both ways and compute (L(w + h) − L(w − h)) ÷ 2h.</p>
  <p>For the neuron above that gives −0.1586312784 for w, against −0.1586312784 from backprop; the notebook checks every weight of the XOR network the same way. Frameworks compute slopes automatically (Lesson 21), but this check is how you test any new piece you write yourself.</p>
  {quizbox("q2")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: learning costs more than answering", body='''
  <div class="note edge">
  <p><b>Measured.</b> On the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, NumPy 2.5.3), for the 784 → 128 → 10 network of Lesson 19 and a batch of 64 inputs, median of hundreds of runs, three separate runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what</th><th>time</th></tr></thead><tbody>
   <tr><td>forward pass only (answering)</td><td>125 to 147 µs</td></tr>
   <tr><td>forward and backward (one training step, before the update)</td><td>250 to 283 µs, about twice as long</td></tr>
  </tbody></table></div>
  <p>Memory grows more. Answering can throw each layer’s output away once the next layer has it. Learning must keep every layer’s inputs and totals until the backward pass reaches them: here 1,050 numbers per example, 268,800 bytes for a batch of 64, plus a gradient for every one of the 101,770 parameters.</p>
  <p>For a large model the stored activations, not the weights, often decide whether training fits in memory at all. That is why models are almost always trained on big machines and only run on small boards; when a device must learn, it usually updates only the last layer. A small board will give other times, so time it there with the notebook.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where backpropagation runs", body='''
  <div class="ex">
   <div><h3>Every trained network</h3><p>Image recognisers, speech models and language models are all trained with this backward pass, repeated billions of times.</p></div>
   <div><h3>Automatic differentiation</h3><p>PyTorch, JAX and TensorFlow build the graph as your code runs and do the backward pass for you. Lesson 21 checks that PyTorch gets exactly this lesson’s numbers.</p></div>
   <div><h3>Beyond networks</h3><p>The same reverse sweep tunes physics simulators, robot trajectories and control gains: anything written as a chain of differentiable steps.</p></div>
   <div><h3>Fine-tuning on a device</h3><p>Phones and robots that adapt to their user usually update only a small last layer or a small add-on (LoRA, Stage 6), because the memory for full backprop is not there.</p></div>
  </div>'''))

S.append(dict(id="reverse", toc="Why backwards", num=False, fold=True, h2="Why backwards and not forwards?", body='''
  <p>The chain rule can be applied in either order. Forwards, you carry “how does everything change if this one input changes” through the graph: one sweep per input. Backwards, you carry “how does this one output change if anything changes”: one sweep per output.</p>
  <p>A network has a hundred thousand weights and one loss, so backwards wins by a factor of a hundred thousand. When a function has few inputs and many outputs, forward mode is the cheaper one; frameworks offer both.</p>'''))

ROUTE = [("The idea", "Sections 1–3 · which way to move, a graph, whole layers", ["question", "graph", "layers"]),
         ("Train it", "Section 4 · the XOR training lab", ["lab"]),
         ("Pitfalls and cost", "Sections 5–6 · vanishing slopes, checking, the edge corner", ["vanish", "edge"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In the worked example, dL/dz = −0.106 and x = 1.5. What is dL/dw?", ["−0.106", "−0.159", "1.5", "−0.538"], 1, "dL/dw = dL/dz × x.",
   ["That is dL/db.", None, "That is the input.", "That is dL/dy."]],
  ["A weight’s input was 0 for an example. Its slope from that example is…", ["0", "the same as the bias’s slope", "very large", "negative"], 0, "dL/dw = error × input, and the input is 0.",
   [None, "The bias has input 1, the weight 0.", "It is exactly 0.", "It is exactly 0."]],
 ],
 "q2": [
  ["Through ten sigmoid layers the slope reaching the first layer is at most about…", ["0.25", "0.000025", "0.000001", "1"], 2, "0.25¹⁰ ≈ 9.5 × 10⁻⁷.",
   ["That is one layer.", "That is about 0.25 multiplied only a few times; ten layers shrink it more.", None, "That is ReLU when active."]],
  ["Gradient checking compares backprop’s slope with…", ["the loss value at w", "a tiny two-sided nudge", "the learning rate used", "a second training run"], 1, "(L(w + h) − L(w − h)) ÷ 2h for a tiny h: the slow nudge method, used only to test.",
   ["The loss is not a slope.", None, "That is the step size.", "Training does not check slopes."]],
 ],
 "final": [
  ["What does backpropagation compute?", ["The loss for one example", "Every weight’s slope, in one sweep", "The best learning rate to use", "The network’s output for an input"], 1, "The slope of the loss for every weight, in one backward sweep: the chain rule run from the loss back to the inputs.",
   ["The forward pass gives the loss.", None, "It does not choose the step size.", "The forward pass gives the output."]],
  ["Why is backprop much cheaper than nudging each weight?", ["It skips the weights that matter least", "It reuses each intermediate slope", "It works on a smaller copy of the network", "It is not cheaper, only tidier"], 1, "One backward sweep gives all the slopes for about the cost of one forward pass, instead of two passes per weight.",
   ["Every weight gets its slope.", None, "Same network.", "For 100,000 weights it is far cheaper."]],
  ["For a sigmoid neuron with y = 0.731, the local slope dy/dz is…", ["0.731", "0.197", "0.269", "0.25"], 1, "y(1 − y) = 0.731 × 0.269.",
   ["That is y itself.", None, "That is 1 − y.", "That is the largest the slope can be, at y = 0.5."]],
  ["With a sigmoid output and cross-entropy loss, the slope at the output total is…", ["y − t", "y(1 − y)", "(y − t)²", "t"], 0, "The two cancel neatly, as in Lesson 8.",
   [None, "That is the sigmoid’s slope alone.", "That is a squared-error loss, not a slope.", "The target alone says nothing."]],
  ["For a layer, how is the blame passed to the layer below?", ["Wᵀ δ, times the activation’s slope", "W δ, times the activation’s slope", "It is not passed down at all", "δ itself, unchanged"], 0, "dL/dx = Wᵀ δ: the weights carry the blame back the way the signal came, then the activation’s slope is applied.",
   [None, "That needs the transpose.", "Otherwise lower layers could not learn.", "That ignores the weights."]],
  ["Two hidden neurons start with identical weights. What happens?", ["They learn different features", "They stay identical for ever", "Training gets twice as fast", "One of them dies at once"], 1, "Same weights, same blame, same change: they get identical updates and never separate.",
   ["Nothing tells them apart.", None, "It is stuck, not faster.", "Both keep changing, in step."]],
  ["In the lab, learning rate 10 makes the loss jump around. Why?", ["The slopes are computed wrongly", "The steps overshoot the floor", "Ten steps are too few to settle", "tanh cannot learn XOR at all"], 1, "Too large a step crosses the minimum, as in Lesson 4.",
   ["The slopes are right; the step is too big.", None, "It is the size, not the number.", "It learns XOR at 1."]],
  ["On the course machine, a training step of the 784 → 128 → 10 network took about twice as long as answering. What else does training need?", ["Nothing else at all", "Stored activations and gradients", "A GPU to hold the gradients", "Internet access for the data"], 1, "Memory for every layer’s stored activations and a gradient per parameter: here 268,800 bytes of activations for 64 examples, plus 101,770 gradients.",
   ["Memory is the bigger cost.", None, "It ran on a CPU.", "It runs offline."]],
 ],
}

GRAPH = r'''
const N={x:[34,60,'x'],w:[34,180,'w'],m:[130,120,'×'],b:[200,200,'b'],a:[220,120,'+'],s:[310,120,'σ'],L:[400,120,'loss']};
const E=[['x','m'],['w','m'],['m','a'],['b','a'],['a','s'],['s','L']];
function node(k,on){const [x,y,t]=N[k];const sq=(k==='x'||k==='w'||k==='b');
 return sq?`<rect x="${x-22}" y="${y-16}" width="44" height="32" rx="8" style="fill:var(--bg2);stroke:${on?'var(--ink)':'var(--line)'}"/><text x="${x}" y="${y+5}" text-anchor="middle" style="font:700 14px var(--f-mono);fill:var(--ink)">${t}</text>`
 :`<circle cx="${x}" cy="${y}" r="20" style="fill:var(--bg2);stroke:${on?'var(--ink)':'var(--line)'};stroke-width:${on?2:1}"/><text x="${x}" y="${y+5}" text-anchor="middle" style="font:700 ${t.length>2?11:15}px var(--f-body);fill:var(--ink)">${t}</text>`}
function lab(x,y,t,c,anchor){return `<text x="${x}" y="${y}" text-anchor="${anchor||'middle'}" style="font:700 12px var(--f-mono);fill:${c}">${t}</text>`}
const FW={x:'1.5',w:'0.8',b:'−0.2',m:'1.2',a:'z = 1.0',s:'y = 0.731',L:'L = 0.0723'};
const BW={L:'1',s:'−0.538',a:'−0.106',m:'−0.106',b:'−0.106',w:'−0.159',x:''};
const FPOS={x:[34,36],w:[34,156],b:[200,176],m:[130,92],a:[220,92],s:[310,92],L:[400,92]};
const BPOS={L:[400,160],s:[310,160],a:[220,160],m:[130,160],b:[244,212],w:[34,222]};
function draw(st){const s=SS[st];let h='';
 E.forEach(([p,q])=>{const [x1,y1]=N[p],[x2,y2]=N[q];h+=`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" style="stroke:var(--line);stroke-width:2"/>`});
 Object.keys(N).forEach(k=>h+=node(k,s.on.includes(k)));
 s.f.forEach(k=>{const [x,y]=FPOS[k];h+=lab(x,y,FW[k],'var(--acc)')});
 s.g.forEach(k=>{const [x,y]=BPOS[k];h+=lab(x,y,(k==='b'||k==='w')?'∂L = '+BW[k]:BW[k],'var(--hot)',k==='b'?'start':'middle')});
 h+=lab(10,240,'blue: forward values · red: slope of the loss','var(--mute)','start');
 return h}
const SS=[
 {t:'The graph',d:'Inputs and parameters on the left, the loss on the right. Target t = 1.',e:'z = w x + b → y = σ(z) → L = (y − t)²',on:[],f:['x','w','b'],g:[]},
 {t:'Forward: z',d:'Multiply, then add the bias: 0.8 × 1.5 − 0.2.',e:'z = <mark>1.0</mark>',on:['m','a'],f:['x','w','b','m','a'],g:[]},
 {t:'Forward: y and L',d:'Sigmoid, then the squared error against t = 1.',e:'y = σ(1) = 0.731 · L = (0.731 − 1)² = <mark>0.0723</mark>',on:['s','L'],f:['x','w','b','m','a','s','L'],g:[]},
 {t:'Back: dL/dy',d:'Start at the loss with slope 1. The square’s slope is 2(y − t).',e:'dL/dy = 2 × (0.731 − 1) = <mark>−0.538</mark>',on:['L','s'],f:['x','w','b','m','a','s','L'],g:['L','s']},
 {t:'Back: dL/dz',d:'Multiply by the sigmoid’s local slope y(1 − y) = 0.197.',e:'dL/dz = −0.538 × 0.197 = <mark>−0.106</mark>',on:['a'],f:['x','w','b','m','a','s','L'],g:['L','s','a']},
 {t:'Back: b and w',d:'The + passes the slope on unchanged; the × multiplies it by the other input, x = 1.5.',e:'dL/db = −0.106 · dL/dw = −0.106 × 1.5 = <mark>−0.159</mark>',on:['b','w','m'],f:['x','w','b','m','a','s','L'],g:['L','s','a','m','b','w']},
 {t:'Step downhill',d:'Learning rate 1: subtract each slope from its parameter.',e:'w = 0.959 · b = −0.094 · new loss <mark>0.0428</mark>',on:['w','b'],f:['x','w','b','m','a','s','L'],g:['L','s','a','m','b','w']},
];
AM.stepper('bpsteps',{steps:SS.map(s=>[s.t,s.d,s.e]),draw});
'''

CORE = r'''
const XX=[[0,0],[1,0],[0,1],[1,1]],TT=[0,1,1,0];
const INITS={rand:{W1:[[0.6,-0.5],[-0.4,0.7]],b1:[0.1,0.2],w2:[0.5,0.4],b2:0},same:{W1:[[0.3,0.3],[0.3,0.3]],b1:[0,0],w2:[0.3,0.3],b2:0}};
const clone=o=>JSON.parse(JSON.stringify(o));
const sgm=z=>1/(1+Math.exp(-z));
function fwd(n,x){const h=[0,1].map(j=>Math.tanh(n.W1[j][0]*x[0]+n.W1[j][1]*x[1]+n.b1[j]));const y=sgm(h[0]*n.w2[0]+h[1]*n.w2[1]+n.b2);return [h,y]}
function loss(n){let L=0,ok=0;for(let i=0;i<4;i++){const y=fwd(n,XX[i])[1];L+=-(TT[i]*Math.log(y)+(1-TT[i])*Math.log(1-y));if((y>0.5)===(TT[i]===1))ok++}return [L/4,ok]}
function step(n,lr){const gW1=[[0,0],[0,0]],gb1=[0,0],gw2=[0,0];let gb2=0;
 for(let i=0;i<4;i++){const x=XX[i],[h,y]=fwd(n,x),d2=(y-TT[i])/4;
  for(let j=0;j<2;j++){gw2[j]+=h[j]*d2;const d1=d2*n.w2[j]*(1-h[j]*h[j]);gW1[j][0]+=d1*x[0];gW1[j][1]+=d1*x[1];gb1[j]+=d1}gb2+=d2}
 for(let j=0;j<2;j++){n.W1[j][0]-=lr*gW1[j][0];n.W1[j][1]-=lr*gW1[j][1];n.b1[j]-=lr*gb1[j];n.w2[j]-=lr*gw2[j]}n.b2-=lr*gb2}
'''

LAB = CORE + r'''
const $=id=>document.getElementById(id);let lr=1,init='rand',net=clone(INITS[init]),steps=0;
const LRS=[0.1,1,5,10];
$('bxlr').innerHTML='<span class="small" style="align-self:center">Learning rate</span>'+LRS.map(v=>`<button data-v="${v}" aria-pressed="${v===lr}">${v}</button>`).join('');
$('bxinit').innerHTML='<span class="small" style="align-self:center">Start</span><button data-v="rand" aria-pressed="true">Different weights</button><button data-v="same" aria-pressed="false">Identical start</button>';
const reset=()=>{net=clone(INITS[init]);steps=0;draw()};
$('bxlr').querySelectorAll('button').forEach(b=>b.onclick=()=>{lr=+b.dataset.v;$('bxlr').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));reset()});
$('bxinit').querySelectorAll('button').forEach(b=>b.onclick=()=>{init=b.dataset.v;$('bxinit').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));reset()});
const P=v=>30+v*240;
function draw(){let h='';const n=24;
 for(let i=0;i<n;i++)for(let j=0;j<n;j++){const x=-0.1+(i+0.5)*1.2/n,y=-0.1+(j+0.5)*1.2/n,v=fwd(net,[x,y])[1];
  h+=`<rect x="${P(x-0.6/n)-0.2}" y="${P(1-(y+0.6/n))-0.2}" width="${240*1.2/n+0.6}" height="${240*1.2/n+0.6}" style="fill:${v>0.5?'var(--acc)':'var(--hot)'};opacity:${(0.1+Math.abs(v-0.5)*0.7).toFixed(2)}"/>`}
 XX.forEach((x,i)=>{const y=fwd(net,x)[1],ok=(y>0.5)===(TT[i]===1);
  h+=`<circle cx="${P(x[0])}" cy="${P(1-x[1])}" r="13" style="fill:${TT[i]?'var(--acc)':'var(--hot)'};stroke:${ok?'var(--bg)':'var(--ink)'};stroke-width:${ok?2:4}"/><text x="${P(x[0])}" y="${P(1-x[1])+4}" text-anchor="middle" style="font:700 12px var(--f-mono);fill:#fff">${y.toFixed(2)}</text>`});
 $('bx').innerHTML=h;const [L,ok]=loss(net);
 $('bxres').innerHTML=`<div><span>Steps</span><b class="big">${steps}</b></div><div><span>Loss</span><b class="num">${L.toFixed(4)}</b></div><div><span>Corners right</span><b class="num">${ok} of 4</b></div>`}
const run=k=>{for(let i=0;i<k;i++)step(net,lr);steps+=k;draw()};
$('bx1').onclick=()=>run(1);$('bx100').onclick=()=>run(100);$('bxreset').onclick=reset;draw();
'''

LESSON = dict(
    num=20, slug="20-backprop", stage=4, stage_name="Neural networks and PyTorch", concept="backprop",
    title="Backpropagation by hand", short="Backpropagation by hand",
    lede="How does a network with a hundred thousand weights know which way to move each one? You will run the chain rule backwards through one neuron by hand, see the same rule work on whole layers, train XOR in the browser, check slopes numerically, and measure what learning costs compared with answering.",
    minutes=50, needs="needs Lessons 3 and 19",
    sections=S, route=ROUTE, quiz=QUIZ, js=[GRAPH, LAB],
    notebook="lesson-20-backprop.ipynb",
    nb_intro="Now type it yourself. The notebook does the one-neuron example forward and backward, checks it numerically, writes backprop for the XOR network with matrices, checks every slope, trains it at four learning rates and from the identical start, and times forward against backward on your machine.",
    keyterms=[("backpropagation", "backpropagation"), ("computation-graph", "computation graph"), ("chain-rule", "chain rule"), ("vanishing-gradient", "vanishing gradient")],
    prev=("Lesson 19 · The neuron and its activations", "A weighted vote, then a bend.", "../19-neuron/"),
    next=("Lesson 21 · PyTorch", "Tensors, autograd and modules.", "../21-pytorch/"),
    next_text="Next, Lesson 21: PyTorch, which builds the computation graph as your code runs and does this backward pass for you, on a CPU or a GPU.",
    read='<a href="../../sources/#src-slp3">Jurafsky &amp; Martin, Speech and Language Processing</a>, chapter 6, Neural Networks, the sections on training: loss functions, computing the gradient, and computation graphs with backward differentiation. Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Forward and backward through a computation graph, the three layer rules, training XOR, vanishing slopes, gradient checking and what learning costs. Prints on one sheet.",
    key_aria="the slope for a weight equals the slope arriving at its neuron times the weight's input",
    key=[(None, "∂L/∂w", "Blame for a weight", "how the loss moves with it"), ("=", "δ", "Error at its neuron", "passed back from the loss"), ("×", "x", "Its input", "how active it was")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#backpropagation">Backpropagation</a> runs the <a href="../../../glossary/#chain-rule">chain rule</a> from the loss back to the inputs through the <a href="../../../glossary/#computation-graph">computation graph</a>, giving every weight its slope in one sweep that costs about as much as the forward pass.</p>'),
     dict(h="One neuron", body='<table><tr><td>Forward</td><td class="eq">z 1.0 · y 0.731 · L 0.0723</td></tr><tr><td>dL/dy</td><td class="eq">2(y − t) = −0.538</td></tr><tr><td>dL/dz</td><td class="eq">× 0.197 = −0.106</td></tr><tr><td>dL/dw</td><td class="eq">× 1.5 = −0.159</td></tr><tr><td>After one step</td><td class="eq">L 0.0428</td></tr></table>'),
     dict(h="A layer h = f(Wx + b)", body='<table><tr><td>Weights</td><td class="eq">∂L/∂W = δ xᵀ</td></tr><tr><td>Biases</td><td class="eq">∂L/∂b = δ</td></tr><tr><td>Below</td><td class="eq">∂L/∂x = Wᵀ δ</td></tr><tr><td>Sigmoid + cross-entropy</td><td class="eq">δ = y − t</td></tr></table>'),
     dict(h="XOR lab (2-2-1)", body='<ul><li>lr 1: all four right in about 100 steps.</li><li>lr 0.1: ten times slower. lr 10: jumps around.</li><li>Identical start: stuck at 3 of 4; start from random weights.</li></ul>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz, batch 64: forward 125 to 147 µs, forward + backward about twice that.</li><li>Training also stores activations (269 KB here) and a gradient per weight.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Sigmoid slopes ≤ 0.25: ten layers shrink blame to 10⁻⁶ (<a href="../../../glossary/#vanishing-gradient">vanishing gradient</a>).</li><li>Check hand-written slopes with (L(w+h) − L(w−h)) ÷ 2h.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>d2 = (y - t) / n                      # output error, sigmoid + cross-entropy\ngw2 = H.T @ d2;  dH = np.outer(d2, w2)\nd1 = dH * (1 - H**2)                  # through tanh\ngW1 = d1.T @ X;  gb1 = d1.sum(0)\nW1 -= lr * gW1                        # and the same for every parameter</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It uses only NumPy and matplotlib, so it runs in the browser lab too. "
          "It follows the lesson: one neuron forward and backward, a numerical check, backprop for XOR, training, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. One neuron, forward and backward"),
 ("code", "sigmoid = lambda z: 1 / (1 + np.exp(-z))\nx, w, b, t = 1.5, 0.8, -0.2, 1.0\nz = w * x + b; y = sigmoid(z); L = (y - t) ** 2                  # forward\ndL_dy = 2 * (y - t); dy_dz = y * (1 - y); dL_dz = dL_dy * dy_dz       # backward\ndL_dw = dL_dz * x; dL_db = dL_dz\nprint(f\"forward: z = {z:.2f}, y = {y:.3f}, L = {L:.4f}\")\nprint(f\"backward: dL/dy = {dL_dy:.3f}, dy/dz = {dy_dz:.3f}, dL/dz = {dL_dz:.3f}, dL/dw = {dL_dw:.3f}, dL/db = {dL_db:.3f}\")\n\nloss = lambda w, b: (sigmoid(w * x + b) - t) ** 2\nh = 1e-6\nprint(f\"numerical: dL/dw = {(loss(w + h, b) - loss(w - h, b)) / (2 * h):.10f} | backprop {dL_dw:.10f}\")\nw2, b2 = w - 1.0 * dL_dw, b - 1.0 * dL_db\nprint(f\"one step, learning rate 1: w = {w2:.3f}, b = {b2:.3f}, loss {L:.4f} -> {loss(w2, b2):.4f}\")"),
 ("md", "## 2. Backprop for a 2-2-1 network on XOR\n\ntanh hidden layer, sigmoid output, mean cross-entropy over the four corners. The output error is simply `y - t`."),
 ("code", "X = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]]); T = np.array([0, 1, 1, 0.0])\n\ndef forward(p):\n    H = np.tanh(X @ p[\"W1\"].T + p[\"b1\"]); Y = sigmoid(H @ p[\"w2\"] + p[\"b2\"])\n    return H, Y\n\ndef loss_of(p):\n    _, Y = forward(p)\n    return -np.mean(T * np.log(Y) + (1 - T) * np.log(1 - Y))\n\ndef backward(p):\n    H, Y = forward(p)\n    d2 = (Y - T) / len(X)                       # slope at the output total\n    g = {\"w2\": H.T @ d2, \"b2\": np.array([d2.sum()])}\n    d1 = np.outer(d2, p[\"w2\"]) * (1 - H ** 2)    # back through w2, then tanh\n    g[\"W1\"] = d1.T @ X; g[\"b1\"] = d1.sum(0)\n    return g\n\ndef start():\n    return {\"W1\": np.array([[0.6, -0.5], [-0.4, 0.7]]), \"b1\": np.array([0.1, 0.2]), \"w2\": np.array([0.5, 0.4]), \"b2\": np.array([0.0])}\n\np = start(); g = backward(p); h = 1e-6; worst = 0.0\nfor k in p:                                     # gradient check: nudge every parameter both ways\n    for i in np.ndindex(p[k].shape):\n        q = {kk: v.copy() for kk, v in p.items()}\n        q[k][i] += h; up = loss_of(q)\n        q[k][i] -= 2 * h; down = loss_of(q)\n        worst = max(worst, abs((up - down) / (2 * h) - g[k][i]))\nprint(f\"start loss {loss_of(p):.4f}; largest gap between backprop and the numerical slope over all 9 parameters: {worst:.1e}\")"),
 ("md", "## 3. Train it"),
 ("code", "def train(p, lr, steps):\n    for _ in range(steps):\n        g = backward(p)\n        for k in p: p[k] = p[k] - lr * g[k]\n    _, Y = forward(p)\n    return loss_of(p), int(((Y > 0.5) == T).sum())\n\nfor lr in [0.1, 1, 5, 10]:\n    p = start(); done = 0; row = []\n    for upto in [100, 500, 1000]:\n        L, ok = train(p, lr, upto - done); done = upto\n        row.append(f\"{upto} steps: loss {L:.4f}, {ok}/4\")\n    print(f\"lr {lr:>4}: \" + \" | \".join(row))\n\nsame = {\"W1\": np.array([[0.3, 0.3], [0.3, 0.3]]), \"b1\": np.zeros(2), \"w2\": np.array([0.3, 0.3]), \"b2\": np.array([0.0])}\nL, ok = train(same, 1, 2000)\nprint(f\"identical start, lr 1, 2000 steps: loss {L:.4f}, {ok}/4; the two hidden neurons still equal: {np.allclose(same['W1'][0], same['W1'][1])}\")"),
 ("code", "p = start(); train(p, 1, 200)\ng = np.linspace(-0.1, 1.1, 121); gx, gy = np.meshgrid(g, g)\nH = np.tanh(np.stack([gx.ravel(), gy.ravel()], 1) @ p[\"W1\"].T + p[\"b1\"]); Yg = sigmoid(H @ p[\"w2\"] + p[\"b2\"]).reshape(gx.shape)\nplt.figure(figsize=(4, 4)); plt.contourf(gx, gy, Yg, levels=20, cmap=\"coolwarm_r\", alpha=.6)\nplt.scatter(X[:, 0], X[:, 1], c=T, cmap=\"coolwarm_r\", s=200, edgecolor=\"k\"); plt.title(\"after 200 steps, lr 1\"); plt.show()"),
 ("md", "## 4. Vanishing slopes"),
 ("code", "for layers in [1, 5, 10, 20]:\n    print(f\"{layers:>2} sigmoid layers: blame shrinks by at least {0.25 ** layers:.1e}\")"),
 ("md", "## 5. Edge corner: answering against learning\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "import time, platform\nrng = np.random.default_rng(0)\nW1 = (rng.standard_normal((128, 784)) * 0.05).astype(np.float32); c1 = np.zeros(128, np.float32)\nW2 = (rng.standard_normal((10, 128)) * 0.1).astype(np.float32); c2 = np.zeros(10, np.float32)\nXb = rng.standard_normal((64, 784)).astype(np.float32); Yb = rng.integers(0, 10, 64)\n\ndef fwd():\n    Z1 = Xb @ W1.T + c1; H = np.maximum(Z1, 0); Z2 = H @ W2.T + c2\n    P = np.exp(Z2 - Z2.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)\n    return Z1, H, P\n\ndef fwd_back():\n    Z1, H, P = fwd(); D = P.copy(); D[np.arange(64), Yb] -= 1; D /= 64\n    gW2 = D.T @ H; dZ1 = (D @ W2) * (Z1 > 0); gW1 = dZ1.T @ Xb\n    return gW1, gW2\n\ndef median_time(f, n=300):\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\nprint(\"machine:\", platform.machine(), \"| NumPy\", np.__version__)\na, c = median_time(fwd), median_time(fwd_back)\nprint(f\"forward {a * 1e6:.0f} us | forward + backward {c * 1e6:.0f} us | ratio {c / a:.2f}\")\nprint(f\"stored activations: {784 + 128 + 128 + 10} numbers per example = {(784 + 128 + 128 + 10) * 4 * 64:,} bytes for 64\")"),
 ("md", "## Try changing this\n\n- In section 3, use ReLU instead of tanh in the hidden layer (and its slope, `H > 0`). Does XOR still train from the same start?\n- Give the identical start a tiny difference, `W1[0, 0] = 0.31`. Does it escape?\n- In section 2, introduce a bug: drop `(1 - H ** 2)`. How large does the gradient-check gap become?"),
]

F = "../lessons/20-backprop/"
TERMS = [
 dict(id="backpropagation", name="Backpropagation", also="backprop, reverse-mode differentiation", defn="The method that computes the slope of the loss for every weight by applying the chain rule from the loss back towards the inputs, reusing each intermediate result. It costs about as much as one forward pass.",
      phys="Blame assignment: the output’s error is passed back, and each weight gets its share, error at its neuron × its input.", first=(F + "#question", "Lesson 20 · 1 Which way to move"), rel=["chain-rule", "computation-graph", "gradient-descent"]),
 dict(id="computation-graph", name="Computation graph", also="compute graph", defn="A calculation written as a chain of small operations, each with its inputs and output. The forward pass evaluates it left to right; backpropagation walks it right to left.",
      phys="x and w go into ×, then + b, then σ, then the loss: five small steps, each with an easy local slope.", first=(F + "#graph", "Lesson 20 · 2 A computation graph"), rel=["backpropagation", "chain-rule"]),
 dict(id="vanishing-gradient", name="Vanishing gradient", also="vanishing gradients", defn="Slopes that shrink as they pass back through many layers, because each layer multiplies them by a small number, so the early layers barely learn.",
      phys="Ten sigmoid layers can shrink the blame to a millionth: 0.25¹⁰ ≈ 9.5 × 10⁻⁷.", first=(F + "#vanish", "Lesson 20 · 5 Vanishing slopes"), rel=["backpropagation", "relu", "sigmoid"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l20_yt.py"))
