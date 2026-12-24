"""Lesson 21 · PyTorch: tensors, autograd and modules. Every number recomputed in the notebook (and /home/user/s4/l21calc.py).
Batch of 64 grey 28 x 28 images: (64, 1, 28, 28) -> flatten (64, 784); float32 4 bytes -> 200,704 bytes.
(64, 784) @ (784, 128) -> (64, 128); + (128,) broadcasts; (3, 1) + (1, 4) -> (3, 4); (64, 128) + (64,) fails at dimension 1;
(64, 784) @ (128, 784) fails (inner sizes 784 vs 128); (8, 64, 784) @ (784, 128) -> (8, 64, 128).
Autograd reproduces Lesson 20: w.grad = -0.1586313, b.grad = -0.1057542 (float32); a second forward + backward without zeroing gives -0.3172625.
nn.Sequential(Linear(784, 128), ReLU, Linear(128, 10)): 101,770 parameters; weight shapes (128, 784), (10, 128); torch.save(state_dict) file about 409 KB (409,121 as m.pt, 409,571 as lesson21-model.pt).
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU, NumPy 2.5.3), medians, two runs:
batch 1: PyTorch 15-17 us (1 or 4 threads), NumPy 9-11 us; batch 64: PyTorch 1 thread 140-142 us, 4 threads 73-80 us, NumPy 108-144 us (three runs)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="why", toc="Why PyTorch", h2="Why a framework, and why this one", body=f'''
  <p>Lessons 19 and 20 built a network and its backward pass by hand. That was worth doing once. For a real model with dozens of layer types it would be weeks of work and a source of bugs. <a href="{G}pytorch">PyTorch</a> is the open-source framework most research and most open-weight models use. It gives you three things:</p>
  <div class="ex">
   <div><h3>Tensors</h3><p>Arrays like NumPy’s, which can live on a CPU or a GPU, with the same code.</p></div>
   <div><h3>Autograd</h3><p>It records every operation as your code runs, then does Lesson 20’s backward pass for you.</p></div>
   <div><h3>Modules</h3><p>Ready layers (linear, convolution, attention) and a standard way to save and load their weights.</p></div>
  </div>
  <p>Everything in this lesson runs on an ordinary CPU with no internet, once PyTorch is installed. That matters for this course: the same code later runs on an air-gapped workstation or a small board. The in-browser lab cannot run PyTorch, so this lesson’s notebook is for Colab or your own computer.</p>'''))

S.append(dict(id="tensors", toc="Tensors and shapes", h2="Tensors: arrays with a shape and a type", body=f'''
  <p>A <a href="{G}tensor">tensor</a> is a block of numbers with a <a href="{G}shape">shape</a>: a list of how many entries lie along each direction. A single number has shape (), a vector of 784 numbers (784,), a matrix (64, 784). Most numbers in a network are 32-bit floats, PyTorch’s default type, 4 bytes each.</p>
  <h3>Worked example: a batch of images</h3>
  <ul class="work">
   <li>64 grey images of 28 × 28 pixels, one colour channel: shape <b>(64, 1, 28, 28)</b></li>
   <li>A linear layer wants one row of numbers per image: flatten everything after the first direction, 1 × 28 × 28 = 784, giving <b>(64, 784)</b>. No numbers move; only the shape is read differently.</li>
   <li>Memory: 64 × 784 numbers × 4 bytes = <b>200,704 bytes</b></li>
  </ul>
  <p>By habit, the first direction is the <b>batch</b>: the examples processed together. Lesson 19 showed why: batching reuses each weight many times while it sits in fast memory.</p>
  {quizbox("q1")}'''))

S.append(dict(id="shapes", toc="The shape lab", h2="Try it: the two shape rules", body=f'''
  <p>Almost every PyTorch error a beginner meets is a shape error. Two rules cover most of them.</p>
  <div class="ex">
   <div><h3>Matrix product A @ B</h3><p>The last size of A must equal the second-to-last size of B. (64, 784) @ (784, 128) gives (64, 128): every image times every neuron’s weights. Any sizes in front are batch sizes and follow the next rule.</p></div>
   <div><h3>Broadcasting A + B</h3><p>Line the shapes up from the right. Each pair of sizes must be equal, or one of them 1, which is stretched to match. (64, 128) + (128,) adds the same bias to every image’s row; (3, 1) + (1, 4) gives (3, 4).</p></div>
  </div>
  <div class="lab2">
   <div>
    <div class="ctl"><label for="shA">Shape of A</label><input id="shA" type="text" value="64, 784" inputmode="numeric" autocomplete="off" spellcheck="false"></div>
    <div class="btns" id="shop" role="group" aria-label="Operation"></div>
    <div class="ctl"><label for="shB">Shape of B</label><input id="shB" type="text" value="784, 128" inputmode="numeric" autocomplete="off" spellcheck="false"></div>
    <div class="btns" id="shpre" role="group" aria-label="Examples"></div>
   </div>
   <div><div class="res" id="shres" aria-live="polite"></div><p class="small" id="shwhy"></p></div>
  </div>
  <p>Try the examples. (64, 128) + (64,) fails, though 64 appears in both: broadcasting compares from the <b>right</b>, so it pairs 128 with 64. The fix is a shape of (64, 1), which says “one number per image”. When a shape error appears, write the shapes down and apply these two rules, as here.</p>'''))

S.append(dict(id="autograd", toc="Autograd", h2="Autograd: the backward pass for free", body=f'''
  <p>Mark the tensors you want slopes for with <code>requires_grad=True</code>. As the forward pass runs, PyTorch records each operation in a <a href="{G}computation-graph">computation graph</a>. Calling <code>.backward()</code> on the loss walks it backwards, exactly as in Lesson 20, and puts each slope in that tensor’s <code>.grad</code>. This is <a href="{G}autograd">autograd</a>.</p>
  <h3>Worked example: Lesson 20’s neuron again</h3>
  <pre><code>x = torch.tensor(1.5)
w = torch.tensor(0.8, requires_grad=True)
b = torch.tensor(-0.2, requires_grad=True)
loss = (torch.sigmoid(w * x + b) - 1) ** 2
loss.backward()
print(w.grad, b.grad)        # tensor(-0.1586) tensor(-0.1058)</code></pre>
  <p>The same −0.159 and −0.106 we worked out by hand. One trap: slopes <b>add up</b>. Run the forward and backward pass a second time without clearing, and w.grad becomes −0.317, twice the true slope. That is useful for some tricks, and a classic bug otherwise; every training loop clears the slopes before each backward pass (Lesson 22).</p>
  {quizbox("q2")}'''))

S.append(dict(id="modules", toc="Modules and saving", h2="Modules: layers that hold their own weights", body=f'''
  <p><code>nn.Linear(784, 128)</code> is Lesson 19’s layer, h = Wx + b, packaged with its weights. It stores W as (128, 784), one row per neuron, and starts it with small random numbers. Stack layers with <code>nn.Sequential</code>:</p>
  <pre><code>model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
sum(p.numel() for p in model.parameters())     # 101770</code></pre>
  <p>The 101,770 <a href="{G}parameter">parameters</a> we counted by hand. <code>model.state_dict()</code> is a named list of them, and <code>torch.save</code> writes it to a file of about 409 KB: the 407,080 bytes of numbers plus about 2 KB of names and layout (the exact count shifts by a few bytes with the file name, which is stored inside).</p>
  <h3>Load only what you trust</h3>
  <p>A .pt file is a zip archive holding Python’s pickle format, and pickle can carry code that runs when the file is opened. Always load with <code>torch.load(path, weights_only=True)</code>, which accepts tensors and refuses anything that would run code. For model files from outside, prefer the open <b>safetensors</b> format, which holds only numbers. On an air-gapped system this is part of the supply-chain checks of Stage 12: a model file is software, and it is checked like software.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: when the framework costs time", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU, NumPy 2.5.3), the 784 → 128 → 10 network, median time per call, three separate runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>1 input</th><th>64 inputs</th></tr></thead><tbody>
   <tr><td>PyTorch, 1 thread</td><td>15 µs</td><td>140 to 142 µs</td></tr>
   <tr><td>PyTorch, 4 threads</td><td>16 to 17 µs</td><td>73 to 80 µs</td></tr>
   <tr><td>NumPy, same maths</td><td>9 to 11 µs</td><td>108 to 144 µs</td></tr>
  </tbody></table></div>
  <p>For one input at a time, plain NumPy is faster here: PyTorch spends a few microseconds per operation deciding what to do, and the maths is too small to hide that. More threads do not help a single input either. With a batch of 64, PyTorch’s four threads pay off and it is the fastest.</p>
  <p>The lesson for small devices: a framework’s overhead matters most for small models called one input at a time, such as a controller running every few milliseconds, and there an export to a lean runtime (Stage 12) or plain arrays can win. A small board will give different numbers, and the ranking can change, so run the notebook’s timing cell there before deciding.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where PyTorch runs", body='''
  <div class="ex">
   <div><h3>Open-weight models</h3><p>Llama, Mistral, Qwen and most other open models are published as PyTorch or safetensors weights, and their reference code is PyTorch.</p></div>
   <div><h3>Research to deployment</h3><p>Models are trained in PyTorch and often exported (ONNX, ExecuTorch, llama.cpp formats) for small devices; Stage 12 does this.</p></div>
   <div><h3>Robotics</h3><p>Learned controllers and perception models for ROS 2 robots and drones are usually trained in PyTorch, in simulation, then deployed.</p></div>
   <div><h3>Offline work</h3><p>Nothing in PyTorch needs the internet. Install it once from saved wheels and it runs on an isolated machine.</p></div>
  </div>'''))

S.append(dict(id="devices", toc="GPUs and other devices", num=False, fold=True, h2="The same code on a GPU", body='''
  <p>Every tensor lives on a device. <code>model.to("cuda")</code> and <code>x.to("cuda")</code> move them to an NVIDIA GPU; on a Mac it is <code>"mps"</code>. The rest of the code does not change.</p>
  <p>Both tensors in an operation must be on the same device, or PyTorch stops with an error, the third common error after shapes and dtypes. For small networks like this lesson’s, copying data to a GPU can cost more than the GPU saves; GPUs pay off for big matrices and big batches.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · why a framework, tensors and shapes", ["why", "tensors"]),
         ("Shapes", "Section 3 · the two shape rules and the shape lab", ["shapes"]),
         ("Learn and store", "Sections 4–6 · autograd, modules and saving, the edge corner", ["autograd", "modules", "edge"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A batch of 32 colour images of 64 × 64 pixels (3 channels) has shape…", ["(32, 3, 64, 64)", "(64, 64, 32)", "(32, 4096)", "(3, 32, 64, 64)"], 0, "Batch first, then channels, then height and width.",
   [None, "That drops the channels and puts the batch last.", "That is one channel flattened.", "The batch comes first by habit."]],
  ["Flattening (64, 1, 28, 28) to (64, 784)…", ["moves the pixels into a new order", "only changes how they are read", "drops the colour channel", "needs a copy of every image"], 1, "1 × 28 × 28 = 784 numbers per image, in the same order: only how the same numbers are read changes.",
   ["The order stays the same.", None, "There was one channel to begin with.", "A view of the same memory is enough."]],
 ],
 "q2": [
  ["After loss.backward(), where is the slope of the loss for w?", ["in w.grad", "in loss.grad", "in w itself", "nowhere; it must be computed by hand"], 0, "Each tensor with requires_grad gets its slope in .grad.",
   [None, "The loss is where the backward pass starts.", "w keeps its value.", "Autograd computes it."]],
  ["You run forward and backward twice without clearing. w.grad is…", ["the true slope", "twice the true slope", "zero again", "half the true slope"], 1, "Slopes add up: −0.159 + −0.159 = −0.317.",
   ["The second call adds to the first.", None, "Nothing clears it.", "Nothing averages the two calls."]],
 ],
 "q3": [
  ["How is the weight of nn.Linear(784, 128) stored?", ["(784, 128), inputs first", "(128, 784)", "(128,), one per neuron", "(784,), one per input"], 1, "W has one row per output neuron, as in h = Wx + b: (128, 784).",
   ["That is the transpose.", None, "That is the bias.", "That is one input."]],
  ["Why load model files with weights_only=True?", ["It loads the file much faster", "Pickle can run code; this refuses it", "It uses half the memory", "It is required on CPUs"], 1, "A .pt file is pickle, which can run code when loaded; weights_only=True refuses anything but tensors. A model file from outside is untrusted software until checked.",
   ["Speed is not the point.", None, "Memory is the same.", "Any device can load either way."]],
 ],
 "final": [
  ["Which three things does PyTorch add to NumPy-style arrays?", ["Plotting, files and statistics", "Devices, autograd, ready layers", "Only speed, on any machine", "A web interface for models"], 1, "Tensors on any device (CPU or GPU), automatic slopes, and ready-made layers called modules.",
   ["NumPy and matplotlib cover those.", None, "It is often slower for tiny inputs.", "It has none."]],
  ["(64, 784) @ (784, 128) gives…", ["(784, 784)", "(64, 128)", "(128, 64)", "an error"], 1, "Inner sizes 784 match; the outer ones remain.",
   ["That needs other shapes.", None, "That would be the transpose.", "The inner sizes match."]],
  ["(3, 1) + (1, 4) gives…", ["(3, 4)", "(4, 3)", "(3, 1)", "an error"], 0, "Each size-1 direction stretches to match.",
   [None, "Shapes line up from the right.", "The 4 stretches the 1.", "Sizes of 1 always match."]],
  ["Why does (64, 128) + (64,) fail?", ["64 is too big to add", "It pairs 128 with 64", "Addition always needs equal shapes", "Vectors cannot be added to matrices"], 1, "Broadcasting compares from the right, so it pairs 128 with 64. Use (64, 1) for one number per row.",
   ["Size is not the problem.", None, "Broadcasting allows unequal shapes.", "(128,) works fine."]],
  ["What does loss.backward() do?", ["Undoes the last training step", "Fills each .grad, walking back", "Updates every weight by its slope", "Prints the loss and its slope"], 1, "It walks the recorded graph backwards and fills each .grad: Lesson 20’s backward pass, done for you.",
   ["Nothing is undone.", None, "The optimiser updates them (Lesson 22).", "It prints nothing."]],
  ["The 784 → 128 → 10 model saved with torch.save is about…", ["4 KB", "400 KB", "40 MB", "101,770 bytes"], 1, "About 409 KB: 101,770 floats × 4 bytes plus names.",
   ["Far too small.", None, "A hundred times too big.", "That is the count of numbers, not bytes."]],
  ["On the course machine, for one input at a time, NumPy took 9 to 11 µs and PyTorch 15 to 17 µs. Why?", ["PyTorch does more maths per input", "Its per-call overhead dominates", "NumPy quietly used the GPU", "PyTorch used one thread only"], 1, "PyTorch’s per-operation overhead is large next to such a small calculation; it matters for tiny models called one input at a time.",
   ["The maths is the same.", None, "Neither used a GPU.", "Four threads did not help either."]],
  ["A colleague sends model.pt from an unknown source. Best first step?", ["torch.load it, then test it", "Load weights only; check its origin", "Rename it so it cannot run", "Open it in a text editor first"], 1, "Load it with weights_only=True, or ask for safetensors, and check where it came from: treat model files as software from outside.",
   ["A plain load can run code inside it.", None, "The name changes nothing.", "It is a zip archive, not text."]],
 ],
}

LAB = r'''
const $=id=>document.getElementById(id);let op='@';
const parse=s=>{s=s.trim().replace(/^\(|\)$/g,'');if(!s)return [];const p=s.split(/[ ,x×]+/).filter(Boolean).map(Number);return p.every(n=>Number.isInteger(n)&&n>0)?p:null};
const fmt=a=>'('+a.join(', ')+(a.length===1?',':'')+')';
function bcast(a,b){const n=Math.max(a.length,b.length),out=[];for(let i=1;i<=n;i++){const x=a[a.length-i]??1,y=b[b.length-i]??1;
 if(x!==y&&x!==1&&y!==1)return {err:`from the right, direction ${i}: ${x} and ${y} are different and neither is 1`};out.unshift(Math.max(x,y))}return {shape:out}}
function matmul(a,b){if(!a.length||!b.length)return {err:'both need at least one direction'};
 let A=a.slice(),B=b.slice(),dropA=false,dropB=false;if(A.length===1){A=[1,A[0]];dropA=true}if(B.length===1){B=[B[0],1];dropB=true}
 const k1=A[A.length-1],k2=B[B.length-2];if(k1!==k2)return {err:`inner sizes differ: A’s last size is ${k1}, B’s ${B.length===2&&!dropB?'first':'second-to-last'} size is ${k2}`};
 const bb=bcast(A.slice(0,-2),B.slice(0,-2));if(bb.err)return {err:'batch sizes: '+bb.err};
 let out=bb.shape.concat([A[A.length-2],B[B.length-1]]);if(dropB)out.splice(out.length-1,1);if(dropA)out.splice(out.length-(dropB?1:2),1);return {shape:out}}
const PRE=[['64, 784','@','784, 128'],['64, 128','+','128'],['3, 1','+','1, 4'],['64, 128','+','64'],['64, 784','@','128, 784'],['8, 64, 784','@','784, 128']];
$('shop').innerHTML='<span class="small" style="align-self:center">Operation</span><button data-o="@" aria-pressed="true">A @ B</button><button data-o="+" aria-pressed="false">A + B</button>';
const setop=o=>{op=o;$('shop').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c.dataset.o===o))};
$('shop').querySelectorAll('button').forEach(b=>b.onclick=()=>{setop(b.dataset.o);draw()});
$('shpre').innerHTML='<span class="small" style="align-self:center;width:100%">Examples</span>'+PRE.map((p,i)=>`<button data-i="${i}">${fmt(parse(p[0]))} ${p[1]} ${fmt(parse(p[2]))}</button>`).join('');
$('shpre').querySelectorAll('button').forEach(b=>b.onclick=()=>{const p=PRE[+b.dataset.i];$('shA').value=p[0];$('shB').value=p[2];setop(p[1]);draw()});
function draw(){const a=parse($('shA').value),b=parse($('shB').value);let r,why='';
 if(!a||!b){$('shres').innerHTML='<div><span>Result</span><b class="num">type whole numbers, e.g. 64, 784</b></div>';$('shwhy').textContent='';return}
 r=op==='@'?matmul(a,b):bcast(a,b);
 if(r.err){$('shres').innerHTML=`<div><span>A ${op} B</span><b class="num" style="color:var(--hot)">error</b></div>`;why='PyTorch would stop: '+r.err+'.'}
 else{const n=r.shape.reduce((s,v)=>s*v,1);$('shres').innerHTML=`<div><span>A ${op} B has shape</span><b class="num">${fmt(r.shape)}</b></div><div><span>Numbers in the result</span><b class="num">${n.toLocaleString('en')}</b></div>`;
  why=op==='@'?'Inner sizes match; the outer sizes and any batch sizes remain.':'Lined up from the right, each pair is equal or has a 1, which stretches.'}
 $('shwhy').textContent=why}
['shA','shB'].forEach(i=>$(i).oninput=draw);draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch. Colab has it already. On your own computer, install it once (see the lesson page for the offline way). "
            "The in-browser lab (JupyterLite) cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, platform
torch.manual_seed(0)
print("PyTorch", torch.__version__, "| NumPy", np.__version__, "| threads", torch.get_num_threads(), "| GPU available:", torch.cuda.is_available())
print("machine:", platform.machine(), platform.processor() or "")'''

LESSON = dict(
    num=21, slug="21-pytorch", stage=4, stage_name="Neural networks and PyTorch", concept="pytorch",
    title="PyTorch: tensors, autograd and modules", short="PyTorch",
    lede="The framework behind most open models, used offline on a plain CPU. You will read and predict tensor shapes, let autograd reproduce Lesson 20’s slopes, build and save a network as a module, load model files safely, and measure when the framework is faster than plain arrays and when it is not.",
    minutes=45, needs="needs Lesson 20",
    sections=S, route=ROUTE, quiz=QUIZ, js=[LAB], browser=False,
    notebook="lesson-21-pytorch.ipynb",
    nb_intro="Now type it yourself. The notebook builds and reshapes tensors, tries both shape rules and the errors they give, reproduces the Lesson 20 slopes with autograd, shows slopes adding up, builds the 784 → 128 → 10 model, saves and safely loads it, and times PyTorch against NumPy on your machine.",
    nb_note="This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once PyTorch is installed. For a CPU-only install, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> to the pip commands below.",
    pip="torch numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("pytorch", "PyTorch"), ("tensor", "tensor"), ("shape", "shape"), ("broadcasting", "broadcasting"), ("autograd", "autograd")],
    prev=("Lesson 20 · Backpropagation by hand", "The chain rule, backwards.", "../20-backprop/"),
    next=("Lesson 22 · The training loop", "An MLP trained end to end.", "../22-training-loop/"),
    next_text="Next, Lesson 22: the training loop, where these pieces train a real digit reader end to end, with batches, an optimiser, validation and checkpoints.",
    read='<a href="../../sources/#src-raschka">Raschka, Build a Large Language Model (From Scratch)</a>, Appendix A, Introduction to PyTorch (tensors, autograd, a multilayer network, the training loop, and running on a GPU). Read it after the lesson.',
)

CHEAT = dict(
    lede="Tensors and shapes, the matrix-product and broadcasting rules, autograd, modules, saving and safe loading, and what the framework costs. Prints on one sheet.",
    key_aria="A of shape n by k, matrix times B of shape k by m, gives shape n by m",
    key=[(None, "(n, k) @ (k, m)", "Matrix product", "inner sizes must match"), ("→", "(n, m)", "Result", "the outer sizes remain")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#pytorch">PyTorch</a> gives <a href="../../../glossary/#tensor">tensors</a> that live on a CPU or GPU, <a href="../../../glossary/#autograd">autograd</a> that does the backward pass, and modules that hold weights. It runs offline once installed.</p>'),
     dict(h="Shape rules", body='<table><tr><td>(64, 784) @ (784, 128)</td><td class="eq">(64, 128)</td></tr><tr><td>(64, 128) + (128,)</td><td class="eq">(64, 128)</td></tr><tr><td>(3, 1) + (1, 4)</td><td class="eq">(3, 4)</td></tr><tr><td>(64, 128) + (64,)</td><td>error: compare from the right</td></tr><tr><td>(64, 1, 28, 28) flattened</td><td class="eq">(64, 784)</td></tr></table>'),
     dict(h="Autograd", body='<ul><li><code>requires_grad=True</code>, forward, then <code>loss.backward()</code>.</li><li>Slopes land in <code>.grad</code>: w −0.159, b −0.106.</li><li>They add up: clear them before each backward pass.</li></ul>'),
     dict(h="Modules and files", body='<ul><li><code>nn.Linear(784, 128)</code>: weight (128, 784).</li><li>784 → 128 → 10: 101,770 parameters, file about 409 KB.</li><li>Load with <code>weights_only=True</code>; prefer safetensors from outside.</li></ul>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz: one input, NumPy 9 to 11 µs vs PyTorch 15 to 17 µs.</li><li>64 inputs: PyTorch with 4 threads 73 to 80 µs, fastest.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Common errors", body='<ul><li>Shapes: write them down, apply the two rules.</li><li>Types: float32 vs float64 vs integers.</li><li>Devices: both tensors on the same CPU or GPU.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>import torch, torch.nn as nn\nmodel = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))\nloss = nn.functional.cross_entropy(model(x), y)\nloss.backward()                                   # fills p.grad for every parameter\ntorch.save(model.state_dict(), "m.pt"); model.load_state_dict(torch.load("m.pt", weights_only=True))</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch, so use Colab or your own computer; it needs no internet once PyTorch is installed. "
          "It follows the lesson: tensors and shapes, the two shape rules, autograd, modules, saving and safe loading, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Tensors and shapes"),
 ("code", "imgs = torch.randn(64, 1, 28, 28)\nflat = imgs.flatten(1)                     # same numbers, read as rows of 784\nprint(\"images\", tuple(imgs.shape), \"-> flat\", tuple(flat.shape), \"| type\", flat.dtype, \"| bytes\", flat.nelement() * flat.element_size())\nprint(\"same memory:\", flat.data_ptr() == imgs.data_ptr())\na = np.arange(6.0).reshape(2, 3); t = torch.from_numpy(a)\nprint(\"from NumPy:\", t.dtype, \"(NumPy defaults to float64; PyTorch layers use float32, so convert with .float())\")"),
 ("md", "## 2. The two shape rules, and their errors"),
 ("code", "tries = [(\"(64, 784) @ (784, 128)\", lambda: torch.ones(64, 784) @ torch.ones(784, 128)),\n         (\"(64, 128) + (128,)\",     lambda: torch.ones(64, 128) + torch.ones(128)),\n         (\"(3, 1) + (1, 4)\",        lambda: torch.ones(3, 1) + torch.ones(1, 4)),\n         (\"(8, 64, 784) @ (784, 128)\", lambda: torch.ones(8, 64, 784) @ torch.ones(784, 128)),\n         (\"(64, 128) + (64,)\",      lambda: torch.ones(64, 128) + torch.ones(64)),\n         (\"(64, 128) + (64, 1)\",    lambda: torch.ones(64, 128) + torch.ones(64, 1)),\n         (\"(64, 784) @ (128, 784)\", lambda: torch.ones(64, 784) @ torch.ones(128, 784))]\nfor name, f in tries:\n    try:\n        print(f\"{name:>28} -> {tuple(f().shape)}\")\n    except RuntimeError as e:\n        print(f\"{name:>28} -> error: {str(e).splitlines()[0]}\")"),
 ("md", "## 3. Autograd reproduces Lesson 20"),
 ("code", "x = torch.tensor(1.5)\nw = torch.tensor(0.8, requires_grad=True); b = torch.tensor(-0.2, requires_grad=True)\nloss = (torch.sigmoid(w * x + b) - 1) ** 2\nprint(\"recorded graph ends with:\", loss.grad_fn)\nloss.backward()\nprint(f\"w.grad = {w.grad.item():.7f}  b.grad = {b.grad.item():.7f}   (by hand: -0.1586313, -0.1057542)\")\n\nloss = (torch.sigmoid(w * x + b) - 1) ** 2; loss.backward()\nprint(f\"after a second backward without clearing: w.grad = {w.grad.item():.7f}\")\nw.grad = None; b.grad = None\nloss = (torch.sigmoid(w * x + b) - 1) ** 2; loss.backward()\nprint(f\"cleared first: w.grad = {w.grad.item():.7f}\")"),
 ("md", "## 4. The XOR network: autograd against hand-written backprop"),
 ("code", "X = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1.0]], dtype=torch.float64); T = torch.tensor([0, 1, 1, 0.0], dtype=torch.float64)\nW1 = torch.tensor([[0.6, -0.5], [-0.4, 0.7]], dtype=torch.float64, requires_grad=True); b1 = torch.tensor([0.1, 0.2], dtype=torch.float64, requires_grad=True)\nw2 = torch.tensor([0.5, 0.4], dtype=torch.float64, requires_grad=True); b2 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)\nH = torch.tanh(X @ W1.T + b1); Y = torch.sigmoid(H @ w2 + b2)\nloss = torch.nn.functional.binary_cross_entropy(Y, T); loss.backward()\n\nHn, Yn, Xn, Tn = H.detach().numpy(), Y.detach().numpy(), X.numpy(), T.numpy()      # Lesson 20, by hand\nd2 = (Yn - Tn) / 4; d1 = np.outer(d2, w2.detach().numpy()) * (1 - Hn ** 2)\nprint(f\"loss {loss.item():.4f}\")\nprint(\"largest gap, W1:\", float(np.abs(W1.grad.numpy() - d1.T @ Xn).max()), \"| w2:\", float(np.abs(w2.grad.numpy() - Hn.T @ d2).max()))"),
 ("md", "## 5. Modules, saving and safe loading"),
 ("code", "import os, tempfile, zipfile\nfrom torch import nn\nmodel = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))\nprint(model)\nprint(\"parameters:\", sum(p.numel() for p in model.parameters()), \"| shapes:\", [tuple(p.shape) for p in model.parameters()])\npath = os.path.join(tempfile.gettempdir(), \"lesson21-model.pt\")\ntorch.save(model.state_dict(), path)\nprint(\"file bytes:\", os.path.getsize(path), \"| inside the zip:\", zipfile.ZipFile(path).namelist()[:3], \"...\")\nmodel2 = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))\nmodel2.load_state_dict(torch.load(path, weights_only=True))\nx = torch.randn(5, 784)\nprint(\"same answers after loading:\", torch.equal(model(x), model2(x)))"),
 ("md", "## 6. Edge corner: time it on this machine\n\nThe lesson’s numbers come from the course machine. These are yours; on a small board, run this cell there."),
 ("code", "import time\ndef median_time(f, n):\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\nx1, x64 = torch.randn(1, 784), torch.randn(64, 784)\nW1n, b1n = model[0].weight.detach().numpy(), model[0].bias.detach().numpy()\nW2n, b2n = model[2].weight.detach().numpy(), model[2].bias.detach().numpy()\nnp_model = lambda X: np.maximum(X @ W1n.T + b1n, 0) @ W2n.T + b2n\nthreads = torch.get_num_threads()\nwith torch.inference_mode():\n    for th in sorted({1, threads}):\n        torch.set_num_threads(th)\n        print(f\"PyTorch, {th} thread(s): 1 input {median_time(lambda: model(x1), 1000) * 1e6:6.1f} us | 64 inputs {median_time(lambda: model(x64), 300) * 1e6:6.1f} us\")\ntorch.set_num_threads(threads)\nprint(f\"NumPy:                 1 input {median_time(lambda: np_model(x1.numpy()), 1000) * 1e6:6.1f} us | 64 inputs {median_time(lambda: np_model(x64.numpy()), 300) * 1e6:6.1f} us\")"),
 ("md", "## Try changing this\n\n- In section 2, make `(64, 128) + (64,)` work two ways: `.unsqueeze(1)` and `.view(64, 1)`.\n- In section 3, use `torch.no_grad()` around the forward pass. What does `backward()` say then?\n- In section 6, time a batch of 1,024. Where does PyTorch with all threads pull ahead of NumPy?"),
]

F = "../lessons/21-pytorch/"
TERMS = [
 dict(id="pytorch", name="PyTorch", also="torch", defn="An open-source framework for neural networks: tensors that live on a CPU or GPU, automatic slopes (autograd), and ready layers. Most open-weight models are published for it.",
      phys="Lesson 20’s hand-written backward pass in one line, loss.backward(), running offline on a plain CPU.", first=(F + "#why", "Lesson 21 · 1 Why PyTorch"), rel=["tensor", "autograd"]),
 dict(id="tensor", name="Tensor", also="n-dimensional array", defn="A block of numbers with a shape and a number type, such as a batch of images (64, 1, 28, 28) in 32-bit floats. In PyTorch it can also carry slopes and live on a GPU.",
      phys="A stack of 64 grey photos, each 28 rows of 28 pixel brightnesses.", first=(F + "#tensors", "Lesson 21 · 2 Tensors and shapes"), rel=["shape", "matrix", "vector"]),
 dict(id="broadcasting", name="Broadcasting", also="broadcast", defn="The rule that lets tensors of different shapes be combined: shapes are lined up from the right, and each pair of sizes must be equal or one of them 1, which is stretched to match.",
      phys="Adding one bias vector of 128 to all 64 images’ rows at once.", first=(F + "#shapes", "Lesson 21 · 3 The shape lab"), rel=["tensor", "shape"]),
 dict(id="autograd", name="Autograd", also="automatic differentiation", defn="A framework feature that records the operations of the forward pass and then computes the slope of the loss for every marked tensor by running backpropagation automatically.",
      phys="PyTorch gives w.grad = −0.159 for Lesson 20’s neuron, the value worked out by hand.", first=(F + "#autograd", "Lesson 21 · 4 Autograd"), rel=["backpropagation", "computation-graph"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l21_yt.py"))
