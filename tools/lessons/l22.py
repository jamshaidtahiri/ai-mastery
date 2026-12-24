"""Lesson 22 · The training loop: an MLP end to end. Every number recomputed in the notebook; curves from l22_make_data.py.
Data: scikit-learn digits (bundled, no download), 1,797 images of 8 x 8, split 60/20/20 stratified with random_state 0: 1,078 / 359 / 360.
Model 64 -> 64 -> 10 with ReLU: 4,810 parameters. Seed 0, batch 32: 34 batches per epoch, 30 epochs = 1,020 steps.
First batch (SGD, lr 1): loss 2.342 (ln 10 = 2.303; mean probability of the right digit 0.097); after one step the same batch scores 2.195.
After 30 epochs (train loss, val acc): SGD 0.001 2.249, 25.4%; 0.01 1.102, 83.6%; 0.1 0.098, 96.9% (best 97.5% at epoch 22);
SGD 1 0.0048, 98.3% (best 98.3% at epoch 28; lowest val loss 0.075 at epoch 24, 0.081 at 30); SGD 5 stuck at 10%;
Adam 0.001 0.109, 97.2%; Adam 0.01 0.0031, 97.8% (best 98.1% at 22). Best run on validation: SGD lr 1, epoch 28 -> test 96.9%, measured once.
Same seed, same machine: identical curves (checked).
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), four runs: 30 epochs 0.44-0.53 s with 1 or 4 threads;
one image 12-13.8 us, all 360 test images 51-56 us; state_dict file 21,459 bytes; Adam keeps 2 extra numbers per parameter."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

CURVES = json.load(open(os.path.join(os.path.dirname(__file__), "l22_curves.json")))
G = "../../glossary/#"
S = []
S.append(dict(id="data", toc="The data", h2="The task: read handwritten digits", body=f'''
  <p>Time to train a real network, start to finish, in the way every PyTorch project does it. The task: read handwritten digits from tiny 8 × 8 pictures. The 1,797 pictures come with the scikit-learn library itself, so nothing is downloaded and the whole lesson runs offline.</p>
  <p>Each picture is 64 brightness values from 0 to 16; dividing by 16 puts them between 0 and 1. As in Lesson 9, the pictures are split three ways, keeping the same share of each digit in every part:</p>
  <div class="ex">
   <div><h3>Training: 1,078</h3><p>The network learns from these.</p></div>
   <div><h3>Validation: 359</h3><p>Used to choose settings and the best moment to stop.</p></div>
   <div><h3>Test: 360</h3><p>Looked at once, at the very end, for an honest score.</p></div>
  </div>'''))

S.append(dict(id="model", toc="Model and loss", h2="The model and the loss at the start", body=f'''
  <p>The model is a small <a href="{G}multilayer-perceptron">multilayer perceptron</a>: 64 inputs, a hidden layer of 64 ReLU neurons, and 10 outputs, one per digit. It has 64 × 64 + 64 + 64 × 10 + 10 = <b>4,810</b> parameters. The ten outputs are raw scores; the <a href="{G}softmax">softmax</a> of Lesson 8 turns them into probabilities, and the loss is the <a href="{G}cross-entropy">cross-entropy</a>: minus the log of the probability given to the right digit.</p>
  <h3>Worked example: what should the first loss be?</h3>
  <p>Before training, the small random weights make the network guess each digit with about equal chance, 1 in 10. The loss is then −ln(0.1) = ln 10 = <b>2.303</b>. The first batch really scores 2.342, with the right digit getting 0.097 on average. A first loss far from ln 10 is the earliest sign of a bug, such as forgotten scaling or the wrong labels, and it costs one line to check.</p>
  {quizbox("q1")}'''))

STEP = stepper_html("loopsteps", "Worked example: one training step",
    "The first batch of 32 pictures, SGD with learning rate 1. Press Play, or use Back and Next.",
    "Step-through of the five lines of a training step with the numbers of the first batch", "0 0 440 230")
S.append(dict(id="loop", toc="The loop", h2="The loop: five lines, a thousand times", body=f'''
  <p>Every <a href="{G}training-loop">training loop</a> has the same heart. For each <a href="{G}mini-batch">mini-batch</a> of examples:</p>
  <pre><code>logits = model(xb)                    # 1 forward
loss = F.cross_entropy(logits, yb)    # 2 loss
opt.zero_grad()                       # 3 clear old slopes (Lesson 21)
loss.backward()                       # 4 backpropagation (Lesson 20)
opt.step()                            # 5 move every weight downhill</code></pre>
  {STEP}
  <p>The <a href="{G}optimiser">optimiser</a> in line 5 is gradient descent from Lesson 4, applied to all 4,810 parameters at once. One pass through all 1,078 training pictures, 34 batches of 32 (the last one smaller), is an <a href="{G}epoch">epoch</a>. Thirty epochs are 1,020 steps. The batches are shuffled each epoch, so every step sees a different mix of digits.</p>'''))

S.append(dict(id="lab", toc="The training lab", h2="Try it: seven real training runs", body='''
  <p>These curves were recorded from real runs of this lesson’s notebook on the course machine: same data, same starting weights, only the optimiser and its learning rate changed. Pick a run. The left chart shows the loss on the training set (solid) and on the validation set (dashed); the right chart shows validation accuracy, epoch by epoch.</p>
  <div class="btns" id="trrun" role="group" aria-label="Training run"></div>
  <svg id="tr" class="fig2" viewBox="0 0 520 230" role="img" aria-label="Loss and validation accuracy for 30 epochs of the chosen run"></svg>
  <div class="res" id="trres" aria-live="polite"></div>
  <p>With SGD, 0.001 barely moves in 30 epochs and 0.01 is still climbing. 0.1 and 1 both reach about 97 to 98%. At 5 the steps are so large that the network falls into a state where it guesses one digit for everything, and stays at 10%.</p>
  <p>Adam reaches a good score at both its usual settings, which is why it is the common first choice. Also look at SGD 1: the training loss keeps falling, but the validation loss is lowest at epoch 24 and then creeps up. The network has started to learn its training pictures by heart.</p>'''))

S.append(dict(id="valid", toc="Validation and checkpoints", h2="Keep the best, then test once", body=f'''
  <p>After each epoch the loop measures the validation set, without training: <code>model.eval()</code> and <code>torch.no_grad()</code>, so no slopes are recorded and layers that behave differently in training (dropout, later) switch to their answering mode. Whenever validation accuracy beats its best so far, save a <a href="{G}checkpoint">checkpoint</a>: a copy of the weights. When it has not improved for a while, stop. That is <a href="{G}early-stopping">early stopping</a>, the cheapest guard against overfitting.</p>
  <h3>Worked example: choosing, then testing</h3>
  <ul class="work">
   <li>Best validation accuracy of the seven runs: SGD with learning rate 1, <b>98.3%</b> at epoch 28 (Adam 0.01 reached 98.1% at epoch 22).</li>
   <li>Load that checkpoint and score the 360 test pictures, once: <b>96.9%</b>.</li>
  </ul>
  <p>The test score is lower, and that is expected. We picked the run and the epoch because they did well on validation, so validation is a little flattering; the test set took no part in any choice. With 359 validation pictures one picture is 0.28 percentage points, so differences of a point or less between runs are mostly luck (Lesson 9).</p>
  <p>Early stopping has its own setting, the patience: how many epochs without improvement to wait. With a patience of 5, the SGD 1 run stops after 20 epochs and keeps epoch 15, at 98.1%, a little below the 98.3% that waiting until epoch 28 found. Waiting longer costs time; stopping sooner risks missing a later best.</p>
  {quizbox("q2")}'''))

S.append(dict(id="optim", toc="SGD and Adam", h2="Optimisers: SGD and Adam", body=f'''
  <p>Plain SGD moves every weight by learning rate × slope. <a href="{G}adam">Adam</a> (Lesson 4’s go-further) keeps two running averages per parameter, of its slope and of its squared slope, and gives each parameter its own step size: weights with small, steady slopes get relatively larger steps.</p>
  <p>That makes it far less sensitive to the learning rate, as the lab showed. Its price is memory: two extra numbers for every parameter, so during training Adam holds the weights, their slopes and two averages, four numbers per parameter instead of SGD’s two.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: train big, run small", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), four separate runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what</th><th>result</th></tr></thead><tbody>
   <tr><td>30 epochs of training (1,020 steps)</td><td>0.44 to 0.53 s, the same with 1 or 4 threads</td></tr>
   <tr><td>reading one digit</td><td>12 to 14 µs</td></tr>
   <tr><td>reading all 360 test digits at once</td><td>51 to 56 µs</td></tr>
   <tr><td>saved weights (state_dict file)</td><td>21,459 bytes</td></tr>
  </tbody></table></div>
  <p>This network is so small that extra threads do not help even in training: each batch is too little work to share out. A model this size trains in under a second on any laptop and its file fits easily in a microcontroller’s flash memory.</p>
  <p>For real models the pattern is the same but stretched: train on the biggest machine available, then copy only the weights to the small device, which only answers. During training Adam needs four numbers per parameter, here about 77 KB; at answering time only the 4,810 weights remain. Times on a Raspberry Pi or a microcontroller will differ, so run the notebook’s timing cell there.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this loop runs", body='''
  <div class="ex">
   <div><h3>Everything that learns</h3><p>Image models, speech models and language models all train with these five lines; the model and the data loader change, the loop does not.</p></div>
   <div><h3>Mail and forms</h3><p>Reading handwritten digits on envelopes and cheques was one of the first commercial uses of neural networks, in the 1990s.</p></div>
   <div><h3>Sensors on small boards</h3><p>A network of this size classifies a few seconds of accelerometer or vibration data on a microcontroller: a fall, a gesture, a failing bearing.</p></div>
   <div><h3>Fine-tuning</h3><p>Adapting an open model to your own documents (Stage 6) is this same loop, run on a pretrained model with a smaller learning rate.</p></div>
  </div>'''))

S.append(dict(id="repro", toc="Getting the same result twice", num=False, fold=True, h2="Getting the same result twice", body='''
  <p>Random numbers appear in three places: the starting weights, the shuffling of batches, and the data split. Fixing all three seeds (<code>torch.manual_seed(0)</code>, a seeded <code>torch.Generator</code> for the data loader, and <code>random_state=0</code> for the split) gave identical curves on the course machine run after run.</p>
  <p>On another processor or another PyTorch version, the order in which numbers are added can differ, and float rounding then shifts results in the last digits; Colab may show 96.7% where this page says 96.9%. For a decision, run several seeds and look at the spread, not one run.</p>'''))

ROUTE = [("The setup", "Sections 1–2 · the data, the model and the first loss", ["data", "model"]),
         ("The loop", "Sections 3–4 · five lines, and seven real runs", ["loop", "lab"]),
         ("Do it properly", "Sections 5–7 · validation and checkpoints, optimisers, the edge corner", ["valid", "optim", "edge"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A new 10-class network gives a first loss of 2.30. What does that suggest?", ["A bug in the loss function", "Even guessing, as expected", "It has already learned a lot", "The learning rate is too high"], 1, "It is guessing evenly, as expected: untrained, each class gets about 1 in 10, and ln 10 ≈ 2.30.",
   ["That is exactly the healthy start.", None, "Learning would push it below 2.30.", "Nothing has been trained yet."]],
  ["How many parameters does 64 → 64 → 10 have?", ["4,810", "4,736", "138", "640"], 0, "64 × 64 + 64 + 64 × 10 + 10.",
   [None, "That leaves out the biases.", "That adds the sizes.", "That is only the second layer’s weights."]],
 ],
 "q2": [
  ["Why is the test score measured only once, at the end?", ["It is too slow to run often", "Looking at it would make it flatter", "PyTorch allows it only once", "It has the fewest pictures"], 1, "Any choice made by looking at it would make it flattering, as validation is: the test set must take no part in any decision.",
   ["It takes microseconds.", None, "There is no such rule.", "The validation set is about the same size."]],
  ["Validation loss is lowest at epoch 24 and then rises while training loss keeps falling. This is…", ["underfitting the training data", "overfitting starting: stop near 24", "a bug in the validation code", "a learning-rate warm-up ending"], 1, "It is the start of overfitting; early stopping keeps the checkpoint from the best epoch.",
   ["Training loss is still falling fast.", None, "It is the normal course of training.", "Nothing changed the learning rate."]],
 ],
 "q3": [
  ["How much memory does Adam need during training, per parameter, counting the weight itself?", ["1 number", "2 numbers", "4 numbers", "10 numbers"], 2, "The weight, its slope, and two running averages.",
   ["That is answering only.", "That is plain SGD: weight and slope.", None, "Far too many."]],
  ["In the lab, why did SGD with learning rate 5 stay at 10% accuracy?", ["It needed far more epochs", "Huge steps; it guessed one digit", "Only Adam can train this network", "The data was labelled wrongly"], 1, "The steps were so large that the network fell into guessing one digit for everything: 10% is one digit out of ten.",
   ["Other rates got far in the same 30 epochs.", None, "SGD works at 0.1 and 1.", "The same data trained well in other runs."]],
 ],
 "final": [
  ["What are the five lines of a training step, in order?", ["backward, forward, step, loss, zero_grad", "forward, loss, zero_grad, backward, step", "step, forward, loss, backward, zero_grad", "loss, forward, step, backward, zero_grad"], 1, "Predict, score, clear, find slopes, move.",
   ["The forward pass must come before backward.", None, "Stepping first uses old slopes.", "The loss needs the forward pass first."]],
  ["What is an epoch?", ["One training step on one batch", "One pass through all examples", "One batch of 32 pictures", "One check on validation data"], 1, "One pass through all the training examples: here 34 batches of up to 32 pictures.",
   ["A step uses one batch.", None, "An epoch has many batches.", "Validation usually runs once per epoch."]],
  ["Why call model.eval() and torch.no_grad() when measuring validation?", ["To make training run faster", "No slopes kept, answering mode", "To lower the learning rate", "To shuffle the validation data"], 1, "To answer without recording slopes, with every layer in answering mode: validation must not change the model.",
   ["It does not train at all.", None, "The rate is unchanged.", "Shuffling is for training batches."]],
  ["The run with the best validation score got 98.3% there and 96.9% on test. Why lower?", ["The test set is labelled wrongly", "It was chosen for that score", "Testing uses fewer layers", "The model forgot some digits"], 1, "We chose it for its validation score, so validation flatters it: choosing by a score makes that score optimistic.",
   ["It is a fair sample.", None, "It is the same model.", "The weights did not change."]],
  ["Which learning rate learned least in 30 epochs of SGD?", ["0.001", "0.1", "1", "Adam 0.001"], 0, "Validation accuracy only reached 25%.",
   [None, "That reached about 97%.", "That reached about 98%.", "That reached about 97%."]],
  ["What does early stopping keep?", ["The weights after the last epoch", "Weights from the best epoch", "The first weights, before training", "An average over all the epochs"], 1, "A checkpoint of the weights from the epoch with the best validation score, saved whenever validation improves.",
   ["Those may already be overfitting.", None, "Those are untrained.", "That is a different technique."]],
  ["Why did 4 threads not speed up training on the course machine?", ["Threads are broken in PyTorch", "Each batch is too little work", "PyTorch quietly used one thread", "The data was read from disk"], 1, "Each batch is too little work to share out: tiny models gain little from parallel work.",
   ["They help with bigger batches (Lesson 21).", None, "It used four.", "The data was in memory."]],
  ["Why can this lesson run on an air-gapped machine?", ["It needs no data at all", "The digits ship with scikit-learn", "It runs in Colab, not locally", "It downloads the data only once"], 1, "The digits ship inside scikit-learn and PyTorch needs no network: nothing is fetched at run time.",
   ["It uses 1,797 pictures.", None, "Colab is optional.", "Nothing is downloaded at all."]],
 ],
}

LOOP = r'''
const LINES=[['logits = model(xb)','forward: 32 pictures → 32 × 10 scores'],['loss = F.cross_entropy(logits, yb)','loss 2.342 (ln 10 = 2.303)'],['opt.zero_grad()','clear any old slopes'],['loss.backward()','slopes for all 4,810 parameters'],['opt.step()','w ← w − 1 × slope']];
function draw(st){let h='';LINES.forEach(([c,n],i)=>{const y=22+i*40,on=i===st-1,done=i<st-1;
 h+=`<rect x="6" y="${y-16}" width="428" height="32" rx="7" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':'var(--line)'}"/>`;
 h+=`<text x="16" y="${y+4}" style="font:600 12.5px var(--f-mono);fill:${on||done||st===6?'var(--ink)':'var(--mute)'}">${i+1}  ${c}</text>`;
 if(on||done||st===6)h+=`<text x="428" y="${y+4}" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">${n}</text>`});
 if(st===6)h+=`<text x="220" y="226" text-anchor="middle" style="font:700 13px var(--f-body);fill:var(--hot)">same batch again: loss 2.342 → 2.195</text>`;
 return h}
const SS=[['The batch','32 shuffled pictures and their digits, e.g. 3, 1, 1, 7, 8, …','xb: (32, 64) · yb: (32,)'],
 ['1 Forward','The model turns each picture into 10 scores.','logits: (32, 10)'],
 ['2 Loss','Untrained, the right digit gets 0.097 on average.','loss = <mark>2.342</mark>, close to ln 10 = 2.303'],
 ['3 Clear','Slopes add up in PyTorch, so clear them first.','every p.grad = None'],
 ['4 Backward','Autograd fills a slope for every weight and bias.','4,810 slopes, overall size 0.45'],
 ['5 Step','SGD moves each parameter against its slope.','<mark>same batch now scores 2.195</mark>; 1,019 more steps to go']];
AM.stepper('loopsteps',{steps:SS,draw});
'''

LAB = "const RUNS=" + json.dumps(CURVES) + ";\n" + r'''
const NAMES={'sgd0.001':'SGD 0.001','sgd0.01':'SGD 0.01','sgd0.1':'SGD 0.1','sgd1':'SGD 1','sgd5':'SGD 5','adam0.001':'Adam 0.001','adam0.01':'Adam 0.01'};
const $=id=>document.getElementById(id);let cur='sgd1';
$('trrun').innerHTML=Object.keys(NAMES).map(k=>`<button data-k="${k}" aria-pressed="${k===cur}">${NAMES[k]}</button>`).join('');
$('trrun').querySelectorAll('button').forEach(b=>b.onclick=()=>{cur=b.dataset.k;$('trrun').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
function panel(x0,title,ymax,ticks,series){const W=210,H=150,y0=40,X=e=>x0+e*W/30,Y=v=>y0+H-Math.min(v,ymax)/ymax*H;let h='';
 h+=`<text x="${x0}" y="24" style="font:700 13px var(--f-body);fill:var(--ink)">${title}</text>`;
 ticks.forEach(t=>{h+=`<line x1="${x0}" y1="${Y(t)}" x2="${x0+W}" y2="${Y(t)}" style="stroke:var(--line);stroke-width:${t?0.6:1.4}"/><text x="${x0-6}" y="${Y(t)+4}" text-anchor="end" style="font:500 12px var(--f-mono);fill:var(--mute)">${t}</text>`});
 [0,10,20,30].forEach(e=>h+=`<text x="${X(e)}" y="${y0+H+16}" text-anchor="middle" style="font:500 12px var(--f-mono);fill:var(--mute)">${e}</text>`);
 h+=`<text x="${x0+W}" y="${y0+H+30}" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">epoch</text>`;
 series.forEach(([vals,col,dash])=>{h+=`<path d="${vals.map((v,e)=>(e?'L':'M')+X(e).toFixed(1)+' '+Y(v).toFixed(1)).join('')}" style="fill:none;stroke:${col};stroke-width:2.5;${dash?'stroke-dasharray:6 4':''}"/>`});
 return h}
function draw(){const R=RUNS[cur];const tl=R.map(r=>r[0]),va=R.map(r=>r[1]),vl=R.map(r=>r[2]);
 let h=panel(34,'Loss',2.5,[0,0.5,1,1.5,2,2.5],[[tl,'var(--hot)',0],[vl,'var(--acc)',1]]);
 h+=panel(300,'Validation accuracy',1,[0,0.25,0.5,0.75,1],[[va,'var(--acc)',0]]);
 $('tr').innerHTML=h;
 let be=0;va.forEach((v,e)=>{if(v>va[be])be=e});let ml=0;vl.forEach((v,e)=>{if(v<vl[ml])ml=e});
 $('trres').innerHTML=`<div><span>After 30 epochs: training loss</span><b class="num">${tl[30].toFixed(4)}</b></div><div><span>Validation accuracy</span><b class="num">${(va[30]*100).toFixed(1)}%</b></div><div><span>Best validation accuracy</span><b class="num">${(va[be]*100).toFixed(1)}% at epoch ${be}</b></div><div><span>Lowest validation loss</span><b class="num">${vl[ml].toFixed(3)} at epoch ${ml}</b></div>`}
draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch and scikit-learn. Colab has both. On your own computer, install them once (see the lesson page for the offline way). "
            "The digits are inside scikit-learn, so nothing is downloaded. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, platform, time, os, tempfile
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

LESSON = dict(
    num=22, slug="22-training-loop", stage=4, stage_name="Neural networks and PyTorch", concept="mlp",
    title="The training loop: an MLP end to end", short="The training loop",
    lede="Train a real network the way every PyTorch project does: data split three ways, a model, a loss that starts where it should, the five-line loop, validation every epoch, checkpoints, early stopping and one honest test. You will read handwritten digits offline on a plain CPU and compare seven real training runs.",
    minutes=50, needs="needs Lesson 21",
    sections=S, route=ROUTE, quiz=QUIZ, js=[LOOP, LAB], browser=False,
    notebook="lesson-22-training-loop.ipynb",
    nb_intro="Now type it yourself. The notebook loads and splits the digits, builds the model, checks the first loss against ln 10, writes the full loop with validation, checkpoints and early stopping, compares SGD and Adam, tests the chosen model once, looks at its mistakes, and times training and answering on your machine.",
    nb_note="This notebook needs PyTorch and scikit-learn, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once they are installed: the digits ship inside scikit-learn. For a CPU-only PyTorch, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch scikit-learn numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("training-loop", "training loop"), ("multilayer-perceptron", "multilayer perceptron"), ("optimiser", "optimiser"), ("checkpoint", "checkpoint"), ("early-stopping", "early stopping")],
    prev=("Lesson 21 · PyTorch", "Tensors, autograd and modules.", "../21-pytorch/"),
    next=("Lesson 23 · Number formats and quantisation", "Fewer bits per weight.", "../23-number-formats/"),
    next_text="Next, Lesson 23: how these weights are stored as bits, and what happens to the digit reader’s accuracy, size and speed when each weight gets 8 bits instead of 32.",
    read='<a href="../../sources/#src-raschka">Raschka, Build a Large Language Model (From Scratch)</a>, Appendix A, sections A.6 to A.9 (data loaders, a typical training loop, saving and loading, GPUs), and Appendix D (learning-rate warm-up, cosine decay, gradient clipping) as an optional extra. Read them after the lesson.',
)

CHEAT = dict(
    lede="Data split, model and first loss, the five-line loop, validation, checkpoints, early stopping, SGD against Adam, and what training costs. Prints on one sheet.",
    key_aria="new weight equals weight minus learning rate times slope",
    key=[(None, "w", "Each parameter", "after the step"), ("←", "w − η ∂L/∂w", "Optimiser step", "gradient descent, every batch")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#training-loop">training loop</a> repeats forward, loss, zero_grad, backward, step for every <a href="../../../glossary/#mini-batch">mini-batch</a>, checks validation each <a href="../../../glossary/#epoch">epoch</a>, keeps the best <a href="../../../glossary/#checkpoint">checkpoint</a>, stops early, and tests once.</p>'),
     dict(h="Digits, 64 → 64 → 10", body='<table><tr><td>Split</td><td class="eq">1,078 / 359 / 360</td></tr><tr><td>Parameters</td><td class="eq">4,810</td></tr><tr><td>First loss</td><td class="eq">2.342 ≈ ln 10</td></tr><tr><td>Steps</td><td class="eq">34 per epoch, 1,020 in 30</td></tr><tr><td>Chosen run</td><td class="eq">SGD 1: val 98.3%, test 96.9%</td></tr></table>'),
     dict(h="Seven runs, val accuracy at 30", body='<table><tr><td>SGD 0.001 · 0.01</td><td class="eq">25% · 84%</td></tr><tr><td>SGD 0.1 · 1</td><td class="eq">97% · 98%</td></tr><tr><td>SGD 5</td><td class="eq">10%, stuck</td></tr><tr><td>Adam 0.001 · 0.01</td><td class="eq">97% · 98%</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz: 30 epochs in 0.44 to 0.53 s, 1 or 4 threads alike.</li><li>One digit read in 12 to 14 µs; file 21 KB.</li><li>Adam trains with 4 numbers per parameter.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>First loss far from ln(classes): look for a bug.</li><li>Forgetting zero_grad adds up slopes.</li><li>Validate with eval() and no_grad().</li><li>Test once; small sets make small gaps luck.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>for epoch in range(30):\n    model.train()\n    for xb, yb in loader:\n        loss = F.cross_entropy(model(xb), yb)\n        opt.zero_grad(); loss.backward(); opt.step()\n    model.eval()\n    with torch.no_grad(): acc = (model(Xva).argmax(1) == yva).float().mean()\n    if acc > best: best, saved = acc, copy.deepcopy(model.state_dict())</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch and scikit-learn, so use Colab or your own computer; it needs no internet. "
          "It follows the lesson: data, model, the first loss, the loop with validation and checkpoints, SGD against Adam, one test, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The data, split three ways"),
 ("code", "from sklearn.datasets import load_digits\nfrom sklearn.model_selection import train_test_split\nd = load_digits(); X = (d.data / 16).astype(np.float32); y = d.target\nXtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)\nXva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)\nXtr, Xva, Xte, ytr, yva, yte = map(torch.tensor, (Xtr, Xva, Xte, ytr, yva, yte))\nprint(\"pictures:\", len(X), \"| training\", len(Xtr), \"| validation\", len(Xva), \"| test\", len(Xte))\nfig, ax = plt.subplots(1, 8, figsize=(9, 1.4))\nfor i in range(8):\n    ax[i].imshow(d.images[i], cmap=\"gray_r\"); ax[i].set_title(int(d.target[i])); ax[i].axis(\"off\")\nplt.show()"),
 ("md", "## 2. The model, and the first loss"),
 ("code", "def make_model(seed=0):\n    torch.manual_seed(seed)\n    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))\nmodel = make_model()\nprint(\"parameters:\", sum(p.numel() for p in model.parameters()))\nloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,\n                                     generator=torch.Generator().manual_seed(0))\nxb, yb = next(iter(loader))\nwith torch.no_grad():\n    p = torch.softmax(model(xb), 1)\n    print(f\"first batch: loss {F.cross_entropy(model(xb), yb).item():.3f} | ln 10 = {np.log(10):.3f} | right digit gets {p[torch.arange(len(yb)), yb].mean().item():.3f} on average\")\nprint(\"batches per epoch:\", len(loader))"),
 ("md", "## 3. One step, line by line"),
 ("code", "opt = torch.optim.SGD(model.parameters(), lr=1.0)\nlogits = model(xb)                          # 1 forward\nloss = F.cross_entropy(logits, yb)          # 2 loss\nopt.zero_grad()                             # 3 clear\nloss.backward()                             # 4 backward\nsize = torch.sqrt(sum((q.grad ** 2).sum() for q in model.parameters())).item()\nopt.step()                                  # 5 step\nwith torch.no_grad():\n    print(f\"loss {loss.item():.3f} | overall size of the slopes {size:.2f} | same batch after the step {F.cross_entropy(model(xb), yb).item():.3f}\")"),
 ("md", "## 4. The full loop: validation, checkpoints, early stopping"),
 ("code", "import copy\ndef evaluate(model, X, y):\n    model.eval()\n    with torch.no_grad():\n        out = model(X)\n        return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()\n\ndef train(opt_name, lr, epochs=30, patience=None, seed=0):\n    model = make_model(seed)\n    opt = (torch.optim.SGD if opt_name == \"sgd\" else torch.optim.Adam)(model.parameters(), lr=lr)\n    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True,\n                                         generator=torch.Generator().manual_seed(seed))\n    hist, best, best_state, best_epoch, since = [], -1, None, 0, 0\n    for epoch in range(1, epochs + 1):\n        model.train()\n        for xb, yb in loader:\n            loss = F.cross_entropy(model(xb), yb)\n            opt.zero_grad(); loss.backward(); opt.step()\n        tl, _ = evaluate(model, Xtr, ytr); vl, va = evaluate(model, Xva, yva)\n        hist.append((tl, va, vl))\n        if va > best:\n            best, best_state, best_epoch, since = va, copy.deepcopy(model.state_dict()), epoch, 0\n        else:\n            since += 1\n            if patience and since >= patience: break\n    model.load_state_dict(best_state)\n    return model, hist, best, best_epoch\n\nruns = {}\nfor name, o, lr in [(\"SGD 0.001\", \"sgd\", 0.001), (\"SGD 0.01\", \"sgd\", 0.01), (\"SGD 0.1\", \"sgd\", 0.1), (\"SGD 1\", \"sgd\", 1.0),\n                    (\"SGD 5\", \"sgd\", 5.0), (\"Adam 0.001\", \"adam\", 0.001), (\"Adam 0.01\", \"adam\", 0.01)]:\n    m, h, best, ep = train(o, lr)\n    runs[name] = (m, h, best, ep)\n    print(f\"{name:>10}: after 30 epochs training loss {h[-1][0]:.4f}, validation {h[-1][1]:.1%} | best {best:.1%} at epoch {ep}\")"),
 ("code", "fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))\nfor name, (_, h, _, _) in runs.items():\n    ax[0].plot([r[0] for r in h], label=name); ax[1].plot([r[1] for r in h], label=name)\nax[0].set_title(\"training loss\"); ax[0].set_ylim(0, 2.5); ax[1].set_title(\"validation accuracy\"); ax[1].legend(fontsize=8)\nfor a in ax: a.set_xlabel(\"epoch\"); a.grid(alpha=.3)\nplt.show()\nh = runs[\"SGD 1\"][1]; low = min(range(len(h)), key=lambda i: h[i][2])\nprint(f\"SGD 1: lowest validation loss {h[low][2]:.3f} at epoch {low + 1}; at epoch 30 it is {h[-1][2]:.3f}\")\n_, h5, best, ep = train(\"sgd\", 1.0, epochs=60, patience=5)\nprint(f\"with early stopping (patience 5, at most 60 epochs): stopped after {len(h5)} epochs; kept epoch {ep}, validation {best:.1%}\")"),
 ("md", "## 5. Choose on validation, then test once"),
 ("code", "name = max(runs, key=lambda k: runs[k][2])\nmodel, _, best, ep = runs[name]\n_, test_acc = evaluate(model, Xte, yte)\nprint(f\"chosen: {name}, epoch {ep}, validation {best:.1%} -> test {test_acc:.1%}\")\nwith torch.no_grad():\n    pred = model(Xte).argmax(1)\nwrong = (pred != yte).nonzero().flatten()[:8]\nfig, ax = plt.subplots(1, len(wrong), figsize=(1.2 * len(wrong), 1.6))\nfor a, i in zip(np.atleast_1d(ax), wrong):\n    a.imshow(Xte[i].reshape(8, 8), cmap=\"gray_r\"); a.set_title(f\"{int(yte[i])} read as {int(pred[i])}\", fontsize=8); a.axis(\"off\")\nplt.show()"),
 ("md", "## 6. Edge corner: time it here\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "def median_time(f, n):\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\nthreads = torch.get_num_threads()\nfor th in sorted({1, threads}):\n    torch.set_num_threads(th); s = time.perf_counter(); train(\"sgd\", 1.0); print(f\"30 epochs with {th} thread(s): {time.perf_counter() - s:.2f} s\")\ntorch.set_num_threads(threads)\nmodel.eval()\nwith torch.inference_mode():\n    print(f\"one digit: {median_time(lambda: model(Xte[:1]), 2000) * 1e6:.1f} us | all {len(Xte)} test digits: {median_time(lambda: model(Xte), 300) * 1e6:.1f} us\")\npath = os.path.join(tempfile.gettempdir(), \"digits.pt\"); torch.save(model.state_dict(), path)\nprint(\"saved weights:\", os.path.getsize(path), \"bytes\")"),
 ("md", "## Try changing this\n\n- Make the hidden layer 16 or 256 neurons wide. How do the parameter count, validation accuracy and time change?\n- Train SGD 1 with five different seeds. How much does the test score move? Is a one-point difference between two runs meaningful?\n- Remove `opt.zero_grad()` from the loop. What happens to the training loss?"),
]

F = "../lessons/22-training-loop/"
TERMS = [
 dict(id="training-loop", name="Training loop", also="train loop", defn="The repeated cycle that trains a network: for each mini-batch, forward pass, loss, clear old slopes, backward pass, optimiser step; usually with a validation check after each epoch.",
      phys="Five lines run 1,020 times turn a digit reader that guesses at random into one that is right 97% of the time.", first=(F + "#loop", "Lesson 22 · 3 The loop"), rel=["optimiser", "epoch", "mini-batch", "backpropagation"]),
 dict(id="multilayer-perceptron", name="Multilayer perceptron", also="MLP, feed-forward network, fully connected network", defn="A network of linear layers with activations between them, every neuron connected to every input of its layer.",
      phys="64 pixels → 64 ReLU neurons → 10 digit scores: 4,810 parameters.", first=(F + "#model", "Lesson 22 · 2 Model and loss"), rel=["layer", "hidden-layer", "neuron"]),
 dict(id="optimiser", name="Optimiser", also="optimizer", defn="The rule that turns the slopes into changes of the parameters, such as plain SGD (learning rate × slope) or Adam (a step size for each parameter from running averages).",
      phys="SGD with learning rate 0.001 barely moved in 30 epochs; Adam reached 97% at both of its usual settings.", first=(F + "#loop", "Lesson 22 · 3 The loop"), rel=["gradient-descent", "adam", "learning-rate"]),
 dict(id="checkpoint", name="Checkpoint", also="saved weights", defn="A saved copy of a model’s parameters, usually taken whenever the validation score improves, so the best version can be restored later.",
      phys="The digit reader’s best epoch saved to a file of about 21 KB.", first=(F + "#valid", "Lesson 22 · 5 Validation and checkpoints"), rel=["early-stopping", "validation-set"]),
 dict(id="early-stopping", name="Early stopping", also="stopping on validation", defn="Stopping training when the validation score has not improved for a set number of epochs, and keeping the checkpoint from the best epoch. It guards against overfitting at no extra cost.",
      phys="Validation loss was lowest at epoch 24 and then crept up while training loss kept falling.", first=(F + "#valid", "Lesson 22 · 5 Validation and checkpoints"), rel=["overfitting", "checkpoint", "validation-set"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l22_yt.py"))
