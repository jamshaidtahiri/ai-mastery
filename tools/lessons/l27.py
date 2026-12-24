"""Lesson 27 · RNNs and LSTMs. Every number recomputed in the notebook.
Scalar RNN h_t = tanh(w h_{t-1} + u x_t), w 0.5, u 1, inputs 1, 0, 0: h = 0.762, 0.363, 0.180; dh3/dx1 = 0.420 x 0.5 x 0.868 x 0.5 x 0.968 = 0.088.
LSTM step: pre-activations f 2, i 0, g 1, o 1, c_prev 0.8: f 0.881, i 0.5, g 0.762, o 0.731; c = 0.705 + 0.381 = 1.085; h = 0.731 x tanh(1.085) = 0.731 x 0.795 = 0.581.
Memory test: first symbol one of 10 digits, then gap-1 noise symbols from 10 others; predict the first symbol. Embedding 8, hidden 64, Adam 1e-3, batch 64,
gradient clipping 1.0, LSTM forget-gate bias 0.5, new random batches each step, 2,000 test sequences, evaluated every 250 steps.
Gap 10: both 100% by the first check, 250 steps. Gap 20 (seed 0/1/2): LSTM solved by 500 steps every time; RNN by 1,500 / 3,000 / not in 4,000 steps.
Gap 30, 4,000 steps: RNN stays at chance (10%), LSTM 80-90%. Gap 40, LSTM 8,000 steps: about 20%.
Slope reaching the first step relative to the last, at the start of training (256 sequences): gap 5 RNN 7.1e-2 LSTM 3.4e-1; 10: 3.3e-3 / 1.5e-1; 20: 1.0e-5 / 3.3e-2; 40: 1.8e-10 / 1.3e-3.
Parameters: recurrent layer RNN 4,736, LSTM 18,944 (whole model 5,546 and 19,754).
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), six runs, 1 thread, hidden 64:
one step RNNCell 8.4-12 us, LSTMCell 15-22 us; a 40-step sequence nn.RNN 0.14-0.26 ms, nn.LSTM 0.11-0.20 ms; 400 steps 1.2-2.1 ms and 0.67-1.05 ms."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="seq", toc="Order matters", h2="Sequences: when order matters", body=f'''
  <p>Many signals come one step at a time: a vibration sensor sampling a motor, audio frames from a microphone, the words of a sentence, the positions of a drone. What matters is not only each value but its order and what came before. The networks so far take a fixed-size input all at once. A <a href="{G}recurrent-neural-network">recurrent neural network</a>, RNN, reads one step at a time and carries a memory forward.</p>
  <div class="ex">
   <div><h3>Fixed size</h3><p>An MLP needs exactly 64 inputs. A sentence or a recording can be any length.</p></div>
   <div><h3>Order</h3><p>“dog bites man” and “man bites dog” have the same words. Order is the meaning.</p></div>
   <div><h3>Streaming</h3><p>A keyword detector must answer as the audio arrives, without waiting for the end.</p></div>
  </div>'''))

S.append(dict(id="rnn", toc="The RNN", h2="An RNN carries a memory forward", body=f'''
  <p>At each step the RNN mixes the new input x<sub>t</sub> with its memory from the step before, the <a href="{G}hidden-state">hidden state</a> h<sub>t−1</sub>, and squashes the result:</p>
  <p class="eqn">h<sub>t</sub> = tanh(W h<sub>t−1</sub> + U x<sub>t</sub> + b)</p>
  <p>The same W, U and b are used at every step, just as a convolution uses the same filter at every position. So one small network handles a sequence of any length, and its memory, h, has a fixed size however long the stream runs.</p>
  <h3>Worked example: a one-number RNN</h3>
  <ul class="work">
   <li>Weights: w = 0.5 on the memory, u = 1 on the input, no bias. Inputs: 1, then 0, then 0.</li>
   <li>Step 1: h₁ = tanh(0.5 × 0 + 1 × 1) = tanh(1) = <b>0.762</b>.</li>
   <li>Step 2: h₂ = tanh(0.5 × 0.762 + 0) = tanh(0.381) = <b>0.363</b>.</li>
   <li>Step 3: h₃ = tanh(0.5 × 0.363) = <b>0.180</b>. The memory of the first input fades each step.</li>
  </ul>
  <p>To train it, unroll the loop: step 1, step 2, step 3 become three copies of the same layer in a row, and backpropagation (Lesson 20) runs back through them. This is called <a href="{G}backpropagation-through-time">backpropagation through time</a>. Each copy adds its slopes into the same shared weights.</p>
  {quizbox("q1")}'''))

S.append(dict(id="lab", toc="The memory lab", h2="Try it: how long does a memory last?", body='''
  <p>One input of 1 arrives at step 1, then nothing. The chart shows, on a scale where each line is ten times smaller, how much a change at step 1 still moves the memory at each later step: the slope that backpropagation must carry back. Red is the one-number RNN with recurrent weight w. Blue is an LSTM’s cell memory with forget gate f (section 5), which simply multiplies by f each step.</p>
  <div class="ctl"><label for="mew">RNN weight w</label><input id="mew" type="range" min="0.1" max="1.5" step="0.05" value="0.5"><output id="mewo">0.5</output></div>
  <div class="ctl"><label for="mef">LSTM forget gate f</label><input id="mef" type="range" min="0.5" max="1" step="0.01" value="0.95"><output id="mefo">0.95</output></div>
  <svg id="me" class="fig2" viewBox="0 0 520 220" role="img" aria-label="Slope from step 1 to each later step, on a log scale, for an RNN and an LSTM cell"></svg>
  <div class="res" id="meres" aria-live="polite"></div>
  <p>With w = 0.5 the RNN’s slope falls below 1% of its start by step 8. Push w up towards 1 and the memory lasts longer, but past 1 the hidden state saturates near ±1, where tanh is flat, and the slope collapses again: the RNN has a narrow band of good weights, and a trained network with many units rarely stays in it.</p>
  <p>The LSTM’s memory multiplies by f alone, with no squashing: with f = 0.95 it keeps 1% of the slope for 90 steps, and the network can learn to set f close to 1 for exactly the things worth keeping.</p>'''))

S.append(dict(id="vanish", toc="Vanishing in time", h2="Why plain RNNs forget: slopes vanish through time", body=f'''
  <p>The slope from step 3 back to the input at step 1 is a product, one factor per step, by the chain rule of Lesson 3:</p>
  <ul class="work">
   <li>∂h₃/∂x₁ = u × (1 − h₁²) × w × (1 − h₂²) × w × (1 − h₃²)</li>
   <li>= 1 × 0.420 × 0.5 × 0.868 × 0.5 × 0.968 = <b>0.088</b>.</li>
  </ul>
  <p>Every step multiplies by w × tanh’s slope, both usually below 1, so over 20 or 40 steps the product is vanishingly small: the <a href="{G}vanishing-gradient">vanishing gradient</a> of Lesson 20, now through time instead of depth. Measured at the start of training on this lesson’s memory test, the slope reaching the first step, relative to the last step:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>gap</th><th>5</th><th>10</th><th>20</th><th>40</th></tr></thead><tbody>
   <tr><td>RNN</td><td>0.071</td><td>0.0033</td><td>0.00001</td><td>0.0000000002</td></tr>
   <tr><td>LSTM</td><td>0.34</td><td>0.15</td><td>0.033</td><td>0.0013</td></tr>
  </tbody></table></div>
  <p>The opposite can happen too: if the factors are above 1 the slope explodes, and one bad batch throws the weights far off. The standard guard is <a href="{G}gradient-clipping">gradient clipping</a>: if the slopes’ overall size exceeds a limit, here 1.0, scale them down to it.</p>
  {quizbox("q2")}'''))

STEP = stepper_html("lstmsteps", "Worked example: one LSTM step",
    "One number of memory. The cell memory from before is c = 0.8. Press Play, or use Back and Next.",
    "Step-through of an LSTM cell: forget, input and output gates updating the cell memory", "0 0 440 230")
S.append(dict(id="lstm", toc="The LSTM", h2="The LSTM: a memory with gates", body=f'''
  <p>The <a href="{G}lstm">long short-term memory</a> network, LSTM, adds a second memory, the cell state c, and three <a href="{G}gate">gates</a>. Each gate is a sigmoid layer, so it outputs numbers between 0 (closed) and 1 (open), computed from the input and the previous hidden state:</p>
  <ul class="work">
   <li><b>Forget gate</b> f: how much of the old cell memory to keep.</li>
   <li><b>Input gate</b> i, with a candidate g = tanh(…): how much new information to write.</li>
   <li><b>Output gate</b> o: how much of the memory to show as the hidden state.</li>
   <li>c<sub>t</sub> = f × c<sub>t−1</sub> + i × g, and h<sub>t</sub> = o × tanh(c<sub>t</sub>).</li>
  </ul>
  {STEP}
  <p>The key is the first term, f × c<sub>t−1</sub>: the memory passes from step to step by a multiplication and an addition, with no squashing in between. When the network learns f ≈ 1 for something worth keeping, the slope flows back almost unchanged, which is exactly what the lab showed.</p>
  <p>The price is four layers instead of one: here each symbol enters as 8 numbers from the embedding and there are 64 memory units, so the plain RNN layer has 64 × 8 input weights, 64 × 64 memory weights and two sets of 64 biases, 4,736 in all, and the LSTM layer four times as many, 18,944.</p>
  {quizbox("q3")}'''))

S.append(dict(id="memory", toc="Measured", h2="The memory test, measured", body='''
  <p>The test: a sequence starts with one of 10 digits, followed by noise symbols, and at the end the network must say which digit came first. The gap is the sequence length. Both networks have 64 memory units and train the same way (Adam, learning rate 0.001, batches of 64 new random sequences, gradient clipping at 1.0) on the course machine; 10% is guessing.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>gap</th><th>RNN</th><th>LSTM</th></tr></thead><tbody>
   <tr><td>10</td><td>100%, within 250 steps</td><td>100%, within 250 steps</td></tr>
   <tr><td>20, three seeds</td><td>solved after 1,500 and 3,000 steps; one seed not in 4,000</td><td>solved within 500 steps every time</td></tr>
   <tr><td>30</td><td>10% after 4,000 steps: nothing learned</td><td>80 to 90% after 4,000 steps</td></tr>
   <tr><td>40</td><td>not run</td><td>about 20% after 8,000 steps</td></tr>
  </tbody></table></div>
  <p>The LSTM learns longer gaps, faster and far more reliably. But it is not unlimited: at a gap of 40 it too is stuck, because a slope of 0.0013 is a weak signal to learn from. That is the problem the next lesson solves differently. Attention lets the last step look straight back at the first, with no chain of steps in between.</p>'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: memory that does not grow", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), six separate runs, 1 thread, 64 memory units; the times spread because the machine is shared:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>RNN</th><th>LSTM</th></tr></thead><tbody>
   <tr><td>one step, as data arrives</td><td>8 to 12 µs</td><td>15 to 22 µs</td></tr>
   <tr><td>a 40-step sequence at once</td><td>0.14 to 0.26 ms</td><td>0.11 to 0.20 ms</td></tr>
   <tr><td>a 400-step sequence at once</td><td>1.2 to 2.1 ms</td><td>0.67 to 1.05 ms</td></tr>
   <tr><td>memory carried between steps</td><td>64 numbers</td><td>128 numbers (h and c)</td></tr>
  </tbody></table></div>
  <p>This is why recurrent networks suit small devices that listen all day: the memory is a fixed 64 or 128 numbers whether the stream has run for a second or a week, and each new sample costs a few microseconds. Time grows only in proportion to the length.</p>
  <p>One surprise: for whole sequences PyTorch’s LSTM was faster than its plain RNN, because the library has a specially tuned routine for it. How a layer is implemented can matter more than its textbook cost, so measure. Times on a microcontroller will differ; run the notebook’s timing cell there.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where recurrent networks still run", body='''
  <div class="ex">
   <div><h3>Keyword spotting</h3><p>“Hey device” detectors on microcontrollers listen with small recurrent or convolutional networks, at a few milliwatts.</p></div>
   <div><h3>Machines and sensors</h3><p>Predicting a bearing failure or a battery’s remaining charge from a stream of readings, on the device itself.</p></div>
   <div><h3>Handwriting and gestures</h3><p>Pen strokes and accelerometer traces are sequences; LSTMs read them on phones and watches.</p></div>
   <div><h3>Before transformers</h3><p>Until about 2017, machine translation and speech recognition were built from LSTMs. New recurrent designs, such as state-space models, are bringing the idea back for long inputs.</p></div>
  </div>'''))

S.append(dict(id="gru", toc="GRUs and both directions", num=False, fold=True, h2="GRUs and bidirectional RNNs", body='''
  <p>The gated recurrent unit, GRU, merges the LSTM’s forget and input gates into one update gate and drops the separate cell state: three layers instead of four, often about as good.</p>
  <p>A bidirectional RNN runs one RNN forwards and another backwards over the sequence and joins their hidden states, so every step knows both what came before and what comes after. That helps for tagging a finished sentence, and is impossible for live streams, where the future has not arrived yet.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · sequences, and an RNN by hand", ["seq", "rnn"]),
         ("Memory", "Sections 3–4 · the memory lab, and why slopes vanish through time", ["lab", "vanish"]),
         ("The LSTM", "Sections 5–7 · gates, the measured memory test, the edge corner", ["lstm", "memory", "edge"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A one-number RNN has w = 0.5, u = 1, h₀ = 0. Inputs 1, then 0. What is h₂?", ["0.762", "0.363", "0.5", "0"], 1, "tanh(0.5 × 0.762) = tanh(0.381).",
   ["That is h₁.", None, "That forgets the tanh.", "The memory has not gone yet."]],
  ["Why can one RNN read sequences of any length?", ["It pads them all to one length", "Every step shares the same weights", "It has one layer for each step", "It reads the whole sequence at once"], 1, "The same weights are used at every step, like a filter slid along time.",
   ["No padding is needed.", None, "The steps share one layer.", "It reads one step at a time."]],
 ],
 "q2": [
  ["The slope from step 40 back to step 1 is a product of 40 factors, each about 0.5. Roughly how big is it?", ["20", "0.5", "10⁻¹²", "10⁻⁴"], 2, "0.5⁴⁰ ≈ 9 × 10⁻¹³.",
   ["Factors multiply, they do not add.", "That is one factor.", None, "Far smaller: 0.5 multiplied 40 times."]],
  ["What does gradient clipping do?", ["Removes the small slopes", "Scales big slopes down", "Stops training early", "Rounds the weights"], 1, "It scales the slopes down when their overall size exceeds a limit: a guard against exploding slopes.",
   ["Small slopes are kept.", None, "Training continues.", "Weights are not rounded."]],
 ],
 "q3": [
  ["In an LSTM, f = 0.881, old c = 0.8, i = 0.5, g = 0.762. What is the new c?", ["1.085", "0.705", "0.381", "1.562"], 0, "0.881 × 0.8 + 0.5 × 0.762 = 0.705 + 0.381.",
   [None, "That is only the kept part.", "That is only the new part.", "That adds 0.8 and 0.762."]],
  ["Why do LSTM slopes survive longer than a plain RNN’s?", ["They have more layers", "Memory passes on unsquashed", "They use ReLU inside", "They train for longer"], 1, "The cell memory passes on by f × c with no squashing, so with f near 1 the slope flows back almost unchanged: the additive path is the whole trick.",
   ["More layers would make it worse.", None, "Gates use sigmoid and tanh.", "Both trained the same number of steps."]],
 ],
 "final": [
  ["What is the hidden state of an RNN?", ["Its weights", "Its memory vector", "The last input it read", "The output layer"], 1, "Its memory: a fixed-size vector h carried from step to step and updated at every step.",
   ["Weights stay fixed while reading.", None, "It mixes all the inputs so far.", "The output is read from it."]],
  ["What is backpropagation through time?", ["A faster optimiser for RNNs", "Backprop on the unrolled RNN", "Training on older data first", "Skipping steps to save time"], 1, "Backpropagation on the RNN unrolled into one copy per step, with shared weights: slopes from every step add into the same weights.",
   ["It is not an optimiser.", None, "It is about steps, not dates.", "Every step is included."]],
  ["On the memory test with a gap of 20, what happened over three seeds?", ["Both failed every time", "The LSTM solved it every time", "The RNN won on all three seeds", "Both solved it at once"], 1, "The LSTM solved it within 500 steps each time; the RNN was slow and failed once. Gates make long memories learnable and reliable.",
   ["The LSTM solved it.", None, "The RNN never beat the LSTM.", "The RNN took 1,500 steps or more."]],
  ["At a gap of 40, the LSTM was stuck near 20% after 8,000 steps. What does that show?", ["A bug in the training code", "LSTMs push the limit, not remove it", "It needed ReLU in the gates", "Gaps above 30 are impossible"], 1, "Its slope to step 1 was still only 0.0013 at the start: LSTMs push the limit further but do not remove it.",
   ["The same code solved shorter gaps.", None, "Gates use sigmoid by design.", "Attention handles them, next lesson."]],
  ["What does the forget gate decide?", ["The learning rate for that step", "How much old memory to keep", "Which of the inputs to read next", "When to stop reading the sequence"], 1, "c = f × c_old + i × g.",
   ["That is the optimiser’s.", None, "That is closer to the input gate.", "Sequences end when the input ends."]],
  ["How many parameters does an LSTM layer have compared with a plain RNN of the same size?", ["Exactly the same", "About twice as many", "About four times", "About ten times as many"], 2, "Four layers: three gates and the candidate. 18,944 against 4,736 here.",
   ["The gates add weights.", "It has four sets, not two.", None, "Far fewer than that."]],
  ["Why do RNNs suit a device that listens all day?", ["They need no training at all first", "Fixed memory, tiny cost per sample", "They are always the most accurate", "They need internet access to work"], 1, "Their memory stays a fixed size, 64 or 128 numbers however long the stream, and each new sample costs microseconds.",
   ["They are trained first.", None, "Not always.", "They run offline."]],
  ["PyTorch’s LSTM ran a 400-step sequence faster than its plain RNN. Why?", ["LSTMs do less work per step", "A tuned LSTM routine", "The RNN used 4 threads", "It skipped some steps"], 1, "The library has a specially tuned routine for LSTMs: implementation can matter more than textbook cost.",
   ["They do about four times the arithmetic.", None, "Both ran on 1 thread.", "Every step was computed."]],
 ],
}

LSTM = r'''
function draw(st){const box=(x,y,w,h,t,v,on)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':'var(--line)'}"/><text x="${x+w/2}" y="${y+16}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--mute)">${t}</text><text x="${x+w/2}" y="${y+34}" text-anchor="middle" style="font:700 13px var(--f-mono);fill:var(--ink)">${v}</text>`;
 let h='';const V=[['old c','0.8',0],['forget f','σ(2) = 0.881',1],['input i','σ(0) = 0.5',2],['candidate g','tanh(1) = 0.762',2],['kept','0.881 × 0.8 = 0.705',3],['written','0.5 × 0.762 = 0.381',3],['new c','0.705 + 0.381 = 1.085',4],['output o','σ(1) = 0.731',5],['new h','0.731 × tanh(1.085) = 0.581',5]];
 const P=[[10,90],[10,20],[150,20],[290,20],[80,90],[220,90],[150,160],[290,160],[10,160]],W=[110,130,130,140,130,130,130,140,130];
 V.forEach(([t,v,s],k)=>{if(s<=st)h+=box(P[k][0],P[k][1],W[k],44,t,v,s===st)});
 return h}
const SS=[['The old memory','The cell memory carried from the last step.','c = 0.8'],
 ['Forget gate','A sigmoid of its pre-activation, 2.','f = 0.881: keep most of the memory'],
 ['Input gate and candidate','The input gate is half open; the candidate is what could be written.','i = 0.5, g = 0.762'],
 ['Keep and write','Multiply the old memory by f; multiply the candidate by i.','kept 0.705, written 0.381'],
 ['New cell memory','Add them: no squashing on this path.','<mark>c = 1.085</mark>'],
 ['Output','The output gate decides how much of tanh(c) to show.','<mark>h = 0.581</mark>, passed to the next step and the output layer']];
AM.stepper('lstmsteps',{steps:SS,draw});
'''

LAB = r'''
const $=id=>document.getElementById(id);
function rnnSlopes(w,T){let h=0;const hs=[];for(let t=1;t<=T;t++){h=Math.tanh(w*h+(t===1?1:0));hs.push(h)}const g=[];let p=1-hs[0]*hs[0];g.push(p);for(let t=2;t<=T;t++){p*=w*(1-hs[t-1]*hs[t-1]);g.push(p)}return g}
function draw(){const w=+$('mew').value,f=+$('mef').value;$('mewo').textContent=w.toFixed(2);$('mefo').textContent=f.toFixed(2);
 const T=30,r=rnnSlopes(w,T).map(v=>Math.abs(v)/Math.abs(rnnSlopes(w,T)[0])),l=[...Array(T)].map((_,k)=>Math.pow(f,k));
 const x0=56,y0=16,W=440,H=170,X=t=>x0+(t-1)*W/(T-1),Y=v=>y0+Math.min(H,Math.max(0,-Math.log10(Math.max(v,1e-12))/6*H));
 let h='';[0,1,2,3,4,5,6].forEach(k=>{const y=y0+k*H/6;h+=`<line x1="${x0}" y1="${y}" x2="${x0+W}" y2="${y}" style="stroke:var(--line);stroke-width:${k?0.6:1.2}"/><text x="${x0-6}" y="${y+4}" text-anchor="end" style="font:500 12px var(--f-mono);fill:var(--mute)">${k?'10⁻'+'⁰¹²³⁴⁵⁶'[k]:'1'}</text>`});
 h+=`<line x1="${x0}" y1="${Y(0.01)}" x2="${x0+W}" y2="${Y(0.01)}" style="stroke:var(--mute);stroke-dasharray:4 4"/><text x="${x0+W}" y="${Y(0.01)-4}" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">1% of the start</text>`;
 [1,10,20,30].forEach(t=>h+=`<text x="${X(t)}" y="${y0+H+16}" text-anchor="middle" style="font:500 12px var(--f-mono);fill:var(--mute)">${t}</text>`);
 h+=`<text x="${x0+W}" y="${y0+H+30}" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">step</text>`;
 h+=`<path d="${r.map((v,k)=>(k?'L':'M')+X(k+1).toFixed(1)+' '+Y(v).toFixed(1)).join('')}" style="fill:none;stroke:var(--hot);stroke-width:2.6"/>`;
 h+=`<path d="${l.map((v,k)=>(k?'L':'M')+X(k+1).toFixed(1)+' '+Y(v).toFixed(1)).join('')}" style="fill:none;stroke:var(--acc);stroke-width:2.6"/>`;
 $('me').innerHTML=h;
 const kr=r.findIndex(v=>v<0.01),kl=f<1?Math.floor(Math.log(0.01)/Math.log(f))+2:null;
 $('meres').innerHTML=`<div><span>RNN: slope below 1% from step</span><b class="num">${kr<0?'beyond step 30':kr+1}</b></div><div><span>LSTM cell: slope below 1% from step</span><b class="num">${kl===null?'never (f = 1)':kl.toLocaleString('en')}</b></div><div><span>RNN memory h at step 30</span><b class="num">${(()=>{let h=0;for(let t=1;t<=30;t++)h=Math.tanh(w*h+(t===1?1:0));return h.toFixed(3)})()}</b></div>`}
['mew','mef'].forEach(id=>$(id).oninput=draw);draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch. Colab has it. On your own computer, install it once (see the lesson page for the offline way). "
            "The sequences are made by the notebook itself, so nothing is downloaded. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, math, platform, time
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

LESSON = dict(
    num=27, slug="27-rnn-lstm", stage=5, stage_name="Vision, sequences and speech", concept="rnn",
    title="RNNs and LSTMs: networks with memory", short="RNNs and LSTMs",
    lede="Signals that arrive one step at a time need a network that remembers. You will run a recurrent network by hand, watch its memory fade in a lab, see why slopes vanish through time, step through an LSTM’s gates, measure both networks on a memory test of growing gaps, and time them as streaming models.",
    minutes=50, needs="needs Lesson 22",
    sections=S, route=ROUTE, quiz=QUIZ, js=[LSTM, LAB], browser=False,
    notebook="lesson-27-rnn-lstm.ipynb",
    nb_intro="Now type it yourself. The notebook runs the one-number RNN and its slope by hand, checks it against PyTorch, works one LSTM step, builds the memory test, measures how slopes vanish at the start of training, trains the RNN and the LSTM on gaps of 10, 20, 30 and 40, and times both as streaming models.",
    nb_note="This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once PyTorch is installed. All the training runs together take about four minutes on a laptop processor. For a CPU-only PyTorch, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("recurrent-neural-network", "recurrent neural network"), ("hidden-state", "hidden state"), ("backpropagation-through-time", "backpropagation through time"), ("lstm", "LSTM"), ("gate", "gate"), ("gradient-clipping", "gradient clipping")],
    prev=("Lesson 26 · Segmentation", "A label for every pixel.", "../26-segmentation/"),
    next=("Lesson 28 · Attention from scratch", "Look back directly.", "../28-attention/"),
    next_text="Next, Lesson 28: attention, which lets every step look straight back at every other step and weigh what matters, the idea that transformers are built on.",
    read='<a href="../../sources/#src-slp3">Jurafsky & Martin, Speech and Language Processing</a>, chapter 14, RNNs and LSTMs (simple recurrent networks, training through time, the LSTM, stacked and bidirectional RNNs). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="The recurrent step, backpropagation through time, why slopes vanish, the LSTM’s gates, the measured memory test, and streaming costs. Prints on one sheet.",
    key_aria="new hidden state equals tanh of W times old hidden state plus U times input plus bias",
    key=[(None, "hₜ", "Memory now", "fixed size"), ("=", "tanh(W hₜ₋₁ + U xₜ + b)", "Old memory + new input", "same weights every step")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An <a href="../../../glossary/#recurrent-neural-network">RNN</a> reads one step at a time and carries a <a href="../../../glossary/#hidden-state">hidden state</a>. Slopes through time are products of many factors, so they vanish; the <a href="../../../glossary/#lstm">LSTM</a> adds a gated cell memory, c = f × c + i × g, that lets them flow.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>RNN, w 0.5</td><td class="eq">h: 0.762, 0.363, 0.180</td></tr><tr><td>∂h₃/∂x₁</td><td class="eq">0.088</td></tr><tr><td>LSTM step</td><td class="eq">c = 0.705 + 0.381 = 1.085</td></tr><tr><td>LSTM output</td><td class="eq">h = 0.731 × 0.795 = 0.581</td></tr></table>'),
     dict(h="Memory test, 64 units", body='<table><tr><td>Gap 10</td><td class="eq">both 100%</td></tr><tr><td>Gap 20</td><td class="eq">LSTM ≤ 500 steps; RNN slow, failed once</td></tr><tr><td>Gap 30</td><td class="eq">RNN 10% · LSTM 80 to 90%</td></tr><tr><td>Gap 40</td><td class="eq">LSTM about 20%</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz, 1 thread: one step RNN 8 to 12 µs, LSTM 15 to 22 µs.</li><li>Memory: 64 or 128 numbers, however long the stream.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Clip gradients (here at 1.0).</li><li>LSTMs reach further, not forever.</li><li>Bidirectional needs the whole sequence.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>emb = nn.Embedding(20, 8); lstm = nn.LSTM(8, 64, batch_first=True); out = nn.Linear(64, 10)\noutputs, (h, c) = lstm(emb(x))            # x: (batch, steps)\nlogits = out(outputs[:, -1])              # read the answer at the last step\nloss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch, so use Colab or your own computer; it needs no internet. "
          "It follows the lesson: an RNN by hand, one LSTM step, the memory test, vanishing slopes, training on four gaps, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. A one-number RNN by hand, checked against PyTorch"),
 ("code", "w, u = 0.5, 1.0; h = 0.0; hs = []\nfor x in (1, 0, 0):\n    h = math.tanh(w * h + u * x); hs.append(h)\nprint(\"h by hand:\", [round(v, 3) for v in hs])\nslope = u * (1 - hs[0] ** 2) * w * (1 - hs[1] ** 2) * w * (1 - hs[2] ** 2)\nprint(f\"dh3/dx1 by hand: {slope:.4f}\")\nrnn = nn.RNN(1, 1, bias=False)\nwith torch.no_grad(): rnn.weight_ih_l0.fill_(u); rnn.weight_hh_l0.fill_(w)\nxs = torch.tensor([[1.0], [0.0], [0.0]], requires_grad=True)\nout, _ = rnn(xs)\nout[-1].sum().backward()\nprint(\"PyTorch h:\", [round(v, 3) for v in out.detach().flatten().tolist()], f\"| dh3/dx1 {xs.grad[0].item():.4f}\")"),
 ("md", "## 2. One LSTM step by hand"),
 ("code", "sig = lambda z: 1 / (1 + math.exp(-z))\nc_old = 0.8\nf, i, g, o = sig(2), sig(0), math.tanh(1), sig(1)\nc = f * c_old + i * g; h = o * math.tanh(c)\nprint(f\"f {f:.3f} | i {i:.3f} | g {g:.3f} | o {o:.3f}\")\nprint(f\"kept {f * c_old:.3f} + written {i * g:.3f} = new c {c:.3f} | new h = {o:.3f} x tanh({c:.3f}) = {h:.3f}\")"),
 ("md", "## 3. The memory test\n\nThe first symbol is one of 10 digits (0 to 9); the rest are noise symbols (10 to 19). The network must name the first symbol at the end."),
 ("code", "def make(n, gap, seed):\n    g = torch.Generator().manual_seed(seed)\n    X = torch.randint(10, 20, (n, gap), generator=g); y = torch.randint(0, 10, (n,), generator=g); X[:, 0] = y\n    return X, y\n\nclass Net(nn.Module):\n    def __init__(self, kind, hidden=64):\n        super().__init__()\n        self.emb = nn.Embedding(20, 8)\n        self.rnn = (nn.RNN if kind == \"rnn\" else nn.LSTM)(8, hidden, batch_first=True)\n        self.out = nn.Linear(hidden, 10)\n        if kind == \"lstm\":                       # start the forget gate a little open\n            for name, p in self.rnn.named_parameters():\n                if \"bias\" in name: p.data[hidden:2 * hidden] = 0.5\n    def forward(self, x):\n        outputs, _ = self.rnn(self.emb(x))\n        return self.out(outputs[:, -1])\n\nX, y = make(3, 8, 0); print(\"three sequences of gap 8:\\n\", X, \"\\nanswers:\", y.tolist())\nfor kind in (\"rnn\", \"lstm\"):\n    m = Net(kind); print(f\"{kind}: recurrent layer {sum(p.numel() for p in m.rnn.parameters()):,} parameters, whole model {sum(p.numel() for p in m.parameters()):,}\")"),
 ("md", "## 4. Slopes vanishing through time, at the start of training\n\nHow big is the slope that reaches the first step, compared with the last step?"),
 ("code", "for gap in (5, 10, 20, 40):\n    row = []\n    for kind in (\"rnn\", \"lstm\"):\n        torch.manual_seed(0); m = Net(kind); x, y = make(256, gap, 7)\n        e = m.emb(x); e.retain_grad(); o, _ = m.rnn(e)\n        F.cross_entropy(m.out(o[:, -1]), y).backward()\n        size = e.grad.norm(dim=2).mean(0); row.append(f\"{kind} {(size[0] / size[-1]).item():.1e}\")\n    print(f\"gap {gap:>2}: \" + \" | \".join(row))"),
 ("md", "## 5. Train both on growing gaps\n\nAdam, learning rate 0.001, batches of 64 fresh random sequences, gradient clipping at 1.0, 2,000 test sequences checked every 250 steps. This cell takes about two minutes."),
 ("code", "def train(kind, gap, steps=4000, seed=0):\n    torch.manual_seed(seed); m = Net(kind); opt = torch.optim.Adam(m.parameters(), lr=1e-3)\n    Xte, yte = make(2000, gap, 99); hist = []\n    for it in range(1, steps + 1):\n        x, y = make(64, gap, 1000 + it - 1)\n        loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward()\n        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()\n        if it % 250 == 0:\n            with torch.no_grad(): hist.append((m(Xte).argmax(1) == yte).float().mean().item())\n    return hist\n\ndef report(kind, gap, hist, seed=0):\n    solved = next(((k + 1) * 250 for k, v in enumerate(hist) if v >= 0.99), None)\n    print(f\"gap {gap}, {kind}, seed {seed}: \" + (f\"solved after {solved} steps\" if solved else \"not solved\") + f\" | final {hist[-1]:.1%} | every 1,000 steps {[round(v, 2) for v in hist[3::4]]}\")\n\nt0 = time.time(); curves = {}\nfor gap in (10, 20, 30):\n    for kind in (\"rnn\", \"lstm\"):\n        curves[(kind, gap)] = train(kind, gap); report(kind, gap, curves[(kind, gap)])\nprint(f\"{time.time() - t0:.0f} s\")"),
 ("md", "## 6. Gap 20 with two more seeds, and the LSTM at gap 40\n\nAbout two more minutes."),
 ("code", "for seed in (1, 2):\n    for kind in (\"rnn\", \"lstm\"):\n        report(kind, 20, train(kind, 20, seed=seed), seed)\nreport(\"lstm\", 40, train(\"lstm\", 40, steps=8000))\nfig, ax = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)\nfor a, gap in zip(ax, (10, 20, 30)):\n    for kind, col in ((\"rnn\", \"tab:red\"), (\"lstm\", \"tab:blue\")):\n        a.plot(np.arange(1, 17) * 250, curves[(kind, gap)], color=col, label=kind)\n    a.set_title(f\"gap {gap}\"); a.set_xlabel(\"training step\")\nax[0].set_ylabel(\"test accuracy\"); ax[0].legend(); plt.show()"),
 ("md", "## 7. Edge corner: streaming costs\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "def median_time(f, n):\n    for _ in range(100): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\ntorch.set_num_threads(1)\nwith torch.inference_mode():\n    x1, h = torch.randn(1, 8), torch.zeros(1, 64)\n    rc, lc = nn.RNNCell(8, 64), nn.LSTMCell(8, 64)\n    print(f\"one step: RNN {median_time(lambda: rc(x1, h), 2000) * 1e6:.1f} us | LSTM {median_time(lambda: lc(x1, (h, h)), 2000) * 1e6:.1f} us\")\n    for steps in (40, 400):\n        xs = torch.randn(1, steps, 8)\n        r, l = nn.RNN(8, 64, batch_first=True), nn.LSTM(8, 64, batch_first=True)\n        print(f\"{steps} steps at once: RNN {median_time(lambda: r(xs), 200) * 1e3:.3f} ms | LSTM {median_time(lambda: l(xs), 200) * 1e3:.3f} ms\")\nprint(\"memory carried between steps: RNN 64 numbers, LSTM 128 (h and c)\")"),
 ("md", "## Try changing this\n\n- Replace `nn.LSTM` with `nn.GRU`. Where does it land on gaps 20 and 30?\n- Remove gradient clipping for the RNN at gap 20. What happens to the loss?\n- Set the LSTM’s forget-gate bias to 2.0 instead of 0.5. Does gap 40 become learnable?"),
]

F = "../lessons/27-rnn-lstm/"
TERMS = [
 dict(id="recurrent-neural-network", name="Recurrent neural network", also="RNN, recurrent layer", defn="A network that reads a sequence one step at a time, combining each input with a hidden state carried from the step before, using the same weights at every step.",
      phys="A one-number RNN with weight 0.5 remembers an input as 0.762, then 0.363, then 0.180.", first=(F + "#rnn", "Lesson 27 · 2 The RNN"), rel=["hidden-state", "lstm", "backpropagation-through-time"]),
 dict(id="hidden-state", name="Hidden state", also="state, memory vector", defn="The fixed-size vector a recurrent network carries from one step to the next: its memory of everything read so far.",
      phys="64 numbers whether the stream has run for a second or a week.", first=(F + "#rnn", "Lesson 27 · 2 The RNN"), rel=["recurrent-neural-network"]),
 dict(id="backpropagation-through-time", name="Backpropagation through time", also="BPTT", defn="Training a recurrent network by unrolling it into one copy per step and running backpropagation through all of them; the slopes from every step add into the shared weights.",
      phys="The slope from step 3 back to step 1 is a product of six factors: 0.088.", first=(F + "#rnn", "Lesson 27 · 2 The RNN"), rel=["backpropagation", "vanishing-gradient"]),
 dict(id="lstm", name="LSTM", also="long short-term memory", defn="A recurrent network with a separate cell memory and three gates (forget, input, output). The memory passes between steps by c = f × c + i × g, with no squashing, so slopes survive over longer gaps.",
      phys="On a memory test with a gap of 20 it learned within 500 steps, where a plain RNN took 1,500 or more, or failed.", first=(F + "#lstm", "Lesson 27 · 5 The LSTM"), rel=["gate", "recurrent-neural-network", "vanishing-gradient"]),
 dict(id="gate", name="Gate", also="gating", defn="A sigmoid layer whose outputs, between 0 and 1, multiply another signal: 0 blocks it, 1 lets it through. LSTMs and GRUs use gates to decide what to keep, write and show.",
      phys="A forget gate of 0.881 keeps 88% of the cell memory for the next step.", first=(F + "#lstm", "Lesson 27 · 5 The LSTM"), rel=["lstm", "sigmoid"]),
 dict(id="gradient-clipping", name="Gradient clipping", also="clip grad norm", defn="Scaling the slopes down whenever their overall size exceeds a limit, so one unlucky batch cannot throw the weights far off. Standard for recurrent networks and transformers.",
      phys="Every training step in the memory test clipped the slopes to an overall size of 1.0.", first=(F + "#vanish", "Lesson 27 · 4 Vanishing in time"), rel=["vanishing-gradient"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l27_yt.py"))
