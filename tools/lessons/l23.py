"""Lesson 23 · Number formats and a first look at quantisation. Every number recomputed in the notebook; lab data from l23_make_data.py.
0.1 stored: float32 0.10000000149011612, float16 0.0999755859375, bfloat16 0.10009765625.
Gap after 1 (epsilon): float32 1.19e-7, float16 0.000977, bfloat16 0.0078125. Largest: float32 3.4e38, float16 65,504, bfloat16 3.39e38.
float16: 70,000 -> inf; 1 + 0.0001 -> 1. bfloat16: 70,000 -> 70,144.
Worked int8: w = (0.421, -1.27, 0.053, 0.904, -0.338): scale 1.27 / 127 = 0.01; q = (42, -127, 5, 90, -34); back 0.42, -1.27, 0.05, 0.90, -0.34; errors <= 0.004 (at most scale / 2).
Digit reader (Lesson 22, SGD 1, epoch 28), weights of both layers rounded, validation / test accuracy:
float32 98.3 / 96.9; float16 and bfloat16 identical; 8-bit one scale 98.3 / 96.9, per row 98.1 / 96.7; 6-bit 97.2 / 97.2 both;
4-bit one scale 96.9 / 95.0, per row 97.2 / 96.7; 3-bit 89.7 / 89.2 vs 94.4 / 94.2; 2-bit 17.8 / 17.2 vs 44.8 / 45.6.
Layer 1 weights from -2.975 to 1.953; row 44 has largest size 0.118: at 4 bits with one scale (step 2.975 / 7 = 0.425) all 64 of its weights become 0.
Files: float32 21,429 bytes, float16 11,701, PyTorch dynamic int8 8,327-8,405 depending on the file name stored inside (test 97.2%, validation 98.1%).
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), 4096 -> 4096 -> 4096 (33.6 M parameters), three runs:
file 134,252,681 -> 33,590,691 bytes; one input 1.7-1.85 ms -> 0.63-0.77 ms; 64 inputs 12-23 ms -> 3.3-4.5 ms (four runs); outputs differ by at most 2.5% of the largest."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox

DATA = json.load(open(os.path.join(os.path.dirname(__file__), "l23_data.json")))
G = "../../glossary/#"
S = []
S.append(dict(id="bits", toc="Numbers as bits", h2="Every weight is a pattern of bits", body=f'''
  <p>The digit reader of Lesson 22 is 4,810 numbers. A 7-billion-parameter language model is 7 billion. How many bits each number gets decides how much memory the model needs, how fast it runs, and, if we are careless, how well it works. Small devices live or die by this choice.</p>
  <p>Whole numbers are simple. With 8 bits and one bit for the sign, an <b>int8</b> holds every whole number from −128 to 127, exactly. Numbers with fractions are harder: a <a href="{G}floating-point">floating-point</a> number stores three parts, like a number written in scientific notation, 6.02 × 10²³:</p>
  <div class="ex">
   <div><h3>Sign</h3><p>1 bit: plus or minus.</p></div>
   <div><h3>Exponent</h3><p>How far to move the point: sets the <b>range</b>, from tiny to huge.</p></div>
   <div><h3>Mantissa</h3><p>The digits themselves: sets the <b>precision</b>, how finely values are told apart.</p></div>
  </div>'''))

S.append(dict(id="formats", toc="Three float formats", h2="Three float formats, three trade-offs", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>format</th><th>bits: sign · exponent · mantissa</th><th>0.1 is stored as</th><th>gap just above 1</th><th>largest</th></tr></thead><tbody>
   <tr><th>float32</th><td>1 · 8 · 23</td><td>0.10000000149…</td><td>0.00000012</td><td>3.4 × 10³⁸</td></tr>
   <tr><th>float16</th><td>1 · 5 · 10</td><td>0.0999755859375</td><td>0.00098</td><td>65,504</td></tr>
   <tr><th><a href="{G}bfloat16">bfloat16</a></th><td>1 · 8 · 7</td><td>0.10009765625</td><td>0.0078</td><td>3.4 × 10³⁸</td></tr>
  </tbody></table></div>
  <p>Not even float32 stores 0.1 exactly, because 0.1 has no finite binary expansion, just as 1/3 has none in decimal. The two 16-bit formats split their bits differently. <b>float16</b> keeps more digits but a short range: 70,000 becomes infinity, and 1 + 0.0001 rounds back to 1. <b>bfloat16</b> (“brain float”, from Google) keeps float32’s whole range and gives up digits: 70,000 becomes 70,144.</p>
  <p>Training mostly cares about range, because slopes can be tiny or huge, so bfloat16 is the usual training format on recent hardware.</p>
  <p>For answering, the digit reader does not notice either: with its weights in float16 or bfloat16, it scores exactly the same 98.3% on validation and 96.9% on test as in float32. Its file shrinks from 21,429 bytes to 11,701.</p>
  {quizbox("q1")}'''))

S.append(dict(id="quant", toc="Quantisation", h2="Quantisation: weights as small whole numbers", body=f'''
  <p>Go further and store each weight as an 8-bit whole number. <a href="{G}quantisation">Quantisation</a> picks a <a href="{G}scale-factor">scale</a> s, stores q = round(w ÷ s), and recovers w ≈ q × s when needed. With 8 bits, q runs from −127 to 127, so the scale is the largest weight’s size divided by 127.</p>
  <h3>Worked example: five weights to int8</h3>
  <ul class="work">
   <li>Weights: 0.421, −1.27, 0.053, 0.904, −0.338. Largest size 1.27, so s = 1.27 ÷ 127 = <b>0.01</b></li>
   <li>Divide and round: q = 42, −127, 5, 90, −34</li>
   <li>Back again: 0.42, −1.27, 0.05, 0.90, −0.34. Errors 0.001, 0, 0.003, 0.004, 0.002, never more than s ÷ 2 = 0.005</li>
  </ul>
  <p>Each weight now takes 1 byte instead of 4, and the processor can multiply whole numbers, which is cheaper than multiplying floats. The catch is the scale. One large weight sets s for everyone, and with few bits the small weights can all round to 0. The fix is to give each row of the weight matrix, each neuron, its own scale: <b>per-row</b> (or per-channel) quantisation. It costs one extra number per row.</p>
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The quantisation lab", h2="Try it: round the digit reader", body='''
  <p>These are the real 64 × 64 first-layer weights of the Lesson 22 digit reader. Pick how many bits each weight keeps and whether the whole layer shares one scale or each row has its own. The picture shows one row, one neuron: grey dots are its original weights, red dots where they land after rounding. Accuracy figures come from real runs with both layers rounded this way.</p>
  <div class="btns" id="qbits" role="group" aria-label="Bits per weight"></div>
  <div class="btns" id="qmode" role="group" aria-label="Scale"></div>
  <div class="lab2">
   <div><svg id="qv" class="fig2" viewBox="0 0 360 230" role="img" aria-label="One row of weights before and after rounding"></svg>
    <div class="ctl"><label for="qrow">Row (neuron)</label><input id="qrow" type="range" min="0" max="63" step="1" value="44"><output id="qrowo">44</output></div></div>
   <div><div class="res" id="qres" aria-live="polite"></div><p class="small" id="qnote"></p></div>
  </div>
  <p>Start at 4 bits with one scale on row 44. Its weights are all smaller than 0.12, but the layer’s largest weight is 2.975, so the step between allowed values is 2.975 ÷ 7 = 0.425 and every one of the 64 weights rounds to 0: that neuron has been switched off.</p>
  <p>Switch to per-row scales and its weights come back. Over the whole network, 8 and 6 bits change nothing beyond luck (one validation picture is 0.28 points). At 4 bits, one scale starts to hurt and per-row scales hold up. At 3 bits both lose, and 2 bits breaks the reader.</p>'''))

S.append(dict(id="real", toc="Quantising for real", h2="What real quantisers add", body=f'''
  <p>The lab rounds weights and then multiplies in floats again, which shows the error but not the speed. Real int8 inference keeps the multiplications in whole numbers and scales once at the end. PyTorch’s built-in dynamic quantiser does exactly that for linear layers: it stores int8 weights and turns each layer’s inputs into int8 on the fly.</p>
  <p>On the digit reader it scores 97.2% on test, and the file shrinks from about 21 KB to about 8.4 KB, not a full quarter because the file’s names and layout do not shrink.</p>
  <p>Three refinements you will meet later. <b>Calibration</b> runs some real inputs through the model to pick scales for the activations too, not only the weights. <b>Quantisation-aware training</b> simulates the rounding during training, so the model learns weights that survive it.</p>
  <p>And large language models use <b>4-bit</b> formats with a scale for every small group of weights (32 to 128), which is how a model that needs 28 GB in float32 runs in about 4 GB (Stage 6 and 12). The quantisation survey in this lesson’s reading covers all three.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the same layers in 8 bits", body='''
  <div class="note edge">
  <p>The digit reader is too small to time usefully, so this test uses two 4096 × 4096 linear layers, 33.6 million parameters, about the size of one block of a small language model. <b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), float32 against PyTorch’s dynamic int8, four separate runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>float32</th><th>int8</th></tr></thead><tbody>
   <tr><td>file size</td><td>134.3 MB</td><td>33.6 MB</td></tr>
   <tr><td>one input</td><td>1.7 to 1.85 ms</td><td>0.63 to 0.77 ms</td></tr>
   <tr><td>64 inputs</td><td>12 to 23 ms</td><td>3.3 to 4.5 ms</td></tr>
  </tbody></table></div>
  <p>A quarter of the memory and two to five times the speed, with outputs that differ by at most 2.5% of the largest output on random inputs. Whether that difference matters is decided by accuracy on your own task, as in the lab, never by the speed table.</p>
  <p>This processor has fast whole-number instructions; an older or smaller processor may gain less or more, and many small boards and phone chips have units built only for int8. Run the notebook’s timing cell on your board before planning around these numbers.</p>
  <p>PyTorch now marks its built-in quantiser as deprecated, though it is still present in version 2.16; its successor is the separate open-source <b>torchao</b> package. The notebook uses the built-in one if it is there and does the rounding by hand either way, so the ideas do not depend on either.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where low-bit numbers run", body='''
  <div class="ex">
   <div><h3>Local language models</h3><p>llama.cpp’s GGUF files store open-weight models in 8, 5 or 4 bits with per-group scales, so a 7-billion-parameter model runs on a laptop with no GPU.</p></div>
   <div><h3>Phones and small boards</h3><p>Their neural processing units mostly compute in int8. A model must be quantised before it can use them.</p></div>
   <div><h3>Microcontrollers</h3><p>TensorFlow Lite Micro and similar runtimes run int8 models in a few hundred kilobytes of memory, on chips with no floating-point unit at all.</p></div>
   <div><h3>Training</h3><p>Large models train in bfloat16 with float32 copies of the weights kept for the updates, saving memory without losing range.</p></div>
  </div>'''))

S.append(dict(id="zero", toc="Zero points", num=False, fold=True, h2="Zero points: when values are not centred", body='''
  <p>The lab’s symmetric scheme maps −max … max onto −127 … 127. ReLU outputs are never negative, so half of those levels would be wasted on them. <b>Asymmetric</b> quantisation adds a zero point z: q = round(x ÷ s) + z, using 0 … 255 for the range min … max.</p>
  <p>Example: values from 0 to 6 with 8 bits give s = 6 ÷ 255 ≈ 0.0235 and z = 0, twice as fine as the symmetric scale 6 ÷ 127. Activations usually use zero points; weights, which are roughly centred on 0, usually do not.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · numbers as bits, three float formats", ["bits", "formats"]),
         ("Quantise", "Sections 3–4 · scales, int8, and the lab on real weights", ["quant", "lab"]),
         ("For real", "Sections 5–6 · real quantisers and the edge corner", ["real", "edge"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In a floating-point number, the exponent mainly sets…", ["the precision of each value", "the range", "the sign of the number", "the speed of the maths"], 1, "The exponent sets the range, from tiny to huge; the mantissa sets how finely values are told apart.",
   ["That is the mantissa’s job.", None, "That is the single sign bit.", "Speed depends on the hardware."]],
  ["Why is bfloat16 preferred over float16 for training?", ["It is more precise than float16", "It keeps float32’s range", "It uses fewer bits than float16", "It stores every slope exactly"], 1, "Keeping float32’s range means very small and very large slopes do not vanish or overflow: float16 overflows above 65,504, bfloat16 reaches 3.4 × 10³⁸.",
   ["It is less precise: 7 mantissa bits against 10.", None, "Both use 16.", "Neither is."]],
 ],
 "q2": [
  ["Weights 0.421, −1.27, 0.053, 0.904, −0.338 with int8 and one scale. What is the scale?", ["0.01", "1.27", "0.1", "127"], 0, "Largest size ÷ 127 = 1.27 ÷ 127.",
   [None, "That is the largest weight itself.", "Ten times too big.", "That is the largest int8 value."]],
  ["Why can one large weight hurt the others?", ["It slows the whole model down", "It sets the shared scale", "It changes the bits of the format", "It cannot: each weight is separate"], 1, "Step = largest ÷ levels, so one large weight widens the step and small weights may round to 0.",
   ["Speed is unaffected.", None, "The format is fixed.", "Row 44 in the lab shows it."]],
 ],
 "q3": [
  ["PyTorch’s dynamic int8 file of the digit reader is about 8.4 KB, not a quarter of its 21 KB. Why?", ["The weights did not shrink at all", "Names and layout do not shrink", "int8 takes 2 bytes per weight", "It saves the float weights as well"], 1, "The file’s names and layout do not shrink, and they matter in a tiny model; for a 134 MB model the ratio was almost exactly 4.",
   ["They went from 4 bytes to 1.", None, "int8 is 1 byte.", "It stores only the int8 weights and scales."]],
  ["What does calibration do?", ["Trains the model again on new data", "Picks activation scales from inputs", "Removes neurons that are never used", "Converts every weight to float16"], 1, "It runs real inputs through the model to choose scales for the activations: weights are known in advance, activation ranges must be observed.",
   ["No training happens.", None, "Nothing is removed.", "That is a different conversion."]],
 ],
 "final": [
  ["How does float32 store 0.1?", ["Exactly, as 0.1", "As the nearest value, 0.10000000149…", "As 0, the closest small number", "As 1/10, two whole numbers"], 1, "0.1 has no finite binary expansion, so float32 keeps the nearest value it can hold.",
   ["No binary float can.", None, "It is very close, not 0.", "Floats do not store fractions as two whole numbers."]],
  ["In float16, what is 70,000?", ["70,000", "70,144", "infinity", "65,504"], 2, "float16 tops out at 65,504.",
   ["Too big for its range.", "That is bfloat16.", None, "It does not clamp to the largest; it overflows."]],
  ["Int8 with scale 0.01: which value can it not represent within 0.005?", ["0.37", "−1.15", "1.31", "0.004"], 2, "The largest is 127 × 0.01 = 1.27.",
   ["37 × 0.01.", "−115 × 0.01.", None, "It rounds to 0, an error of 0.004."]],
  ["Why does per-row quantisation help?", ["It gives each weight more bits", "Each row gets its own scale", "It skips the smallest weights", "It is the same as per-tensor"], 1, "Each neuron gets a scale that fits its own weights: row 44 survives 4 bits with its own scale.",
   ["Same number of bits per weight.", None, "It keeps them.", "It differs exactly when rows differ in size."]],
  ["For the digit reader, which change cost clearly more than luck?", ["float16", "8 bits per weight", "6 bits per weight", "3 bits per weight"], 3, "3 bits: about 89 to 94% instead of 98% on validation.",
   ["Identical scores.", "At most one validation picture.", "Within a picture or two.", None]],
  ["Weights from 4 bytes to 1 byte means a model needing 28 GB in float32 needs about…", ["28 GB", "14 GB", "7 GB", "1 GB"], 2, "A quarter.",
   ["That is float32.", "That is 16-bit.", None, "Too small for 8 bits."]],
  ["On the course machine, two 4096 × 4096 layers in int8 ran 2 to 5 times faster. What decides whether to ship them?", ["The speed table alone", "Accuracy on your own task", "The size of the file name", "The number of layers converted"], 1, "Accuracy on your own task, measured as in the lab: speed means nothing if the answers break.",
   ["Speed alone can hide broken answers.", None, "Irrelevant.", "Irrelevant."]],
  ["Why do llama.cpp’s 4-bit files use a scale for every small group of weights?", ["To make loading the file faster", "So each group’s scale fits it", "Because GGUF requires groups", "To store the weights as floats"], 1, "Groups of 32 to 128 weights each get a scale that fits them, keeping 4 bits usable: per-row taken further, per-group.",
   ["It is for accuracy.", None, "It is a design choice for accuracy.", "The weights are whole numbers."]],
 ],
}

LAB = "const QW=" + json.dumps(DATA["W"]) + ",QR=" + json.dumps(DATA["res"]) + ";\n" + r'''
const $=id=>document.getElementById(id);let bits=4,mode='t';
$('qbits').innerHTML='<span class="small" style="align-self:center">Bits per weight</span>'+[32,8,6,4,3,2].map(b=>`<button data-b="${b}" aria-pressed="${b===bits}">${b===32?'32 (float)':b}</button>`).join('');
$('qmode').innerHTML='<span class="small" style="align-self:center">Scale</span><button data-m="t" aria-pressed="true">One for the layer</button><button data-m="r" aria-pressed="false">One per row</button>';
$('qbits').querySelectorAll('button').forEach(b=>b.onclick=()=>{bits=+b.dataset.b;$('qbits').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
$('qmode').querySelectorAll('button').forEach(b=>b.onclick=()=>{mode=b.dataset.m;$('qmode').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
const amax=a=>a.reduce((m,v)=>Math.max(m,Math.abs(v)),0),LAY=amax(QW.flat());
function quant(row){if(bits===32)return [row.slice(),0];const qm=2**(bits-1)-1,s=(mode==='r'?amax(row):LAY)/qm;return [row.map(v=>Math.max(-qm,Math.min(qm,Math.round(v/s)))*s),s]}
function draw(){const r=+$('qrow').value;$('qrowo').textContent=r;const row=QW[r],[qr,s]=quant(row);
 const lim=Math.max(amax(row),bits===32?0:s*0.5)*1.08,X=i=>48+i*(300/63),Y=v=>115-v/lim*95;let h='';
 h+=`<line x1="44" y1="${Y(0)}" x2="352" y2="${Y(0)}" style="stroke:var(--line);stroke-width:1.4"/>`;
 [lim/1.08,-lim/1.08].forEach(v=>h+=`<text x="40" y="${Y(v)+4}" text-anchor="end" style="font:500 12px var(--f-mono);fill:var(--mute)">${v.toFixed(2)}</text>`);
 if(bits!==32){const qm=2**(bits-1)-1;for(let k=-qm;k<=qm;k++){const v=k*s;if(Math.abs(v)<=lim)h+=`<line x1="44" y1="${Y(v)}" x2="352" y2="${Y(v)}" style="stroke:var(--hot);stroke-width:0.6;opacity:0.35"/>`}}
 row.forEach((v,i)=>{h+=`<line x1="${X(i)}" y1="${Y(v)}" x2="${X(i)}" y2="${Y(qr[i])}" style="stroke:var(--mute);stroke-width:1"/><circle cx="${X(i)}" cy="${Y(v)}" r="3" style="fill:var(--mute)"/><circle cx="${X(i)}" cy="${Y(qr[i])}" r="3.2" style="fill:var(--hot)"/>`});
 h+=`<text x="198" y="226" text-anchor="middle" style="font:500 12px var(--f-body);fill:var(--mute)">grey: original · red: rounded · lines: allowed values</text>`;
 $('qv').innerHTML=h;
 const zeros=bits===32?0:qr.filter(v=>v===0).length,key=bits===32?'32':bits+mode,res=QR[key];
 let err=0,n=0;QW.forEach(rw=>{const [q]=quant(rw);rw.forEach((v,i)=>{err+=Math.abs(q[i]-v);n++})});
 $('qres').innerHTML=`<div><span>This row: weights rounded to 0</span><b class="num">${zeros} of 64</b></div><div><span>Layer 1: mean rounding error</span><b class="num">${(err/n).toFixed(4)}</b></div><div><span>Validation accuracy (real run)</span><b class="num">${(res[0]*100).toFixed(1)}%</b></div><div><span>Test accuracy (real run)</span><b class="num">${(res[1]*100).toFixed(1)}%</b></div>`;
 $('qnote').textContent=bits===32?'Original float32 weights.':`Step between allowed values: ${s.toFixed(4)}${mode==='t'?' for every row':' for this row'}; ${bits} bits give ${2**bits-1} levels from −${2**(bits-1)-1} to ${2**(bits-1)-1}.`}
$('qrow').oninput=draw;draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch and scikit-learn. Colab has both. On your own computer, install them once (see the lesson page for the offline way). "
            "Nothing is downloaded. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import torch, numpy as np, platform, time, os, tempfile, copy, warnings
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

LESSON = dict(
    num=23, slug="23-number-formats", stage=4, stage_name="Neural networks and PyTorch", concept="numfmt",
    title="Number formats and a first look at quantisation", short="Number formats and quantisation",
    lede="How many bits does a weight need? You will see how float32, float16 and bfloat16 store numbers and where each breaks, round weights to 8-bit whole numbers by hand, round the real digit reader down to 2 bits and watch where it fails, and measure what int8 saves in memory and time on a processor.",
    minutes=50, needs="needs Lesson 22",
    sections=S, route=ROUTE, quiz=QUIZ, js=[LAB], browser=False,
    notebook="lesson-23-number-formats.ipynb",
    nb_intro="Now type it yourself. The notebook shows how each float format stores numbers and where it overflows or rounds, quantises five weights to int8 by hand, retrains the Lesson 22 digit reader, rounds it to 8 down to 2 bits with one scale and per-row scales, tries float16 and bfloat16 and PyTorch’s dynamic int8, and times float32 against int8 on two large layers.",
    nb_note="This notebook needs PyTorch and scikit-learn, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet once they are installed. For a CPU-only PyTorch, which is much smaller, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch scikit-learn numpy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("floating-point", "floating point"), ("bfloat16", "bfloat16"), ("quantisation", "quantisation"), ("scale-factor", "scale")],
    prev=("Lesson 22 · The training loop", "An MLP trained end to end.", "../22-training-loop/"),
    next=("Lesson 24 · Convolutional networks", "Stage 5 begins: vision.", "../24-cnn/"),
    next_text="This finishes Stage 4. Next, Stage 5 opens with convolutional networks, which read images by sliding small filters over them, and keep the edge corner going.",
    read='<a href="../../sources/#src-quantsurvey">Gholami et al., A Survey of Quantization Methods</a>, section III, Basic Concepts of Quantization (uniform and symmetric quantisation, scale and zero point, calibration, post-training against quantisation-aware training), and <a href="../../sources/#src-aie">Huyen, AI Engineering</a>, chapter 9, Inference Optimization, the quantisation part. Read them after the lesson.',
)

CHEAT = dict(
    lede="Float formats and their trade-offs, int8 quantisation with a scale, one scale against per-row scales, what the digit reader keeps at each bit width, and measured int8 savings. Prints on one sheet.",
    key_aria="the stored integer q equals round of w over s, and w is recovered as q times s",
    key=[(None, "q = round(w ÷ s)", "Store", "a small whole number"), ("·", "w ≈ q × s", "Recover", "error at most s ÷ 2"), ("·", "s = max |w| ÷ 127", "Scale for int8", "set by the largest weight")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#floating-point">float</a> trades range (exponent bits) against precision (mantissa bits). <a href="../../../glossary/#quantisation">Quantisation</a> stores weights as small whole numbers with a <a href="../../../glossary/#scale-factor">scale</a>: a quarter of the memory in int8, and cheaper arithmetic, if accuracy on your task holds.</p>'),
     dict(h="Float formats", body='<table><tr><td>float32 1·8·23</td><td class="eq">gap 1.2 × 10⁻⁷ · max 3.4 × 10³⁸</td></tr><tr><td>float16 1·5·10</td><td class="eq">gap 0.00098 · max 65,504</td></tr><tr><td><a href="../../../glossary/#bfloat16">bfloat16</a> 1·8·7</td><td class="eq">gap 0.0078 · max 3.4 × 10³⁸</td></tr></table>'),
     dict(h="Digit reader, val / test %", body='<table><tr><td>float32, float16, bfloat16</td><td class="eq">98.3 / 96.9</td></tr><tr><td>8-bit (either scale)</td><td class="eq">98.1–98.3 / 96.7–96.9</td></tr><tr><td>4-bit one scale · per row</td><td class="eq">96.9 / 95.0 · 97.2 / 96.7</td></tr><tr><td>3-bit one scale · per row</td><td class="eq">89.7 / 89.2 · 94.4 / 94.2</td></tr><tr><td>2-bit</td><td>broken: 18 to 45%</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz: two 4096 × 4096 layers, int8 vs float32.</li><li>Memory 134 MB → 34 MB; 2 to 5 times faster.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>One large weight sets a shared scale: use per-row or per-group scales.</li><li>Judge by accuracy on your task, not by the speed table.</li><li>torch.ao.quantization is deprecated; torchao is its successor.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>s = w.abs().amax(dim=1, keepdim=True) / 127        # one scale per row\nq = torch.round(w / s).clamp(-127, 127).to(torch.int8)\nw_back = q.float() * s                            # error at most s / 2</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch and scikit-learn, so use Colab or your own computer; it needs no internet. "
          "It follows the lesson: float formats, int8 by hand, rounding the digit reader, real int8, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. How the float formats store numbers"),
 ("code", "for name, dt in [(\"float32\", torch.float32), (\"float16\", torch.float16), (\"bfloat16\", torch.bfloat16)]:\n    fi = torch.finfo(dt)\n    print(f\"{name:>8}: 0.1 -> {torch.tensor(0.1, dtype=dt).item()!r:<22} gap above 1 {fi.eps:<12.3g} largest {fi.max:.4g}\")\nwith warnings.catch_warnings():\n    warnings.simplefilter(\"ignore\")\n    print(\"70,000 in float16:\", torch.tensor(70000.0).to(torch.float16).item(), \"| in bfloat16:\", torch.tensor(70000.0).to(torch.bfloat16).item())\nprint(\"1 + 0.0001 in float16:\", (torch.tensor(1.0, dtype=torch.float16) + torch.tensor(1e-4, dtype=torch.float16)).item())"),
 ("md", "## 2. Five weights to int8, by hand"),
 ("code", "w = torch.tensor([0.421, -1.27, 0.053, 0.904, -0.338])\ns = w.abs().max() / 127\nq = torch.round(w / s).clamp(-127, 127).to(torch.int8)\nback = q.float() * s\nprint(f\"scale {s.item():.4f} | q {q.tolist()} | back {[round(v, 3) for v in back.tolist()]}\")\nprint(f\"errors {[round(v, 4) for v in (back - w).abs().tolist()]} | at most scale / 2 = {s.item() / 2:.4f}\")"),
 ("md", "## 3. Retrain the Lesson 22 digit reader\n\nSame data, split, seed and recipe (SGD, learning rate 1, 30 epochs, best validation epoch kept)."),
 ("code", "from sklearn.datasets import load_digits\nfrom sklearn.model_selection import train_test_split\nd = load_digits(); X = (d.data / 16).astype(np.float32); y = d.target\nXtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)\nXva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=0, stratify=ytmp)\nXtr, Xva, Xte, ytr, yva, yte = map(torch.tensor, (Xtr, Xva, Xte, ytr, yva, yte))\ntorch.manual_seed(0)\nmodel = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))\nopt = torch.optim.SGD(model.parameters(), lr=1.0)\nloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))\nbest = -1\nfor epoch in range(30):\n    model.train()\n    for xb, yb in loader:\n        loss = F.cross_entropy(model(xb), yb); opt.zero_grad(); loss.backward(); opt.step()\n    model.eval()\n    with torch.no_grad():\n        va = (model(Xva).argmax(1) == yva).float().mean().item()\n    if va > best: best, state = va, copy.deepcopy(model.state_dict())\nmodel.load_state_dict(state); model.eval()\nacc = lambda m, X, y: (m(X).argmax(1) == y).float().mean().item()\nwith torch.no_grad():\n    print(f\"float32: validation {acc(model, Xva, yva):.1%} | test {acc(model, Xte, yte):.1%}\")\nW = model[0].weight.detach()\nprint(f\"layer 1 weights from {W.min():.3f} to {W.max():.3f}; smallest row size {W.abs().amax(1).min():.3f} (row {int(W.abs().amax(1).argmin())})\")"),
 ("md", "## 4. Round it: bits, one scale or per-row scales"),
 ("code", "def fake_quant(w, bits, per_row):\n    qmax = 2 ** (bits - 1) - 1\n    s = (w.abs().amax(1, keepdim=True) if per_row else w.abs().max()) / qmax\n    return torch.round(w / s).clamp(-qmax, qmax) * s\n\nrows = []\nwith torch.no_grad():\n    for bits in [8, 6, 4, 3, 2]:\n        for per_row in [False, True]:\n            m = copy.deepcopy(model)\n            for layer in (m[0], m[2]):\n                layer.weight.copy_(fake_quant(layer.weight, bits, per_row))\n            err = (m[0].weight - model[0].weight).abs().mean().item()\n            print(f\"{bits} bits, {'per row  ' if per_row else 'one scale'}: validation {acc(m, Xva, yva):.1%} | test {acc(m, Xte, yte):.1%} | mean error {err:.4f}\")\n    for name, dt in [(\"float16\", torch.float16), (\"bfloat16\", torch.bfloat16)]:\n        m = copy.deepcopy(model).to(dt)\n        print(f\"{name}: validation {acc(m, Xva.to(dt), yva):.1%} | test {acc(m, Xte.to(dt), yte):.1%}\")\n    r = int(W.abs().amax(1).argmin())\n    print(f\"row {r} at 4 bits: one scale leaves {int((fake_quant(W, 4, False)[r] != 0).sum())} of 64 weights non-zero; per row leaves {int((fake_quant(W, 4, True)[r] != 0).sum())}\")"),
 ("md", "## 5. Real int8 with PyTorch, and file sizes\n\nPyTorch marks its built-in quantiser as deprecated (its successor is the torchao package). If your version no longer has it, this cell says so and the rest still runs."),
 ("code", "def size(sd):\n    path = os.path.join(tempfile.gettempdir(), \"l23.pt\"); torch.save(sd, path); return os.path.getsize(path)\nprint(\"file, float32:\", size(model.state_dict()), \"bytes | float16:\", size({k: v.half() for k, v in model.state_dict().items()}), \"bytes\")\nquantize_dynamic = getattr(getattr(torch, \"ao\", None) and torch.ao.quantization, \"quantize_dynamic\", None)\nif quantize_dynamic is None:\n    print(\"This PyTorch has no built-in dynamic quantiser; see the torchao package.\")\nelse:\n    with warnings.catch_warnings():\n        warnings.simplefilter(\"ignore\")\n        qmodel = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)\n    with torch.no_grad():\n        print(f\"dynamic int8: validation {acc(qmodel, Xva, yva):.1%} | test {acc(qmodel, Xte, yte):.1%} | file {size(qmodel.state_dict())} bytes\")"),
 ("md", "## 6. Edge corner: two large layers, float32 against int8\n\nThe lesson’s numbers come from the course machine. These are yours. The file is about 134 MB in float32, so this needs some free memory."),
 ("code", "def median_time(f, n):\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\ntorch.manual_seed(0)\nbig = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 4096)).eval()\nprint(\"parameters:\", sum(p.numel() for p in big.parameters()), \"| float32 file\", size(big.state_dict()), \"bytes\")\nx1, x64 = torch.randn(1, 4096), torch.randn(64, 4096)\nwith torch.inference_mode():\n    print(f\"float32: one input {median_time(lambda: big(x1), 100) * 1e3:.2f} ms | 64 inputs {median_time(lambda: big(x64), 30) * 1e3:.2f} ms\")\n    if quantize_dynamic is not None:\n        with warnings.catch_warnings():\n            warnings.simplefilter(\"ignore\")\n            qbig = quantize_dynamic(big, {nn.Linear}, dtype=torch.qint8)\n        print(f\"int8:    one input {median_time(lambda: qbig(x1), 100) * 1e3:.2f} ms | 64 inputs {median_time(lambda: qbig(x64), 30) * 1e3:.2f} ms | file {size(qbig.state_dict())} bytes\")\n        print(f\"largest output difference: {((qbig(x64) - big(x64)).abs().max() / big(x64).abs().max()).item():.1%} of the largest output\")"),
 ("md", "## Try changing this\n\n- In section 4, quantise only the first layer and keep the second in float32. Which layer is more sensitive?\n- Use groups of 16 weights within each row, each with its own scale, at 3 bits. Does it beat per-row scales?\n- In section 2, add an outlier weight of 12.0. What happens to the error on the other five?"),
]

F = "../lessons/23-number-formats/"
TERMS = [
 dict(id="floating-point", name="Floating point", also="float, float32, float16", defn="A way of storing real numbers in bits as a sign, an exponent and a mantissa, like scientific notation. The exponent bits set the range; the mantissa bits set the precision.",
      phys="float32 stores 0.1 as 0.10000000149…; float16 cannot hold 70,000 at all.", first=(F + "#bits", "Lesson 23 · 1 Numbers as bits"), rel=["bfloat16", "quantisation"]),
 dict(id="bfloat16", name="bfloat16", also="brain float, bf16", defn="A 16-bit float format with float32’s 8 exponent bits and only 7 mantissa bits: the full range of float32 with less precision. The usual format for training large models on recent hardware.",
      phys="70,000 becomes 70,144: rough, but never infinity.", first=(F + "#formats", "Lesson 23 · 2 Three float formats"), rel=["floating-point"]),
 dict(id="quantisation", name="Quantisation", also="quantization, int8, low-bit inference", defn="Storing a model’s numbers with fewer bits, usually as small whole numbers with a scale: q = round(w ÷ s), w ≈ q × s. It cuts memory and can speed up arithmetic, at some cost in accuracy.",
      phys="The digit reader keeps its accuracy at 8 and 6 bits, loses some at 4 with one scale, and breaks at 2.", first=(F + "#quant", "Lesson 23 · 3 Quantisation"), rel=["scale-factor", "floating-point"]),
 dict(id="scale-factor", name="Scale (quantisation)", also="scale factor, step size, per-channel scale", defn="The number that converts between stored whole numbers and real values in quantisation. One scale can be shared by a whole layer, or each row, channel or small group of weights can have its own.",
      phys="One large weight of 2.975 sets a step of 0.425 at 4 bits, and a row of small weights all round to 0.", first=(F + "#quant", "Lesson 23 · 3 Quantisation"), rel=["quantisation"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l23_yt.py"))
