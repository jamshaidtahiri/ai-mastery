"""Lesson 28 · Attention from scratch. NumPy only; runs in the in-browser lab. The PyTorch training cell is optional and skips itself there.
Worked example: keys (1,0), (0,1), (1,1); values (10,0), (0,10), (5,5); query (2,0): scores 2, 0, 2; weights 0.468, 0.063, 0.468; output (7.02, 2.98).
Scaled by sqrt(2): scores 1.414, 0, 1.414; weights 0.446, 0.108, 0.446.
Random vectors, 8 keys, 2,000 queries (seed 0): score spread (standard deviation) 2.0 / 8.0 / 22.7 for d = 4 / 64 / 512;
average largest weight unscaled 0.52 / 0.88 / 0.96, scaled 0.34 / 0.36 / 0.37.
Self-attention on X = (1,0), (0,1), (1,1), V = X: scores X Xt = [[1,0,1],[0,1,1],[1,1,2]];
scaled by sqrt(2) and masked, causal weights rows [1,0,0], [0.330,0.670,0], [0.248,0.248,0.503]; outputs (1,0), (0.330,0.670), (0.752,0.752). Without the scaling: [0.269,0.731,0], [0.212,0.212,0.576].
Hand-built retrieval for the Lesson 27 memory test (query = beta x position 1): weight on step 1 = e^beta / (e^beta + gap - 1):
gap 40: beta 5 0.792, 10 0.998; gap 400: beta 5 0.271, 10 0.982, 20 1.000. 100% right on 2,000 test sequences at beta 10.
Trained (PyTorch, course machine): one attention layer, width 32, learned positions, Adam 1e-3, batch 64, clipping 1.0, same data as Lesson 27:
gaps 10, 40, 100 at 100% by the first check (250 steps), gap 400 87.1% at 250 and 100% at 500; average weight on step 1 rounds to 1.000.
Multi-head layer, width 64: 4 x 64 x 64 + 4 x 64 = 16,640 parameters, whatever the number of heads.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, NumPy 2.5 float32), six runs, width 64:
full self-attention n = 64: 0.06-0.09 ms; 256: 0.70-1.15 ms; 1,024: 16-21 ms; 4,096: 357-545 ms. Score matrix 16 KB, 256 KB, 4 MB, 64 MB.
One new query against n stored keys and values: 11-16, 19-27, 37-52, 306-378 us."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="why", toc="Why attention", h2="Why look back directly?", body=f'''
  <p>Lesson 27 ended on a problem. An RNN, even an LSTM, passes information from step 1 to step 40 through a chain of 39 updates, and the learning signal fades along the chain: at a gap of 40 the LSTM was stuck. <a href="{G}attention">Attention</a> removes the chain. Every step may look straight at every other step, decide how relevant each one is, and take a weighted average of what it finds.</p>
  <p>Think of reading a long contract. You do not hold every clause in your head. When a sentence says “as defined in section 2”, you look back at section 2. Attention gives a network that ability: a soft, learnable look-up into everything it has seen.</p>'''))

S.append(dict(id="qkv", toc="Query, key, value", h2="Query, key, value: a soft look-up", body=f'''
  <p>Attention works like a look-up in a table, with three kinds of vectors, together called <a href="{G}query-key-value">query, key and value</a>:</p>
  <ul class="work">
   <li>Each stored item has a <b>key</b> (what it is about) and a <b>value</b> (what it holds).</li>
   <li>The <b>query</b> is what you are looking for.</li>
   <li>Score each key by its dot product with the query (Lesson 1: large when they point the same way), turn the scores into weights with softmax (Lesson 8), and return the weighted average of the values.</li>
  </ul>
  <p>A normal table returns exactly one row. Attention returns a blend, weighted by how well each key matches, and because every step is smooth, the network can learn what to ask for.</p>
  <h3>Worked example</h3>
  <ul class="work">
   <li>Keys k₁ = (1, 0), k₂ = (0, 1), k₃ = (1, 1). Values v₁ = (10, 0), v₂ = (0, 10), v₃ = (5, 5). Query q = (2, 0).</li>
   <li>Scores q · k: 2, 0, 2. The query matches k₁ and k₃ equally and k₂ not at all.</li>
   <li>Softmax: e² : e⁰ : e² gives weights <b>0.468, 0.063, 0.468</b>.</li>
   <li>Output: 0.468 × (10, 0) + 0.063 × (0, 10) + 0.468 × (5, 5) = <b>(7.02, 2.98)</b>, using the weights before rounding (the rounded ones give 2.97 for the second number).</li>
  </ul>
  {quizbox("q1")}'''))

S.append(dict(id="lab", toc="The attention lab", h2="Try it: point the query", body='''
  <p>Four stored items sit at the four compass directions; each holds one number as its value. Turn the query with the angle slider and make it longer or shorter with the second. The bars show the attention weights; the output is the weighted average of the four values.</p>
  <div class="ctl"><label for="atang">Query direction</label><input id="atang" type="range" min="0" max="359" step="1" value="20"><output id="atango">20°</output></div>
  <div class="ctl"><label for="atlen">Query length</label><input id="atlen" type="range" min="0" max="8" step="0.1" value="2"><output id="atleno">2.0</output></div>
  <svg id="at" class="fig2" viewBox="0 0 560 232" role="img" aria-label="Query arrow among four keys, with attention weights"></svg>
  <div class="res" id="atres" aria-live="polite"></div>
  <p>Length 0 gives every item the same weight, 0.25, whatever the direction: the output is the plain average, 25. A long query makes the weights sharp, close to a hard look-up of the nearest key. Between two keys the output blends their values smoothly, and that smoothness is what lets backpropagation tune the query. The query’s length is the sharpness dial, and the next section shows why it has to be kept under control.</p>'''))

S.append(dict(id="scale", toc="Scaling", h2="Why divide by √d", body=f'''
  <p>Real keys and queries have dozens or hundreds of numbers. The dot product adds one product per number, so its typical size grows with the width d: for random vectors the scores spread by about √d. Measured on 2,000 random queries against 8 keys:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>width d</th><th>spread of scores</th><th>largest weight, raw</th><th>largest weight, divided by √d</th></tr></thead><tbody>
   <tr><td>4</td><td>2.0</td><td>0.52</td><td>0.34</td></tr>
   <tr><td>64</td><td>8.0</td><td>0.88</td><td>0.36</td></tr>
   <tr><td>512</td><td>22.7</td><td>0.96</td><td>0.37</td></tr>
  </tbody></table></div>
  <p>Without scaling, wide vectors give huge scores, softmax puts almost all the weight on one key, and its slopes become almost zero: the network cannot learn to look elsewhere. Dividing every score by √d keeps them at the same size whatever the width. This is <a href="{G}scaled-dot-product-attention">scaled dot-product attention</a>, the form used in every transformer: softmax(q · k ÷ √d).</p>
  {quizbox("q2")}'''))

STEP = stepper_html("selfsteps", "Worked example: causal self-attention on three steps",
    "Three steps x₁ = (1, 0), x₂ = (0, 1), x₃ = (1, 1), used as their own queries, keys and values. Press Play, or use Back and Next.",
    "Step-through of causal self-attention: scores, mask, softmax and weighted values", "0 0 440 230")
S.append(dict(id="self", toc="Self-attention", h2="Self-attention: every step asks every step", body=f'''
  <p>In <a href="{G}self-attention">self-attention</a> the queries, keys and values all come from the same sequence. Each step’s vector x is multiplied by three learned matrices: q = W<sub>Q</sub> x, k = W<sub>K</sub> x, v = W<sub>V</sub> x. Stack all the steps as rows of matrices Q, K and V, and the whole layer is three matrix products and a softmax:</p>
  <p class="eqn">Attention(Q, K, V) = softmax(Q Kᵀ ÷ √d) V</p>
  <p>For text generation a step must not peek at words that come after it, so a <a href="{G}causal-mask">causal mask</a> sets the scores for future steps to minus infinity before the softmax, which makes their weights exactly 0.</p>
  {STEP}
  <p>Step 3 has the most to compare against, and its own vector (1, 1) matches itself best, so it keeps 0.503 of its own value; the scores here are divided by √2, as in the formula. In a trained network W<sub>Q</sub>, W<sub>K</sub> and W<sub>V</sub> learn what each step should ask for and offer; here they are left as the identity to keep the numbers small.</p>'''))

S.append(dict(id="heads", toc="Many heads", h2="Many heads look for different things", body=f'''
  <p>One attention layer gives each step one blend. But a word may need several: its subject, the verb it belongs to, the last number mentioned. <a href="{G}multi-head-attention">Multi-head attention</a> runs several attention layers side by side, each with its own smaller W<sub>Q</sub>, W<sub>K</sub> and W<sub>V</sub>, joins their outputs and mixes them with one more matrix W<sub>O</sub>.</p>
  <h3>Worked example: sizes</h3>
  <ul class="work">
   <li>Width 64, 4 heads: each head works in 64 ÷ 4 = 16 numbers.</li>
   <li>W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub> and W<sub>O</sub> are each 64 × 64 in total, plus biases: 4 × 64 × 64 + 4 × 64 = <b>16,640</b> parameters.</li>
   <li>The count is the same for 1, 4 or 8 heads; more heads only split the width more finely.</li>
  </ul>
  <p>Notice what is missing: nothing in attention knows the order of the steps. Shuffle the inputs and the outputs shuffle with them. So position has to be added to each input, as a learned or fixed position vector; Lesson 31 covers the options.</p>
  {quizbox("q3")}'''))

S.append(dict(id="memory", toc="The memory test again", h2="The memory test, solved in one look", body='''
  <p>Back to the test that stopped the LSTM: say which digit came first, after a gap of noise. With attention the route is direct. Give each step a key that says where it is, and let the last step ask for position 1 with a query of length β. The weight on step 1 is then e<sup>β</sup> ÷ (e<sup>β</sup> + gap − 1): the only thing that dilutes it is the number of other steps.</p>
  <ul class="work">
   <li>Gap 40, β = 10: e¹⁰ = 22,026, so the weight is 22,026 ÷ (22,026 + 39) = <b>0.998</b>.</li>
   <li>Gap 400, β = 10: 22,026 ÷ (22,026 + 399) = <b>0.982</b>. With β = 20 it rounds to 1.000.</li>
  </ul>
  <p>That route was set by hand, in the notebook, to show it exists. Does training find it? On the course machine, one trained attention layer (width 32, learned positions, the same data and optimiser as Lesson 27) was at 100% on the test sequences by the first check, after 250 steps, for gaps of 10, 40 and 100, and by 500 steps for a gap of 400.</p>
  <p>It put an average weight of 1.000 on step 1. Where the LSTM needed thousands of steps for a gap of 20 and failed at 40, attention found the direct route almost at once.</p>'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the price is n²", body='''
  <div class="note edge">
  <p><b>Measured</b> with NumPy in float32 on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores), six separate runs, width 64; the machine is shared, so times spread:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>steps n</th><th>full self-attention</th><th>score matrix</th><th>one new query against n stored steps</th></tr></thead><tbody>
   <tr><td>64</td><td>0.06 to 0.09 ms</td><td>16 KB</td><td>11 to 16 µs</td></tr>
   <tr><td>256</td><td>0.70 to 1.15 ms</td><td>256 KB</td><td>19 to 27 µs</td></tr>
   <tr><td>1,024</td><td>16 to 21 ms</td><td>4 MB</td><td>37 to 52 µs</td></tr>
   <tr><td>4,096</td><td>357 to 545 ms</td><td>64 MB</td><td>306 to 378 µs</td></tr>
  </tbody></table></div>
  <p>Every step compares with every step, so four times the length is sixteen times the arithmetic and the memory. Measured, going from 1,024 to 4,096 steps took 17 to 34 times as long: at least the sixteen-fold arithmetic, and more when the shared machine was busy moving the 64 MB score matrix through memory.</p>
  <p>An RNN’s memory stayed at 64 numbers however long the stream; attention must keep every step it may look back at. When text is generated one step at a time, only the new step’s query is needed against the stored keys and values: one row of scores, so the arithmetic grows only in proportion to n.</p>
  <p>Measured, one query took 11 to 16 µs at 64 steps and 37 to 52 µs at 1,024, where fixed overhead outweighs the arithmetic, then 306 to 378 µs at 4,096, about 8 times as long for 4 times the length.</p>
  <p>The likely reason is memory, not arithmetic: at 4,096 steps the stored keys and values take 2 MB, the size of this machine’s cache for each core, so they start coming from slower memory. Storing those keys and values is the KV cache of Lesson 35, and its size is what limits long contexts on small devices. Run the notebook’s timing cell on your own machine.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where attention works", body='''
  <div class="ex">
   <div><h3>Language models</h3><p>Most language models are built around self-attention, and many of the newest open ones mix it with cheaper layers that keep a running summary (Lesson 31).</p></div>
   <div><h3>Translation</h3><p>Attention was first used to let a translator look back at the right source word while writing each target word.</p></div>
   <div><h3>Speech and vision</h3><p>Open speech recognisers such as Whisper attend over audio frames; vision transformers attend over image patches (Lessons 29 and 36).</p></div>
   <div><h3>Retrieval</h3><p>Scoring documents against a question by dot product, then blending the best, is attention at the scale of a library (Stage 9).</p></div>
  </div>'''))

S.append(dict(id="kinds", toc="Other attention", num=False, fold=True, h2="Cross-attention and cheaper attention", body='''
  <p>In cross-attention the queries come from one sequence and the keys and values from another: a translator’s output words query the source sentence, or a captioner’s words query image patches.</p>
  <p>To tame the n² cost, many variants exist: attention only within a sliding window of nearby steps, a few global steps that see everything, and methods that compute exactly the same result in small tiles so the full score matrix is never stored (FlashAttention). The last one changes memory and speed, not the answer.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · why look back directly, and query, key, value by hand", ["why", "qkv"]),
         ("Get a feel", "Sections 3–4 · the attention lab, and why scores are divided by √d", ["lab", "scale"]),
         ("Build it", "Sections 5–8 · self-attention and masks, heads, the memory test, the edge corner", ["self", "heads", "memory", "edge"]),
         ("Use it and prove it", "Section 9, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Query (1, 0); keys (1, 0) and (0, 1). Before softmax, what are the scores?", ["1 and 0", "0 and 1", "0.5 and 0.5", "1 and 1"], 0, "Dot products with the query.",
   [None, "That swaps them.", "Those are weights for equal scores.", "The second key is at right angles."]],
  ["What does attention return?", ["The best-matching key alone", "A weighted average of the values", "The query itself, unchanged", "The largest of the values"], 1, "A soft look-up: the values averaged with weights from softmax of the query–key scores.",
   ["Keys decide the weights; values are returned.", None, "The query only asks.", "It blends all values."]],
 ],
 "q2": [
  ["Why are attention scores divided by √d?", ["To save memory in the layer", "So softmax stays learnable", "To make every score positive", "Because softmax only takes 0 to 1"], 1, "Dot products of wide vectors grow like √d, which makes softmax too sharp to learn; scaling keeps the weights trainable at any width.",
   ["Memory is unchanged.", None, "Scores can still be negative.", "Softmax works on any numbers; it just saturates."]],
  ["With width 512 and no scaling, the largest of 8 weights averaged 0.96. What does that mean for learning?", ["It learns faster than before", "Its slopes become tiny", "Nothing: learning is the same", "It overfits the training data"], 1, "Softmax is nearly one-hot, so its slopes are tiny and the network struggles to change where it looks.",
   ["The reverse.", None, "It matters a lot.", "It is about slopes, not data."]],
 ],
 "q3": [
  ["What does a causal mask do?", ["Hides the first step from the rest", "Blocks looking at later steps", "Removes the padding at the end", "Doubles the scores of nearby steps"], 1, "It sets the scores for later steps to minus infinity, so a step cannot look at the future: needed when generating one step at a time.",
   ["It hides the future, not the past.", None, "That is a padding mask.", "It blocks, it does not scale."]],
  ["A width-64 layer has 4 heads. How many numbers does each head work in?", ["64", "16", "4", "256"], 1, "64 ÷ 4.",
   ["That is the whole width.", None, "That is the number of heads.", "That is 64 × 4."]],
 ],
 "final": [
  ["What problem of RNNs does attention remove?", ["They need training", "The long chain of steps", "They are too small", "They need labels"], 1, "Information must pass through a long chain of steps, so the learning signal fades; attention connects any two steps directly.",
   ["Attention trains too.", None, "Size was not the issue.", "Both need labels for this task."]],
  ["Weights 0.468, 0.063, 0.468 on values 10, 0 and 5 (first numbers). What is the first number of the output?", ["5.00", "7.02", "10.0", "15.0"], 1, "0.468 × 10 + 0.063 × 0 + 0.468 × 5.",
   ["That is one value.", None, "That ignores the other weights.", "That adds the values."]],
  ["In self-attention, where do the queries, keys and values come from?", ["Three different training datasets", "The same sequence, via W_Q, W_K, W_V", "Only the last step of the input sequence", "Random vectors, fixed at the very start"], 1, "Each step of the same sequence is multiplied by learned matrices W_Q, W_K and W_V: every step asks and is asked.",
   ["One sequence.", None, "Every step makes all three.", "They are learned from the input."]],
  ["What happens to attention’s outputs if the input steps are shuffled?", ["They stay exactly the same", "They shuffle the same way", "They become random numbers", "It refuses to run at all"], 1, "Each output moves with its input: attention alone does not know order, so positions must be added.",
   ["Each output moves with its input.", None, "They are the same numbers, reordered.", "It runs fine."]],
  ["One query of length β asks for step 1 among 400 steps. With β = 10, what weight lands on step 1?", ["0.25", "0.5", "0.982", "1 exactly"], 2, "e¹⁰ ÷ (e¹⁰ + 399).",
   ["That would be with 4 steps and β = 0.", "That is far too low.", None, "Softmax never gives exactly 1."]],
  ["On the course machine, how quickly did one trained attention layer solve the memory test at a gap of 40?", ["It never solved it in 8,000 steps", "By the first check, 250 steps", "Only after about 8,000 steps", "Only once an LSTM was added"], 1, "The LSTM was still stuck near 20% after 8,000.",
   ["It solved it.", None, "That is how long the LSTM tried.", "It used attention alone."]],
  ["Sequence length goes from 1,024 to 4,096. Roughly how much more work is full self-attention?", ["4 times", "16 times", "2 times", "The same"], 1, "n² grows sixteenfold; measured 16 to 21 ms against 357 to 545 ms.",
   ["That would be linear.", None, "It is quadratic.", "It grows a lot."]],
  ["When generating text one step at a time, what does each new step need?", ["The full n × n score matrix", "Its query, the stored keys and values", "Nothing from the earlier steps", "A new model for every step"], 1, "Only its own query against the stored keys and values: that cost grows only in proportion to n, the KV cache idea.",
   ["Earlier rows do not change.", None, "It still attends to the past.", "The same model is used."]],
 ],
}

SELF = r'''
const X=[[1,0],[0,1],[1,1]],S=[[0.707,0,0.707],[0,0.707,0.707],[0.707,0.707,1.414]],W=[[1,0,0],[0.330,0.670,0],[0.248,0.248,0.503]],O=[[1,0],[0.330,0.670],[0.752,0.752]];
function mat(ox,oy,M,t,fmt,hl){let h=`<text x="${ox}" y="${oy-8}" style="font:700 12px var(--f-body);fill:var(--ink)">${t}</text>`;
 M.forEach((r,i)=>r.forEach((v,j)=>{const c=(hl&&hl(i,j));h+=`<rect x="${ox+j*46}" y="${oy+i*30}" width="44" height="28" rx="4" style="fill:${c==='mask'?'var(--bg3)':c?'var(--hot-soft)':'var(--bg2)'};stroke:${c&&c!=='mask'?'var(--hot)':'var(--line)'}"/><text x="${ox+j*46+22}" y="${oy+i*30+18}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:${c==='mask'?'var(--mute)':'var(--ink)'}">${fmt(v,i,j)}</text>`}));return h}
function draw(st){let h='';h+=mat(10,40,X,'X (= Q = K = V)',v=>v);
 if(st>=1)h+=mat(120,40,S,st>=2?'scores, masked':'scores Q Kᵀ ÷ √2',(v,i,j)=>st>=2&&j>i?'−∞':v,(i,j)=>st>=2&&j>i?'mask':false);
 if(st>=3)h+=mat(280,40,W,'weights (softmax per row)',v=>v.toFixed(3),(i,j)=>st===3&&j<=i);
 if(st>=4)h+=mat(120,160,O,'output = weights × V',v=>v.toFixed(3),(i,j)=>st===4);
 return h}
const SS=[['The input','Three steps of two numbers. W_Q, W_K, W_V are the identity here, so Q = K = V = X.','X: 3 × 2'],
 ['Scores','Each row is one step’s query dotted with every key, divided by √d = √2.','Q Kᵀ ÷ √2: 3 × 3; step 3 scores 0.707, 0.707, 1.414'],
 ['Causal mask','Step 1 may see only step 1; step 2 steps 1 and 2.','future scores set to −∞'],
 ['Softmax, row by row','e^−∞ = 0, so masked weights vanish; each row adds to 1.','step 2: 0.330, 0.670 · step 3: 0.248, 0.248, <mark>0.503</mark>'],
 ['Weighted values','Each output row is its weights times the value rows.','step 3: 0.248 (1,0) + 0.248 (0,1) + 0.503 (1,1) = <mark>(0.752, 0.752)</mark>']];
AM.stepper('selfsteps',{steps:SS,draw});
'''

LAB = r'''
const $=id=>document.getElementById(id);
const KEYS=[{n:'east',a:0,v:10},{n:'north',a:90,v:20},{n:'west',a:180,v:30},{n:'south',a:270,v:40}];
function weights(ang,len){const q=[len*Math.cos(ang*Math.PI/180),len*Math.sin(ang*Math.PI/180)];const s=KEYS.map(k=>q[0]*Math.cos(k.a*Math.PI/180)+q[1]*Math.sin(k.a*Math.PI/180));const m=Math.max(...s);const e=s.map(x=>Math.exp(x-m));const z=e.reduce((a,b)=>a+b,0);return {s,w:e.map(x=>x/z)}}
function draw(){const ang=+$('atang').value,len=+$('atlen').value;$('atango').textContent=ang+'°';$('atleno').textContent=len.toFixed(1);
 const {s,w}=weights(ang,len),out=w.reduce((a,x,i)=>a+x*KEYS[i].v,0);const cx=135,cy=116,R=70,L=len/8*R*1.15;let h='';
 h+=`<circle cx="${cx}" cy="${cy}" r="${R}" style="fill:none;stroke:var(--line)"/>`;
 KEYS.forEach((k,i)=>{const x=cx+R*Math.cos(k.a*Math.PI/180),y=cy-R*Math.sin(k.a*Math.PI/180);h+=`<circle cx="${x}" cy="${y}" r="${5+16*w[i]}" style="fill:var(--acc);fill-opacity:${(0.25+0.75*w[i]).toFixed(2)}"/><text x="${x+(k.a===180?8:k.a===0?-8:0)}" y="${y+(k.a===270?32:-26)}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">${k.n} (${k.v})</text>`});
 h+=`<line x1="${cx}" y1="${cy}" x2="${(cx+L*Math.cos(ang*Math.PI/180)).toFixed(1)}" y2="${(cy-L*Math.sin(ang*Math.PI/180)).toFixed(1)}" style="stroke:var(--hot);stroke-width:3.5"/><circle cx="${cx}" cy="${cy}" r="3.5" style="fill:var(--hot)"/>`;
 const bx=285;h+=`<text x="${bx}" y="22" style="font:700 12px var(--f-body);fill:var(--ink)">attention weights</text>`;
 KEYS.forEach((k,i)=>{const y=36+i*36;h+=`<text x="${bx}" y="${y+16}" style="font:500 12px var(--f-body);fill:var(--mute)">${k.n}</text><rect x="${bx+48}" y="${y+3}" width="${(200*w[i]).toFixed(1)}" height="18" rx="3" style="fill:var(--acc)"/><text x="${bx+56+200*w[i]}" y="${y+16}" style="font:600 12px var(--f-mono);fill:var(--ink)">${w[i].toFixed(3)}</text>`});
 $('at').innerHTML=h;
 $('atres').innerHTML=`<div><span>Scores q · k (east, north, west, south)</span><b class="num">${s.map(x=>x.toFixed(2).replace('-','−')).join(', ')}</b></div><div><span>Output: weighted average of 10, 20, 30, 40</span><b class="num">${out.toFixed(2)}</b></div>`}
['atang','atlen'].forEach(id=>$(id).oninput=draw);draw();
'''

LESSON = dict(
    num=28, slug="28-attention", stage=5, stage_name="Vision, sequences and speech", concept="attention",
    title="Attention from scratch", short="Attention from scratch",
    lede="Let every step look straight back at every other step. You will compute attention by hand as a soft look-up with queries, keys and values, steer a query in a lab, see why scores are divided by √d, build causal self-attention and many heads in NumPy, solve the memory test that stopped the LSTM, and measure what the n² cost means on a small machine.",
    minutes=50, needs="needs Lessons 1, 2 and 27",
    sections=S, route=ROUTE, quiz=QUIZ, js=[SELF, LAB],
    notebook="lesson-28-attention.ipynb",
    nb_intro="Now type it yourself, in plain NumPy. The notebook computes the worked example, measures why scaling matters, builds causal self-attention and a multi-head layer, solves the memory test with a hand-built query, trains one attention layer on it if PyTorch is present, and times attention as the sequence grows.",
    keyterms=[("attention", "attention"), ("query-key-value", "query, key, value"), ("scaled-dot-product-attention", "scaled dot-product attention"), ("self-attention", "self-attention"), ("causal-mask", "causal mask"), ("multi-head-attention", "multi-head attention")],
    prev=("Lesson 27 · RNNs and LSTMs", "Networks with memory.", "../27-rnn-lstm/"),
    next=("Lesson 29 · Speech recognition offline", "From sound to words.", "../29-speech-recognition/"),
    next_text="Next, Lesson 29: speech. Turn sound waves into spectrograms, read spoken digits with a small network, and see how open offline recognisers turn audio into text.",
    read='<a href="../../sources/#src-raschka">Raschka, Build a Large Language Model (From Scratch)</a>, chapter 3, Coding attention mechanisms (simple self-attention, trainable weights, causal attention, multi-head attention). Read it after the lesson.',
)

CHEAT = dict(
    lede="Queries, keys and values, scaled dot-product attention, self-attention with a causal mask, many heads, the memory test, and the n² cost. Prints on one sheet.",
    key_aria="attention equals softmax of Q times K transposed divided by the square root of d, times V",
    key=[(None, "Attention(Q, K, V)", "Output", "one blend per query"), ("=", "softmax(Q Kᵀ ÷ √d) V", "Scores → weights → values", "mask future steps with −∞")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#attention">Attention</a> is a soft look-up: score every key against the query by dot product, softmax the scores, and blend the values. In <a href="../../../glossary/#self-attention">self-attention</a> every step makes a query, a key and a value, so any two steps connect directly.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>Scores q · k</td><td class="eq">2, 0, 2</td></tr><tr><td>Weights</td><td class="eq">0.468, 0.063, 0.468</td></tr><tr><td>Output</td><td class="eq">(7.02, 2.98)</td></tr><tr><td>Causal, step 3</td><td class="eq">0.248, 0.248, 0.503</td></tr><tr><td>Width 64, any heads</td><td class="eq">16,640 parameters</td></tr></table>'),
     dict(h="Why √d", body='<table><tr><td>Score spread</td><td class="eq">≈ √d: 2, 8, 22.7</td></tr><tr><td>Top weight, raw</td><td class="eq">0.52 → 0.96</td></tr><tr><td>Top weight, scaled</td><td class="eq">≈ 0.35 at any d</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, NumPy float32: n = 1,024 in 16 to 21 ms, n = 4,096 in 357 to 545 ms.</li><li>Score matrix n² × 4 bytes: 64 MB at 4,096.</li><li>One new query: 11 µs to 0.3 ms.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Attention has no sense of order: add positions.</li><li>Mask the future when generating.</li><li>Memory grows with every step kept.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def attention(Q, K, V, causal=False):\n    S = Q @ K.T / np.sqrt(Q.shape[1])               # scores\n    if causal: S = S + np.triu(np.full(S.shape, -np.inf), 1)\n    W = np.exp(S - S.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)\n    return W @ V                                     # weighted values</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It uses only NumPy and matplotlib, so it runs in the browser lab too; one optional cell trains with PyTorch and skips itself where PyTorch is missing. "
          "It follows the lesson: the soft look-up, scaling, self-attention and masks, heads, the memory test, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Query, key, value: the worked example"),
 ("code", "def softmax(z, axis=-1):\n    z = z - z.max(axis=axis, keepdims=True); e = np.exp(z)\n    return e / e.sum(axis=axis, keepdims=True)\n\nK = np.array([[1, 0], [0, 1], [1, 1]], float); V = np.array([[10, 0], [0, 10], [5, 5]], float); q = np.array([2, 0], float)\nscores = K @ q; w = softmax(scores)\nprint(\"scores\", scores, \"| weights\", w.round(3), \"| output\", (w @ V).round(2))\nws = softmax(scores / np.sqrt(2))\nprint(\"divided by sqrt(2): scores\", (scores / np.sqrt(2)).round(3), \"| weights\", ws.round(3))"),
 ("md", "## 2. Why divide by √d"),
 ("code", "rng = np.random.default_rng(0)\nfor d in (4, 64, 512):\n    Q = rng.standard_normal((2000, d)); Kr = rng.standard_normal((2000, 8, d))\n    s = np.einsum(\"nd,nkd->nk\", Q, Kr)\n    print(f\"d = {d:>3}: score spread {s.std():5.1f} | largest of 8 weights, raw {softmax(s).max(1).mean():.2f}, scaled {softmax(s / np.sqrt(d)).max(1).mean():.2f}\")"),
 ("md", "## 3. Self-attention with a causal mask"),
 ("code", "def attention(Q, K, V, causal=False):\n    S = Q @ K.T / np.sqrt(Q.shape[1])\n    if causal: S = S + np.triu(np.full(S.shape, -np.inf), 1)\n    return softmax(S) @ V, softmax(S)\n\nX = np.array([[1, 0], [0, 1], [1, 1]], float)\nprint(\"scores X X^T:\\n\", X @ X.T)\nout, W = attention(X, X, X, causal=True)                     # scores divided by sqrt(2), as on the page\nprint(\"causal weights:\\n\", W.round(3)); print(\"outputs:\\n\", out.round(3))\nW0 = softmax(X @ X.T + np.triu(np.full((3, 3), -np.inf), 1))\nprint(\"without the sqrt(2), step 3 would keep:\", W0[2].round(3))"),
 ("md", "## 4. Many heads"),
 ("code", "def multi_head(X, WQ, WK, WV, WO, heads, causal=True):\n    n, d = X.shape; dh = d // heads\n    Q, K, Vv = X @ WQ, X @ WK, X @ WV\n    outs = [attention(Q[:, h * dh:(h + 1) * dh], K[:, h * dh:(h + 1) * dh], Vv[:, h * dh:(h + 1) * dh], causal)[0] for h in range(heads)]\n    return np.concatenate(outs, 1) @ WO\n\nd = 64; WQ, WK, WV, WO = (rng.standard_normal((d, d)) * 0.1 for _ in range(4))\nXs = rng.standard_normal((10, d))\nfor heads in (1, 4, 8):\n    print(f\"{heads} head(s): each works in {d // heads} numbers | output {multi_head(Xs, WQ, WK, WV, WO, heads).shape} | parameters with biases {4 * d * d + 4 * d:,}\")\nperm = rng.permutation(10)\nsame = np.allclose(attention(Xs[perm], Xs[perm], Xs[perm])[0], attention(Xs, Xs, Xs)[0][perm])\nprint(\"shuffling the steps just shuffles the outputs (no causal mask):\", same)"),
 ("md", "## 5. The memory test, with a hand-built query\n\nThe Lesson 27 test: the first step holds a digit 0–9, then noise symbols 10–19. Each step’s key says only where it is; its value is its symbol. The last step asks for position 1 with a query of length β."),
 ("code", "def make(n, gap, seed):\n    g = np.random.default_rng(seed); X = g.integers(10, 20, (n, gap)); y = g.integers(0, 10, n); X[:, 0] = y\n    return X, y\nfor gap in (40, 400):\n    X, y = make(2000, gap, 99)\n    keys = np.eye(gap)                          # a key per position\n    for beta in (5, 10, 20):\n        q = beta * keys[0]                      # ask for position 1\n        w = softmax(keys @ q)                   # the same weights for every sequence\n        vals = np.eye(20)[X]                    # each step's value: its symbol, one-hot\n        out = np.einsum(\"t,nts->ns\", w, vals)\n        acc = (out[:, :10].argmax(1) == y).mean()\n        print(f\"gap {gap}, beta {beta:>2}: weight on step 1 = {w[0]:.3f} (formula {np.exp(beta) / (np.exp(beta) + gap - 1):.3f}) | right on {acc:.0%} of 2,000\")"),
 ("md", "## 6. Optional: does training find the route?\n\nNeeds PyTorch, so in the browser lab this cell only says it skipped. In Colab or on your computer it trains one attention layer on gaps 10, 40, 100 and 400, about half a minute in all."),
 ("code", "try:\n    import torch, torch.nn as nn, torch.nn.functional as F\nexcept ImportError:\n    torch = None\n    print(\"Skipped: PyTorch is not available here.\")\nif torch is not None:\n    def tmake(n, gap, seed):\n        g = torch.Generator().manual_seed(seed); X = torch.randint(10, 20, (n, gap), generator=g); y = torch.randint(0, 10, (n,), generator=g); X[:, 0] = y\n        return X, y\n    class Att(nn.Module):\n        def __init__(self, maxlen, d=32):\n            super().__init__(); self.d = d\n            self.emb, self.pos = nn.Embedding(20, d), nn.Embedding(maxlen, d)\n            self.q, self.k, self.v, self.out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 10)\n        def forward(self, x):\n            h = self.emb(x) + self.pos(torch.arange(x.shape[1]))\n            w = torch.softmax(self.q(h[:, -1:]) @ self.k(h).transpose(1, 2) / self.d ** 0.5, -1)\n            return self.out((w @ self.v(h))[:, 0]), w[:, 0]\n    torch.set_num_threads(max(1, torch.get_num_threads()))\n    for gap in (10, 40, 100, 400):\n        torch.manual_seed(0); m = Att(gap); opt = torch.optim.Adam(m.parameters(), lr=1e-3)\n        Xte, yte = tmake(2000, gap, 99); hist = []\n        for it in range(1, 2001):\n            x, y = tmake(64, gap, 1000 + it - 1)\n            loss = F.cross_entropy(m(x)[0], y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()\n            if it % 250 == 0:\n                with torch.no_grad(): hist.append(round((m(Xte)[0].argmax(1) == yte).float().mean().item(), 3))\n        with torch.no_grad(): w1 = m(Xte)[1][:, 0].mean().item()\n        print(f\"gap {gap:>3}: accuracy every 250 steps {hist[:4]} ... | average weight on step 1 {w1:.3f}\")"),
 ("md", "## 7. Edge corner: the price of n²\n\nThe lesson’s numbers come from the course machine. These are yours; in the browser lab expect them to be slower, and its clock counts in steps of about 0.1 ms, so very short times show as 100 or 200 µs."),
 ("code", "import time, platform\ndef median_time(f, n):\n    for _ in range(3): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\nprint(\"machine:\", platform.machine(), \"| NumPy\", np.__version__)\nfor n in (64, 256, 1024, 4096):\n    Xn = rng.standard_normal((n, 64)).astype(np.float32)\n    full = median_time(lambda: attention(Xn, Xn, Xn), 20 if n < 4096 else 3)\n    one = median_time(lambda: attention(Xn[-1:], Xn, Xn), 100)\n    print(f\"n = {n:>4}: full self-attention {full * 1e3:8.2f} ms | score matrix {n * n * 4 / 2 ** 20:6.2f} MB | one new query {one * 1e6:7.1f} us\")"),
 ("md", "## Try changing this\n\n- In section 5, give the keys a little noise (`keys + 0.3 * rng.standard_normal(keys.shape)`). How large must β be now?\n- In section 3, turn the causal mask off. Which steps change?\n- In section 7, use float64 instead of float32. How much slower is it?"),
]

F = "../lessons/28-attention/"
TERMS = [
 dict(id="attention", name="Attention", also="attention mechanism", defn="A soft look-up: score each stored key against a query by dot product, turn the scores into weights with softmax, and return the weighted average of the stored values. It connects any two positions directly.",
      phys="A query (2, 0) splits its attention 0.468, 0.063, 0.468 over three keys and returns (7.02, 2.98).", first=(F + "#why", "Lesson 28 · 1 Why attention"), rel=["query-key-value", "self-attention", "softmax"]),
 dict(id="query-key-value", name="Query, key, value", also="Q, K, V", defn="The three roles in attention. The query says what is wanted, each key says what its item is about, each value holds what the item returns. In self-attention each step makes all three with learned matrices.",
      phys="Keys at the four compass points, values 10, 20, 30, 40: a query pointing north-east blends the north and east values.", first=(F + "#qkv", "Lesson 28 · 2 Query, key, value"), rel=["attention"]),
 dict(id="scaled-dot-product-attention", name="Scaled dot-product attention", also="softmax(QKᵀ/√d)V", defn="Attention with every score divided by √d, the square root of the key width, so scores keep the same size at any width and softmax does not saturate.",
      phys="At width 512 the largest of 8 weights averaged 0.96 unscaled and 0.37 scaled.", first=(F + "#scale", "Lesson 28 · 4 Scaling"), rel=["attention", "softmax"]),
 dict(id="self-attention", name="Self-attention", also="intra-attention", defn="Attention in which the queries, keys and values all come from the same sequence, so every step can look at every other step.",
      phys="softmax(Q Kᵀ ÷ √d) V: three matrix products and a softmax for the whole sequence.", first=(F + "#self", "Lesson 28 · 5 Self-attention"), rel=["attention", "causal-mask", "multi-head-attention"]),
 dict(id="causal-mask", name="Causal mask", also="look-ahead mask", defn="Setting the attention scores for later positions to minus infinity before the softmax, so each step can only attend to itself and earlier steps. Needed for generating sequences one step at a time.",
      phys="In the three-step example, step 2 gets weights 0.330, 0.670 and exactly 0 for step 3.", first=(F + "#self", "Lesson 28 · 5 Self-attention"), rel=["self-attention"]),
 dict(id="multi-head-attention", name="Multi-head attention", also="attention heads", defn="Several attention layers run side by side on slices of the width, each free to look for something different; their outputs are joined and mixed by one more matrix.",
      phys="Width 64 with 4 heads: each head works in 16 numbers; 16,640 parameters for any number of heads.", first=(F + "#heads", "Lesson 28 · 6 Many heads"), rel=["self-attention", "attention"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l28_yt.py"))
