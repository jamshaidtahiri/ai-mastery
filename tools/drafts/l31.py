"""Lesson 31 · The transformer block. NumPy for every worked number and the block itself, so the notebook runs in the browser lab;
one optional PyTorch cell trains the blocks and skips itself where PyTorch is missing.
Worked numbers (all recomputed in the notebook):
LayerNorm of (2, 4, 6, 8): mean 5, spread 2.236 -> (-1.342, -0.447, 0.447, 1.342). RMSNorm: rms 5.477 -> (0.365, 0.730, 1.095, 1.461).
SwiGLU: gate (2, -1), up (3, 4): silu 1.762, -0.269 -> (5.285, -1.076). QK-norm of (3, 4): rms 3.536 -> (0.849, 1.131).
RoPE, one pair, angle step 0.5: q = k = (1, 0) at positions 3 and 1 -> cos(1.0) = 0.540; at 10 and 8 -> 0.540 too. q (1, 2), k (3, 1): -1.506 at both.
2017 layer, d 512, d_ff 2048: attention 1,050,624 + feed-forward 2,099,712 + two norms 2,048 = 3,152,384.
Qwen3-0.6B config (see tools/models.json): per layer attention 6,291,456 (q 1024->2048, k and v 1024->1024, out 2048->1024),
SwiGLU 9,437,184 (3 x 1024 x 3072), norms 2,304; x 28 = 440,466,432; embedding 151,936 x 1024 = 155,582,464, shared with the output;
total 596,049,920 with the final norm. KV per token 2 x 28 x 8 x 128 x 2 bytes = 114,688 (112 KiB); with 16 KV heads 224 KiB; 32,768 tokens 3.5 GiB.
Experiments (course machine, PyTorch 2.16 CPU, 1 thread, 3 seeds): see EXPERIMENTS below; the table on the page is filled from it."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, models_table, your_turn

G = "../../glossary/#"
P31 = "../../papers/attention-is-all-you-need/"

# filled in from the runs in /home/user/s6 (see the docstring); edited by hand after checking the logs
EXP = dict(
    none="", sin="", learned="", modern="", gqa="", deep2017="", deepmodern="",
)

S = []
S.append(dict(id="why", toc="From layer to block", h2="From one attention layer to a model", body=f'''
  <p>Lesson 28 built one attention layer: every step looks at every other step and takes a weighted blend. That is only half of what a language model does at each layer. The <a href="{G}transformer-block">transformer block</a> pairs it with a second half and two pieces of plumbing, then the same block is stacked many times.</p>
  <ul>
   <li><b>Attention</b> lets the positions talk to each other: “which earlier words matter for this one?”</li>
   <li>A <b>feed-forward network</b> then works on each position alone: the small MLP of Lesson 19, run once per position with the same weights.</li>
   <li>A <b>residual connection</b> around each half adds its output back onto its input, so each half only has to add a correction.</li>
   <li><b>Normalisation</b> keeps the numbers at a steady size, block after block.</li>
  </ul>
  <p>Think of an office: a short meeting where everyone hears everyone (attention), then each person goes back to their desk and thinks alone (feed-forward), and each keeps their notes from before the meeting and only adds to them (residual). A model is that day repeated 12, 28 or 60 times.</p>
'''))

S.append(dict(id="plumbing", toc="Residuals and norms", h2="The plumbing: residual connections and normalisation", body=f'''
  <p>A <a href="{G}residual-connection">residual connection</a> computes x + f(x) instead of f(x). If a layer has nothing useful to add, it can learn to output near zero and the signal passes through unchanged. The learning signal also flows back along that plain addition, which is why stacks of dozens of blocks still train: the same reason the LSTM’s added memory survived in Lesson 27.</p>
  <p>Normalisation rescales each position’s vector before or after a sub-layer. Two kinds matter here.</p>
  <h3>Worked example: two ways to normalise (2, 4, 6, 8)</h3>
  <ul>
   <li><a href="{G}layer-norm">LayerNorm</a> subtracts the mean, 5, and divides by the spread, √5 = 2.236: (−1.342, −0.447, 0.447, 1.342). Then a learned scale and shift are applied.</li>
   <li><a href="{G}rmsnorm">RMSNorm</a> skips the mean. It divides by the root mean square, √((4 + 16 + 36 + 64) ÷ 4) = √30 = 5.477: (0.365, 0.730, 1.095, 1.461). Then a learned scale only.</li>
  </ul>
  <p>Both give every position a vector of about the same size. RMSNorm does less arithmetic and has half the parameters, and models trained with it do as well in practice, which is why most open models now use it.</p>
  {quizbox("q1")}
'''))

STEP = stepper_html("blocksteps", "Worked example: one position through the 2017 block",
    "The paper’s base size: width 512, 8 heads, feed-forward 2,048. Press Play, or use Back and Next.",
    "Step-through of a 2017 transformer block: embedding plus position, attention, add and norm, feed-forward, add and norm", "0 0 440 300")
S.append(dict(id="block", toc="The 2017 block", h2="The 2017 block, step by step", body=f'''
  <p>The block in <a href="{P31}">Attention Is All You Need</a> (2017) puts the norm after each addition, so it is called post-norm: x = Norm(x + Attention(x)), then x = Norm(x + FFN(x)). Its feed-forward network widens each position to four times the width, applies ReLU, and narrows it back.</p>
  {STEP}
  <h3>Worked example: how many weights in one block?</h3>
  <ul>
   <li>Attention: four 512 × 512 matrices (W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub>, W<sub>O</sub>) plus biases: 4 × 512 × 512 + 4 × 512 = 1,050,624.</li>
   <li>Feed-forward: 512 × 2,048 and 2,048 × 512 plus biases: 2,099,712.</li>
   <li>Two LayerNorms of 512 scales and 512 shifts: 2,048. In all 3,152,384, and two thirds of it is the feed-forward half.</li>
  </ul>
  <p>The paper’s full translation model has six of these on the reading side and six slightly larger ones on the writing side, about 65 million parameters in all. The <a href="{P31}">paper walk-through</a> goes through it section by section.</p>
'''))

S.append(dict(id="positions", toc="Positions", h2="Where am I? Telling the model the order", body=f'''
  <p>Lesson 28 showed that attention ignores order: shuffle the inputs and the outputs shuffle with them. For language that is fatal, since “dog bites man” is not “man bites dog”. Something has to tell each position where it is.</p>
  <p>To see how much it matters, the notebook trains small two-block models to reverse a list of 12 digits. They read the 12 digits and a separator, then must write them backwards. Each needs to know where it is to know which digit comes next. Measured on 2,000 test lists, after 1,500 training steps:</p>
  @@POS_TABLE@@
  <p>The 2017 paper added a <a href="{G}positional-encoding">positional encoding</a> to each input: a fixed pattern of sines and cosines at many speeds, so each position gets its own signature. A learned table of position vectors did about as well, both in the paper and here. Both have a limit: they name absolute positions, and a model never trained on position 5,000 has no signature for it.</p>
'''))

S.append(dict(id="rope", toc="RoPE lab", h2="Try it: rotary positions (RoPE)", body=f'''
  <p>Today’s open models mostly use <a href="{G}rope">rotary position embedding</a>, RoPE. It adds nothing to the input. Instead it turns each pair of numbers in every query and key by an angle that grows with the position. A query at position m is turned by m × θ, a key at position n by n × θ. Their dot product then depends only on the gap m − n, because turning both by the same extra angle leaves the angle between them alone.</p>
  <div class="ctl"><label for="rm">Query position m</label><input type="range" id="rm" min="0" max="20" step="1" value="3"><output id="rmo" class="num">3</output></div>
  <div class="ctl"><label for="rn">Key position n</label><input type="range" id="rn" min="0" max="20" step="1" value="1"><output id="rno" class="num">1</output></div>
  <div class="ctl"><label for="rt">Angle step θ</label><input type="range" id="rt" min="0.1" max="1.5" step="0.1" value="0.5"><output id="rto" class="num">0.5</output></div>
  <p class="btns"><button type="button" class="am-btn" id="rshift">Move both 5 places later</button></p>
  <svg class="fig2" id="ropefig" viewBox="0 0 560 250" role="img" aria-label="A query and a key turned by their positions, with their dot product"></svg>
  <div class="res" id="roperes" aria-live="polite"></div>
  <ol class="try">
   <li>Press <i>Move both 5 places later</i> a few times. The arrows turn, the dot product stays put.</li>
   <li>Keep n fixed and slide m away from it. The score swings as the gap grows: near words and far words look different.</li>
   <li>Set θ to 0.1 and then 1.5. A small step changes slowly with distance, a large one quickly. Real models use many pairs with steps from fast to very slow, so both near and far gaps can be told apart.</li>
  </ol>
  <h3>Worked example: same gap, same score</h3>
  <ul>
   <li>One pair, θ = 0.5, query (1, 2) and key (3, 1).</li>
   <li>At positions 3 and 1 the query turns by 1.5 radians and the key by 0.5. Their dot product is −1.506.</li>
   <li>At positions 10 and 8 they turn by 5.0 and 4.0. The dot product is −1.506 again: only the gap of 2 counts.</li>
  </ul>
  {quizbox("q2")}
'''))

S.append(dict(id="now", toc="Then and now", h2="Then and now: the block in today’s open models", body=f'''
  <p>The idea of the block has hardly changed since 2017, but almost every part has been swapped for a better one. A learner who knows only the 2017 block cannot read the settings of a model they will run in Lesson 35, so here is each swap, with its reason and one number.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>part</th><th>2017</th><th>today</th><th>why</th></tr></thead><tbody>
   <tr><td>norm</td><td>LayerNorm after each addition</td><td>RMSNorm before each sub-layer (pre-norm)</td><td>a clean residual path from input to output, so deep stacks train without careful warm-up</td></tr>
   <tr><td>positions</td><td>sines added to the input</td><td>RoPE inside attention</td><td>scores depend on the gap between words, and longer texts can be handled by stretching the angles</td></tr>
   <tr><td>feed-forward</td><td>ReLU, width 4d</td><td><a href="{G}swiglu">SwiGLU</a>, three matrices</td><td>a learned gate decides how much of each hidden number to pass; it trains a little better for the same size</td></tr>
   <tr><td>heads</td><td>a key and value for every head</td><td><a href="{G}grouped-query-attention">grouped-query attention</a> (GQA)</td><td>several query heads share one key and value head, which shrinks the memory kept while writing</td></tr>
   <tr><td>scores</td><td>divided by √d</td><td>also QK-norm</td><td>an RMSNorm on each query and key keeps scores from growing too large in big models</td></tr>
   <tr><td>size</td><td>every weight used for every word</td><td>often <a href="{G}mixture-of-experts">mixture of experts</a> (MoE)</td><td>many feed-forward “experts”, a router picks a few per word: more knowledge for the same work per word</td></tr>
  </tbody></table></div>
  <h3>One number for each swap</h3>
  <ul>
   <li><b>SwiGLU:</b> gate values (2, −1) pass through SiLU, z × sigmoid(z), to (1.762, −0.269), then multiply the second set (3, 4): (5.285, −1.076). Three matrices of width 8d ÷ 3 cost the same as two of width 4d: at d = 1,024, about 2,731.</li>
   <li><b>GQA:</b> Qwen3-0.6B has 16 query heads but 8 key-value heads. While writing it keeps 112 KiB of keys and values per word instead of 224 KiB.</li>
   <li><b>QK-norm:</b> a query (3, 4) becomes (0.849, 1.131), whatever its size was, before RoPE turns it.</li>
   <li><b>MoE:</b> Qwen3-Next-80B-A3B holds about 80 billion parameters but uses about 3 billion for each word, which is what “A3B” means.</li>
  </ul>
  <p>On the reversal task, the modern block (pre-norm RMSNorm, RoPE, QK-norm, SwiGLU) learned as follows, with the same width and training: @@MODERN@@</p>
  {quizbox("q3")}
'''))

S.append(dict(id="config", toc="Reading a config", h2="Reading a real model’s settings: Qwen3-0.6B", body=f'''
  <p>Every open model ships a small settings file. With this lesson you can turn it into a picture of the model and a count of its weights. Qwen3-0.6B, a plain modern transformer under the Apache 2.0 licence, gives width 1,024, 28 blocks, 16 query heads and 8 key-value heads of 128 numbers each, a SwiGLU width of 3,072, a vocabulary of 151,936 tokens, RMSNorm, RoPE and QK-norm.</p>
  <h3>Worked example: counting its weights</h3>
  <ul>
   <li>Attention: queries 1,024 → 16 × 128 = 2,048 numbers, keys and values 1,024 → 8 × 128 = 1,024 each, output 2,048 → 1,024: 6,291,456 weights, with no biases.</li>
   <li>SwiGLU: three 1,024 × 3,072 matrices, 9,437,184. With the norms, 15,730,944 a block, and 28 blocks make 440 million.</li>
   <li>The token table: 151,936 × 1,024 = 156 million, used again for the output. Total: 596 million, the “0.6B” of its name.</li>
  </ul>
  <p>Notice that this small model spends a quarter of its weights on the vocabulary. The model table for this stage, with sizes on disk and the date each was checked, is in the edge corner below.</p>
'''))

S.append(dict(id="hybrid", toc="Hybrid models", h2="Not attention in every layer any more", body='''
  <p>Many of the newest open models keep full attention in only some layers. The rest keep a fixed-size running state, updated word by word, in layers called Gated DeltaNet or Mamba-2. Qwen3.5-0.8B, for example, has 24 layers in six groups: three running-state layers, then one attention layer.</p>
  <p>That running state is the RNN idea of Lesson 27 coming back, with the same trade. It costs the same memory however long the text, but a fixed-size state cannot keep every word, so a few attention layers stay to look back exactly. For a small machine it matters a lot: only the attention layers keep a growing store of keys and values, so here a quarter of the layers instead of all of them. Lesson 35 measures what that means for memory.</p>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: what a block costs on a small machine", body='''
  <div class="edge">
  <p>@@EDGE@@</p>
  @@MODELS@@
  </div>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where the transformer block works", body='''
  <div class="cards">
   <div><h3>Every chat model</h3><p>Open models from 0.6 billion to hundreds of billions of parameters are stacks of this block, read off a settings file like the one above.</p></div>
   <div><h3>Reading and searching</h3><p>Encoder-only stacks such as BERT read a whole text at once; their output vectors power search and classification (Stage 9).</p></div>
   <div><h3>Speech</h3><p>Whisper, an open recogniser, is an encoder-decoder stack: an encoder over audio frames, a decoder writing text.</p></div>
   <div><h3>Pictures</h3><p>Vision transformers cut a picture into patches and feed them to the same block (Lesson 36).</p></div>
  </div>
'''))

S.append(dict(id="shapes", toc="Three shapes", num=False, fold=True, h2="Encoder, decoder, or both", body='''
  <p>The 2017 model has two stacks: an encoder that reads the whole input with no mask, and a decoder that writes with a causal mask and, in each block, an extra cross-attention layer that looks at the encoder’s output. Later models kept one half. Encoder-only models (BERT and its descendants) read and are used for search and labelling. Decoder-only models (the GPT line, Llama, Qwen, Gemma) write, and today they are the language models. Encoder-decoder models such as T5 and Whisper keep both, which suits tasks with a clear input and output, like translation and speech to text.</p>
'''))

ROUTE = [("The idea", "Sections 1–2 · the block’s four parts, residuals and norms by hand", ["why", "plumbing"]),
         ("The 2017 block", "Sections 3–5 · the block step by step, positions measured, the RoPE lab", ["block", "positions", "rope"]),
         ("Today’s block", "Sections 6–8 · then and now, reading a real config, hybrid models", ["now", "config", "hybrid"]),
         ("Use it and prove it", "Sections 9–10, the quiz, then the notebook", ["edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What does a residual connection compute?", ["f(x) alone, replacing x", "x + f(x)", "x × f(x), position by position", "the mean of x and f(x)"], 1, "The input is added back, so a layer only has to learn a correction, and the learning signal flows back along the addition.",
   ["That is a plain layer.", None, "Multiplying would let one zero wipe the signal.", "Averaging would halve the signal each block."]],
  ["RMSNorm of (2, 4, 6, 8) divides each number by…", ["5, the mean", "√30 = 5.477", "2.236, the spread", "8, the largest number"], 1, "The root mean square: √((4 + 16 + 36 + 64) ÷ 4). RMSNorm does not subtract the mean.",
   ["RMSNorm does not use the mean.", None, "That is what LayerNorm divides by after subtracting the mean.", "It uses every number, not the largest."]],
 ],
 "q2": [
  ["With RoPE, a query at position 10 and a key at position 8 score the same as at positions…", ["10 and 10", "3 and 1", "20 and 16", "8 and 10"], 1, "Only the gap counts, and 3 − 1 = 2, like 10 − 8.",
   ["That is a gap of 0.", None, "That is a gap of 4.", "That is a gap of −2, turned the other way."]],
  ["The reversal models with no positions at all learned slowly. Why?", ["They had fewer parameters", "Attention alone cannot tell order", "They used the wrong optimiser", "Reversal needs a bigger vocabulary"], 1, "Without positions every step looks the same to attention, so the model must work out where it is from the causal mask alone.",
   ["Their parameter counts were nearly the same.", None, "Every model used the same optimiser.", "The vocabulary was the same 11 tokens."]],
 ],
 "q3": [
  ["Why do today’s models put the norm before each sub-layer?", ["It removes the need for attention", "The residual path stays clean", "It makes the model smaller", "It hides positions from the model"], 1, "Pre-norm leaves a plain addition from input to output, so deep stacks train without careful warm-up.",
   ["Attention stays.", None, "The size is the same.", "Positions are untouched."]],
  ["Qwen3-0.6B has 16 query heads and 8 key-value heads. What does that halve?", ["The number of layers", "The keys and values kept", "The vocabulary size", "The width of each query"], 1, "Each key-value head serves two query heads, so the store kept while writing is 112 KiB a word instead of 224 KiB.",
   ["It still has 28 layers.", None, "The vocabulary is unchanged.", "Queries keep all 16 heads."]],
 ],
 "final": [
  ["What are the two halves of a transformer block?", ["Two attention layers in a row", "Attention, then a feed-forward net", "An encoder and a decoder", "A tokenizer and an embedding"], 1, "Attention lets positions talk; the feed-forward network then works on each position alone. Residuals and norms wrap both.",
   ["The second half works per position.", None, "Those are two stacks of blocks.", "Those come before the first block."]],
  ["In the 2017 block at width 512, which half holds most of the weights?", ["The attention half", "The feed-forward half", "The two norms", "They are exactly equal"], 1, "2,099,712 against 1,050,624: about two thirds is the feed-forward network.",
   ["It has about half as many.", None, "They hold only 2,048.", "They differ by two to one."]],
  ["LayerNorm and RMSNorm differ because RMSNorm…", ["subtracts the mean first", "skips subtracting the mean", "normalises over the batch", "adds a learned position"], 1, "It only divides by the root mean square, which saves work and half the parameters.",
   ["That is LayerNorm.", None, "That is batch norm.", "Norms do not add positions."]],
  ["Why can a model with sine positions struggle with texts far longer than it saw in training?", ["Sines cannot be computed past 512", "Its positions there were never trained", "Attention stops working past 512", "The vocabulary runs out"], 1, "Absolute positions it never saw give patterns it never learned to read. RoPE’s dependence on the gap, plus stretching its angles, helps.",
   ["Sines exist for any position.", None, "Attention works at any length; memory is the limit.", "Length and vocabulary are separate."]],
  ["What does SwiGLU add to the feed-forward network?", ["A second attention layer", "A learned gate on each hidden number", "A larger vocabulary", "A position for each word"], 1, "One matrix makes a gate passed through SiLU, which multiplies a second matrix’s output; a third brings it back to the width.",
   ["It stays within one position.", None, "The vocabulary is separate.", "Positions come from RoPE."]],
  ["Qwen3-0.6B stores 112 KiB of keys and values per word. How much for 32,768 words?", ["112 MiB", "3.5 GiB", "429 MB", "32 KiB"], 1, "114,688 bytes × 32,768 = 3.5 GiB, far more than its 429 MB 4-bit file.",
   ["Off by a factor of 32.", None, "That is the size of the 4-bit model file.", "Far less than one word’s worth."]],
  ["In a hybrid model such as Qwen3.5-0.8B, what keeps a growing store of keys and values?", ["Every one of its 24 layers", "Only its attention layers", "Only its running-state layers", "None of its layers at all"], 1, "The Gated DeltaNet layers keep a fixed-size state; only the 6 attention layers keep keys and values for every word.",
   ["That would be a plain transformer.", None, "Their state stays the same size.", "Its attention layers still keep them."]],
  ["Qwen3-Next-80B-A3B holds about 80 billion parameters. Why is it described as A3B?", ["It was trained on 3 billion words", "About 3 billion are used per word", "It has 3 billion layers", "Its file is 3 GB"], 1, "A mixture of experts: a router picks a few experts for each word, so only about 3 billion parameters do the work each time.",
   ["The name is about parameters in use.", None, "Models have tens of layers.", "An 80-billion model is far larger than 3 GB."]],
 ],
}

BLOCK = r'''
const BS=[['Token in','The word becomes a 512-number vector from the embedding table.','x: 512 numbers'],
 ['Add the position','The sine pattern for this position is added.','x + PE(position)'],
 ['Attention','Eight heads of 64 numbers each blend the other positions’ values.','attention: 1,050,624 weights'],
 ['Add, then norm','The attention output is added to x, then LayerNorm.','x = Norm(x + Attention(x))'],
 ['Feed-forward','Widen to 2,048, ReLU, narrow back to 512, for this position alone.','FFN: 2,099,712 weights'],
 ['Add, then norm, again','Added to x, then the second LayerNorm. The block is done.','x = Norm(x + FFN(x))'],
 ['Next block','The same shape again, with its own weights, six times in the paper.','6 blocks; then a linear layer and softmax pick the next word']];
function box(x,y,w,t,on,sub){return `<rect x="${x}" y="${y}" width="${w}" height="30" rx="6" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':'var(--line)'}"/><text x="${x+w/2}" y="${y+19}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">${t}</text>`+(sub?`<text x="${x+w+10}" y="${y+19}" style="font:12px var(--f-body);fill:var(--mute)">${sub}</text>`:'')}
function drawBlock(st){let h='';const parts=[['token + position',260,[0,1]],['attention',220,[2]],['add & norm',220,[3]],['feed-forward',220,[4]],['add & norm',220,[5]],['next block',260,[6]]];
 parts.forEach((p,i)=>{const y=10+i*48,x=20+(260-p[1])/2;h+=box(x,y,p[1],p[0],p[2].includes(st),p[2].includes(st)?BS[st][2]:'');if(i<parts.length-1)h+=`<line x1="150" y1="${y+30}" x2="150" y2="${y+48}" style="stroke:var(--mute);stroke-width:1.5"/>`});
 [[1,2],[3,4]].forEach(([a,b])=>{const y1=10+a*48-9,y2=10+b*48+15;h+=`<path d="M40 ${y1} H12 V${y2} H30" style="fill:none;stroke:var(--acc);stroke-width:1.5;stroke-dasharray:4 3"/>`});
 h+=`<text x="10" y="292" style="font:12px var(--f-body);fill:var(--acc)">dashed: residual path, x carried round and added back</text>`;return h}
AM.stepper('blocksteps',{steps:BS,draw:drawBlock});
'''

ROPE = r'''
function rot(v,a){const c=Math.cos(a),s=Math.sin(a);return [v[0]*c-v[1]*s,v[0]*s+v[1]*c]}
const Q0=[1,2],K0=[3,1];
function ropeDraw(){const m=+$('rm').value,n=+$('rn').value,t=+$('rt').value;$('rmo').textContent=m;$('rno').textContent=n;$('rto').textContent=t.toFixed(1);
 const q=rot(Q0,m*t),k=rot(K0,n*t),dot=q[0]*k[0]+q[1]*k[1];const cx=125,cy=125,sc=32;let h='';
 h+=`<circle cx="${cx}" cy="${cy}" r="${sc*3.3}" style="fill:none;stroke:var(--line)"/>`;
 const arrow=(v,col,lab,dy)=>{const x=cx+v[0]*sc,y=cy-v[1]*sc;return `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" style="stroke:${col};stroke-width:3.5"/><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" style="fill:${col}"/><text x="${(x+8).toFixed(1)}" y="${(y+dy).toFixed(1)}" style="font:600 12px var(--f-body);fill:${col}">${lab}</text>`};
 h+=arrow(q,'var(--hot)','query, turned '+(m*t).toFixed(1),-6)+arrow(k,'var(--acc)','key, turned '+(n*t).toFixed(1),16);
 const bx=290;h+=`<text x="${bx}" y="30" style="font:700 12px var(--f-body);fill:var(--ink)">score q · k by gap</text>`;
 for(let g=-6;g<=6;g++){const v=rot(Q0,g*t),s=v[0]*K0[0]+v[1]*K0[1],x=bx+(g+6)*20,y=140-s*16;h+=`<line x1="${x}" y1="140" x2="${x}" y2="${y.toFixed(1)}" style="stroke:${g===m-n?'var(--hot)':'var(--acc)'};stroke-width:${g===m-n?7:4};stroke-opacity:${g===m-n?1:0.45}"/>`}
 h+=`<line x1="${bx-6}" y1="140" x2="${bx+246}" y2="140" style="stroke:var(--line)"/><text x="${bx}" y="232" style="font:12px var(--f-body);fill:var(--mute)">gap m − n from −6 to 6; red: this gap (${m-n})</text>`;
 $('ropefig').innerHTML=h;
 $('roperes').innerHTML=`<div><span>Gap m − n</span><b class="num">${m-n}</b></div><div><span>Score q · k</span><b class="num">${dot.toFixed(3).replace('-','−')}</b></div>`}
['rm','rn','rt'].forEach(id=>$(id).oninput=ropeDraw);
$('rshift').onclick=()=>{const m=+$('rm').value,n=+$('rn').value;if(Math.max(m,n)+5>20){$('rm').value=m-n>=0?m-n:0;$('rn').value=m-n>=0?0:n-m}else{$('rm').value=m+5;$('rn').value=n+5}ropeDraw()};
ropeDraw();
'''

LESSON = dict(
    num=31, slug="31-transformer", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="transformer",
    title="The transformer block", short="The transformer block",
    lede="Put attention to work. You will wrap it with a feed-forward network, residual connections and normalisation to make the block every language model stacks, follow one word through the 2017 block, measure why positions matter, turn queries and keys with RoPE in a lab, swap in each part today’s models use, and count the weights of a real 0.6-billion model from its settings.",
    minutes=55, needs="needs Lesson 28",
    sections=S, route=ROUTE, quiz=QUIZ, js=[BLOCK, ROPE],
    notebook="lesson-31-transformer.ipynb",
    nb_intro="Now build it yourself. The notebook writes LayerNorm, RMSNorm, RoPE, SwiGLU and grouped-query attention in plain NumPy, runs a 2017 block and a modern block side by side, counts Qwen3-0.6B’s weights and memory from its settings, trains small models on the reversal task if PyTorch is present, and times both blocks on your machine.",
    keyterms=[("transformer-block", "transformer block"), ("residual-connection", "residual connection"), ("layer-norm", "LayerNorm"), ("rmsnorm", "RMSNorm"), ("positional-encoding", "positional encoding"), ("rope", "RoPE"), ("swiglu", "SwiGLU"), ("grouped-query-attention", "grouped-query attention"), ("mixture-of-experts", "mixture of experts")],
    prev=("Lesson 30 · Text-to-speech", "An offline voice loop.", "../30-text-to-speech/"),
    next=("Lesson 32 · LLMs", "Tokens, pretraining and sampling.", "../32-llm/"),
    next_text="Next, Lesson 32: stack these blocks into a language model. Split text into tokens, train a tiny model to guess the next one, and steer what it writes with temperature and top-p, live on the page.",
    read=f'<a href="../../sources/#src-raschka">Raschka, Build a Large Language Model (From Scratch)</a>, chapter 4, Implementing a GPT model from scratch, and <a href="../../sources/#src-slp3">Jurafsky &amp; Martin, SLP3</a>, chapter 8, Transformers. Then the <a href="{P31}">paper walk-through</a> of Attention Is All You Need.',
)

CHEAT = dict(
    lede="The block’s four parts, residuals and norms, the 2017 block, positions and RoPE, what today’s models changed, and reading a real config. Prints on one sheet.",
    key_aria="block: x plus attention of norm x, then x plus feed-forward of norm x",
    key=[(None, "x ← x + Attn(Norm(x))", "Positions talk", "pre-norm, as today"), ("then", "x ← x + FFN(Norm(x))", "Each position thinks", "repeat N times")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#transformer-block">transformer block</a> is attention (positions talk) plus a feed-forward network (each position thinks alone), each wrapped by a <a href="../../../glossary/#residual-connection">residual connection</a> and a norm. Language models stack it 12 to 60 times.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>LayerNorm (2,4,6,8)</td><td class="eq">÷ 2.236 after −5</td></tr><tr><td>RMSNorm (2,4,6,8)</td><td class="eq">÷ 5.477</td></tr><tr><td>2017 block, d 512</td><td class="eq">3,152,384 weights</td></tr><tr><td>Qwen3-0.6B</td><td class="eq">596 million</td></tr><tr><td>its KV per word</td><td class="eq">112 KiB</td></tr></table>'),
     dict(h="2017 → today", body='<table><tr><td>LayerNorm after</td><td class="eq">RMSNorm before</td></tr><tr><td>sine positions</td><td class="eq">RoPE</td></tr><tr><td>ReLU, 4d</td><td class="eq">SwiGLU, 3 matrices</td></tr><tr><td>full heads</td><td class="eq">GQA</td></tr><tr><td>dense</td><td class="eq">often MoE</td></tr></table>'),
     dict(h="RoPE in one line", body='<p>Turn each query pair by m·θ and each key pair by n·θ: the score depends only on m − n. Same gap, same score.</p>'),
     dict(h="Watch out", body='<ul><li>Attention alone has no order: add positions.</li><li>A small model can spend a quarter of its weights on the vocabulary.</li><li>Keys and values grow with every word kept.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def block(x):                                  # modern, pre-norm\n    x = x + attention(rope(q(rms(x))), rope(k(rms(x))), v(rms(x)))\n    h = rms(x)\n    return x + down(silu(gate(h)) * up(h))     # SwiGLU</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). The block itself is plain NumPy, so it runs in the browser lab; one optional cell trains small models with PyTorch and skips itself where PyTorch is missing. "
          "It follows the lesson: norms, the 2017 block, RoPE, today’s block, a real config, and timing. The quiz is at the end.")

NOTEBOOK = []   # filled below, once the helpers exist
F = "../lessons/31-transformer/"
TERMS = [
 dict(id="transformer-block", name="Transformer block", also="transformer layer", defn="The repeating unit of a transformer: an attention layer, where positions exchange information, and a feed-forward network applied to each position alone, each wrapped by a residual connection and a normalisation.",
      phys="Qwen3-0.6B is 28 of these blocks, about 15.7 million weights each, on top of a 156-million-weight token table.", first=(F + "#why", "Lesson 31 · 1 From layer to block"), rel=["self-attention", "residual-connection", "rmsnorm"]),
 dict(id="residual-connection", name="Residual connection", also="skip connection (in a block), x + f(x)", defn="Adding a layer’s input to its output, so the layer only has to learn a correction and the learning signal flows straight back through the addition. It is what lets very deep stacks train.",
      phys="Each half of a block computes x + f(x); if f has nothing to add, x passes through unchanged.", first=(F + "#plumbing", "Lesson 31 · 2 Residuals and norms"), rel=["transformer-block", "layer-norm"]),
 dict(id="layer-norm", name="LayerNorm", also="layer normalisation", defn="Rescaling one position’s vector to mean 0 and spread 1, then applying a learned scale and shift. Used after each addition in the 2017 transformer.",
      phys="(2, 4, 6, 8) becomes (−1.342, −0.447, 0.447, 1.342): subtract 5, divide by 2.236.", first=(F + "#plumbing", "Lesson 31 · 2 Residuals and norms"), rel=["rmsnorm", "residual-connection"]),
 dict(id="rmsnorm", name="RMSNorm", also="root-mean-square normalisation", defn="Dividing a vector by its root mean square and applying a learned scale, without subtracting the mean. Cheaper than LayerNorm and used before each sub-layer in most current open models.",
      phys="(2, 4, 6, 8) divided by √30 = 5.477 gives (0.365, 0.730, 1.095, 1.461).", first=(F + "#plumbing", "Lesson 31 · 2 Residuals and norms"), rel=["layer-norm", "transformer-block"]),
 dict(id="positional-encoding", name="Positional encoding", also="position embedding", defn="Information added to each input vector to say where it sits in the sequence, since attention alone ignores order. The 2017 transformer added sines and cosines at many speeds; others learn a table of position vectors.",
      phys="Without any positions, small models reversing 12 digits got far fewer lists right than with them.", first=(F + "#positions", "Lesson 31 · 4 Positions"), rel=["rope", "self-attention"]),
 dict(id="rope", name="RoPE", also="rotary position embedding", defn="Giving positions to attention by turning each pair of numbers in a query or key by an angle proportional to its position. The score between a query and a key then depends only on the gap between their positions.",
      phys="With one pair and a step of 0.5, a query at 10 and key at 8 score exactly as at 3 and 1: −1.506 for query (1, 2) and key (3, 1).", first=(F + "#rope", "Lesson 31 · 5 RoPE lab"), rel=["positional-encoding", "query-key-value"]),
 dict(id="swiglu", name="SwiGLU", also="gated feed-forward", defn="A feed-forward layer with three matrices: one makes a gate passed through SiLU, z × sigmoid(z), which multiplies the output of a second; a third brings the result back to the model width.",
      phys="Gate (2, −1) becomes (1.762, −0.269); times (3, 4) gives (5.285, −1.076).", first=(F + "#now", "Lesson 31 · 6 Then and now"), rel=["transformer-block", "activation-function"]),
 dict(id="grouped-query-attention", name="Grouped-query attention", also="GQA", defn="Attention in which several query heads share one key head and one value head, which cuts the keys and values that must be stored while generating.",
      phys="Qwen3-0.6B: 16 query heads share 8 key-value heads, so it keeps 112 KiB per token instead of 224 KiB.", first=(F + "#now", "Lesson 31 · 6 Then and now"), rel=["multi-head-attention", "kv-cache"]),
 dict(id="mixture-of-experts", name="Mixture of experts", also="MoE", defn="A layer with many feed-forward networks (experts) and a small router that sends each token to only a few of them, so a model can hold many parameters while using only a fraction for each token.",
      phys="Qwen3-Next-80B-A3B holds about 80 billion parameters and uses about 3 billion per token.", first=(F + "#now", "Lesson 31 · 6 Then and now"), rel=["transformer-block"]),
]
