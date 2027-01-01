"""Lesson 74 · Quantisation in depth: GGUF, GPTQ, AWQ.
Sources opened on 29 Dec 2026: Frantar, Ashkboos, Hoefler and Alistarh, GPTQ: Accurate Post-Training Quantization for Generative
Pre-trained Transformers (arXiv 2210.17323, ICLR 2023): one-shot, approximate second-order information, 175B weights to 3 or 4 bits in
about four GPU hours. Lin et al., AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (arXiv 2306.00978,
MLSys 2024 best paper): protecting 1% salient weights reduces error; find them from the activations, not the weights; scale instead
of mixed precision; no backpropagation. llama.cpp discussion 20969 (TurboQuant): not in upstream llama.cpp as of March 2026, only in
forks; the llama-cpp-python 0.3.38 we use (MIT) has no TurboQuant type among its 33 GGML types (checked here).
Experiment (Intel Xeon 2.10 GHz, 4 threads, PyTorch 2.16 on the processor, l74_ref.py; results l74_results.json): Lesson 32's
character model (800,000 weights, 790,528 of them in the 28 linear layers; Tiny Shakespeare, public domain), all linear layers
quantised, asymmetric groups of 32 along the input, embedding kept in 32-bit; 128 calibration sequences of 128 characters from the
training part; loss on 60 x 32 windows of 128 characters of the validation part. f32 1.5287. 8 bits: 1.5288 / 1.5288 / 1.5287 (RTN /
GPTQ / AWQ). 4 bits: 1.5323 / 1.5311 / 1.5324. 3 bits: 1.5659 / 1.5431 / 1.5627. 2 bits: 1.7876 / 1.6791 / 1.7774. 3 bits by group
size 16 / 32 / 64 / 128: RTN 1.5478 / 1.5659 / 1.5773 / 1.5878, GPTQ 1.5424 / 1.5431 / 1.5516 / 1.5584. Largest input channel over the
median one, block 1: 1.7 to 3.1. llama.cpp's own quantiser (llama-cpp-python 0.3.38) on the same model as GGUF, loss on 60 evenly
spaced windows: F16 1,606,592 bytes 1.5181; Q8_0 1,022,816 1.5180; Q4_0 715,616 1.5188; Q4_K_M 804,704 1.5206 (got Q5_0 and Q8_0);
Q3_K_M 734,048 1.5188 (Q4_0, Q5_0, Q5_1); Q2_K 715,616 1.5188 (all Q4_0). ffn_down (rows of 344) stayed F16. Key-value cache:
f16 1.5181, q8_0 1.5180, q4_0 1.5256, keys q8_0 + values q4_0 1.5205."""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l74_results.json")))
T, LC, OU = R["torch"], R["lcpp"], R["outliers"]
RU = T["runs"]; F32 = T["f32"]
def L(k): return RU[k]["loss"]
def ppl(x): return math.exp(x)
GP = "https://arxiv.org/abs/2210.17323"; AW = "https://arxiv.org/abs/2306.00978"; TQ = "https://github.com/ggml-org/llama.cpp/discussions/20969"
FI = LC["files"]; KV = LC["kv"]; KB = LC["kv_bytes_token"]; QW = LC["qwen_kib_token"]
def NB(n): return open(os.path.join(HERE, "l74_nb", n + ".py"), encoding="utf-8").read()

S = []
S.append(dict(id="why", toc="Why shrink", h2="Why shrink a model, and what it costs", body=f'''
  <p>A model’s weights are just numbers. Stored as 16-bit numbers, a model with 600 million weights needs about 1.2 GB; a small board may have 8 GB for everything. <a href="{G}quantisation">Quantisation</a> stores each weight with fewer bits, and Lesson 35 showed the plain way: 8 or 4 bits with one scale for each block of 32 numbers. This lesson goes further down, to 3 and 2 bits, where plain rounding starts to hurt, and tries two smarter methods that real model files use, GPTQ and AWQ.</p>
  <p>Think of measuring a room with a tape marked only every 10 cm. Every length is rounded to the nearest mark, so each is a little wrong. Round once, and the error is small. But if you lay twenty measured planks end to end, the errors can add up. The smarter methods do not get better marks; they choose the roundings so that the errors cancel instead of adding up.</p>
  <h3>The numbers, worked once</h3>
  <p>Take one group of four weights: 0.10, −0.30, 0.25, 0.05, and 2 bits, so 4 levels. The smallest is −0.30 and the largest 0.25, so the step is (0.25 − (−0.30)) / 3 ≈ 0.183 and the levels are −0.30, −0.117, 0.067, 0.25. Round each weight to the nearest level: 0.10 → 0.067, −0.30 → −0.30, 0.25 → 0.25, 0.05 → 0.067. Errors: −0.033, 0, 0, +0.017. The group stores 2 bits a weight, plus a 16-bit step and a 16-bit lowest level for the whole group.</p>
  <p>So a group of 32 at <i>b</i> bits costs <i>b</i> + 32 / 32 = <b><i>b</i> + 1 bits a weight</b> with this layout; a group of 128 costs <i>b</i> + 0.25. Bigger groups are cheaper but share one step among more weights, so the step fits each weight less well.</p>
'''))

STEPS = stepper_html("qsteps", "Worked example: GPTQ moves the error on",
    "Three weights in one row, quantised to the levels 0.0, 0.5 and 1.0. Press Play, or use Back and Next.",
    "Step-through of GPTQ spreading the rounding error of one weight onto the weights not yet rounded", viewbox="0 0 460 280")

S.append(dict(id="gptq", toc="GPTQ", h2="GPTQ: round one column, fix the rest", body=f'''
  <p><a href="{G}gptq">GPTQ</a> (<a href="{GP}">Frantar and others, 2022</a>) quantises a layer one input column at a time. After rounding a column it looks at the error it just made and changes the columns not yet rounded so that the layer’s <b>output</b> on real inputs stays as close as possible to the original. It needs a small calibration set: some real text to run through the model, so that it knows which inputs the layer actually sees.</p>
  <p>The weighting comes from H = XᵀX, built from the layer’s inputs X. If two inputs usually move together, an error on one can be cancelled by a change on the other. The paper calls this using approximate second-order information; in plain words, it knows which mistakes the next weights can make up for.</p>
  {{STEPS}}
  <p>We wrote GPTQ in about 20 lines (the plain version, without the paper’s speed tricks) and ran it on Lesson 32’s model, block by block, with 128 sequences of training text for calibration. Loss on held-out text, lower is better:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>bits a weight (+1 for scales)</th><th>round to nearest</th><th>GPTQ</th><th>AWQ</th></tr></thead><tbody>
   <tr><td>32-bit original</td><td class="num" colspan="3">{F32:.4f}</td></tr>
   {"".join(f'<tr><td class="num">{b}</td><td class="num">{L(f"rtn-{b}"):.4f}</td><td class="num">{L(f"gptq-{b}"):.4f}</td><td class="num">{L(f"awq-{b}"):.4f}</td></tr>' for b in (8, 4, 3, 2))}
  </tbody></table></div>
  <ul>
   <li><b>At 8 and 4 bits, method hardly matters.</b> The loss moved by 0.004 at most. For this model, plain 4-bit rounding in groups of 32 is already enough.</li>
   <li><b>At 3 bits, GPTQ kept two thirds of what rounding lost.</b> Rounding added {L("rtn-3") - F32:.3f} to the loss, GPTQ {L("gptq-3") - F32:.3f}.</li>
   <li><b>At 2 bits, both hurt</b>, but GPTQ much less: a loss of {L("gptq-2"):.3f} against {L("rtn-2"):.3f}. As perplexity, the number of characters the model is choosing between, that is {ppl(L("gptq-2")):.2f} against {ppl(L("rtn-2")):.2f}, from {ppl(F32):.2f}.</li>
  </ul>
  {quizbox("q1")}
'''))

S.append(dict(id="awq", toc="AWQ", h2="AWQ: protect the weights that meet big inputs", body=f'''
  <p><a href="{G}awq">AWQ</a> (<a href="{AW}">Lin and others, 2023</a>) starts from an observation: a weight matters more when the input it multiplies is large. The paper finds that protecting about 1% of the weights greatly cuts the error, and that you find them by looking at the <b>activations</b>, not the weights. Rather than keep them at higher precision, AWQ multiplies each input channel’s weights by a scale before rounding and divides the input by the same scale, which gives the same answer before rounding and a smaller error after. It needs no backpropagation, only a calibration set.</p>
  <p>On our model AWQ did almost nothing: {L("awq-3"):.4f} against {L("rtn-3"):.4f} at 3 bits. The reason is in the activations. In block 1 the largest input channel is only {min(OU.values())} to {max(OU.values())} times the typical one, so there are no big inputs to protect. The paper’s gains come from large models whose activations have a few channels far larger than the rest. That is the honest lesson: <b>measure on your own model</b>; a method that wins on one model may do nothing on another.</p>
'''))

def frow(k):
    v = FI[k]; t = ", ".join(f"{n} {c}" for n, c in sorted(v["types"].items(), key=lambda x: -x[1]))
    return f'<tr><td>{k}</td><td class="num">{v["bytes"]:,}</td><td class="num">{v["loss"]:.4f}</td><td>{t}</td></tr>'
S.append(dict(id="gguf", toc="What llama.cpp did", h2="What llama.cpp’s quantiser really did", body=f'''
  <p>llama.cpp has its own formats: Q8_0 and Q4_0 from Lesson 35, and the “K-quants” such as Q4_K_M, which pack blocks of 256 numbers with a second level of scales. We asked its quantiser for each type on the same model and then read back the type of every tensor in the file:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>asked for</th><th>file bytes</th><th>loss</th><th>types it actually wrote, for the 36 tensors in the blocks</th></tr></thead><tbody>
   {"".join(frow(k) for k in FI)}
  </tbody></table></div>
  <ul>
   <li><b>Ask for Q2_K, get Q4_0.</b> K-quants need rows that divide by 256; ours have 128 or 344 numbers, so llama.cpp fell back to other types without stopping. The Q2_K file is byte for byte the size of the Q4_0 one. Always read back what you got.</li>
   <li><b>Some tensors stayed at 16 bits.</b> The four <code>ffn_down</code> layers have rows of 344, which do not divide even by 32, so they were never quantised.</li>
   <li><b>The losses here are on a different set of windows</b> from the table above, so compare within each table, not across them.</li>
   <li><b>Do not rank the types by these losses.</b> The gaps are a few thousandths, and the file made mostly of 5-bit tensors (asked for Q4_K_M) scored worse than the plain 4-bit one, which a real difference in precision would not do. On a model this small the windows we happened to score decide gaps this size; we did not measure how far they move between window sets, so treat them as a tie.</li>
  </ul>
  <p>A model built for llama.cpp, with widths such as 1,024 or 4,096, has none of these problems. A small model of your own may, and the fall-back is silent.</p>
'''))

S.append(dict(id="kv", toc="KV cache", h2="Shrink the key-value cache too", body=f'''
  <p>The weights are not the only thing in memory. Lesson 35’s <a href="{G}kv-cache">key-value cache</a> keeps, for every token so far, a key and a value in every layer, and it grows with the length of the text. llama.cpp can store it at 8 or 4 bits as well (with flash attention turned on for the values). On our model, loss on the same windows:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>keys and values stored as</th><th>loss</th><th>bytes a token, our model</th><th>KiB a token, Qwen3-0.6B (by our sums)</th></tr></thead><tbody>
   <tr><td>16-bit</td><td class="num">{KV["f16"]:.4f}</td><td class="num">{KB["f16"]:,.0f}</td><td class="num">{QW["f16"]}</td></tr>
   <tr><td>8-bit (q8_0)</td><td class="num">{KV["q8_0"]:.4f}</td><td class="num">{KB["q8_0"]:,.0f}</td><td class="num">{QW["q8_0"]}</td></tr>
   <tr><td>4-bit (q4_0)</td><td class="num">{KV["q4_0"]:.4f}</td><td class="num">{KB["q4_0"]:,.0f}</td><td class="num">{QW["q4_0"]}</td></tr>
   <tr><td>keys 8-bit, values 4-bit</td><td class="num">{KV["k q8_0, v q4_0"]:.4f}</td><td class="num">{(KB["q8_0"] + KB["q4_0"]) / 2:,.0f}</td><td class="num">{(QW["q8_0"] + QW["q4_0"]) / 2}</td></tr>
  </tbody></table></div>
  <p>An 8-bit cache cost nothing we could measure and halves the cache. A 4-bit cache cost more than 4-bit weights did ({KV["q4_0"] - KV["f16"]:.4f} against {FI["Q4_0"]["loss"] - FI["F16"]["loss"]:.4f}), because every attention step reads every stored key. Keeping keys at 8 bits and values at 4 sat in between. For Qwen3-0.6B (Lesson 35: 112 KiB a token at 16 bits), 4,096 tokens of context take 448 MiB at 16 bits and 238 MiB at 8 bits, by the same arithmetic; on a board with a few GB, that is the difference between one long conversation and two.</p>
  <p><b>TurboQuant</b>, a newer way of compressing the cache, is talked about widely. We checked: it is not in upstream llama.cpp (<a href="{TQ}">llama.cpp discussion 20969</a>, where it lives in forks), and the llama-cpp-python 0.3.38 we use has no such type. Use what your runtime ships, and check again when you build.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Rounding lab", h2="Try it: round a row of weights", body='''
  <p>Sixteen weights from one row of our model. Choose the bits and the group size, and compare plain rounding with GPTQ-style error passing, where each rounding error is passed on to the next weight in the group.</p>
  <div class="ctl"><label for="qb">Bits</label><input type="range" id="qb" min="2" max="8" step="1" value="3"><b id="qbv" class="num">3</b>
   <label for="qg">Group size</label><select id="qg"><option>4</option><option selected>8</option><option>16</option></select>
   <label><input type="checkbox" id="qe"> pass each error on to the next weight</label></div>
  <svg id="qsvg" viewBox="0 0 460 200" role="img" aria-label="The weights and their rounded values"></svg>
  <div class="res" id="qres" aria-live="polite"></div>
  <ol class="try">
   <li>At 8 bits, how big is the worst error? Now go to 2.</li>
   <li>At 3 bits, change the group size from 16 to 4. Why does the error fall, and what does it cost in bits a weight?</li>
   <li>Tick “pass each error on”. The single errors do not shrink, but look at the sum of the row. Why does that matter for the layer’s output?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: choosing bits for a board", body=f'''
  <ul>
   <li><b>Start at Q8_0 for anything small.</b> Our file went from {FI["F16"]["bytes"]:,} to {FI["Q8_0"]["bytes"]:,} bytes with no change in loss we could measure.</li>
   <li><b>Q4 is the usual step for a board.</b> For our model {FI["Q4_0"]["bytes"]:,} bytes and a loss change of {FI["Q4_0"]["loss"] - FI["F16"]["loss"]:.4f}. On a model built for llama.cpp, pick a K-quant such as Q4_K_M and read back the tensor types.</li>
   <li><b>Below 4 bits, use GPTQ or a method like it</b>, and measure on text like yours: 3-bit rounding cost {L("rtn-3") - F32:.3f} in loss here, GPTQ {L("gptq-3") - F32:.3f}.</li>
   <li><b>Quantise the cache to 8 bits before you shorten the context.</b> It halves the cache and cost nothing we could see.</li>
   <li><b>Speed is not the point here.</b> Our model is so small that its speed is set by the overheads, not the bits. Lesson 75 measures what sets speed for a model big enough to matter.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: a quantised file is a new file", body='''
  <ul>
   <li><b>Converted and quantised weights are new items.</b> A Q4 file is not the model you checked; it has a new hash and new behaviour. Record which file it came from, with which tool and version and which settings, and check it again (Lesson 77).</li>
   <li><b>Quantisation can change behaviour, not only the loss.</b> Egashira and others (<a href="https://arxiv.org/abs/2405.18137">Exploiting LLM Quantization</a>, 2024) built models that look harmless at full precision and turn harmful once quantised with widely used methods. Test the file you will deploy, with your attack suite (Lesson 81), not only the original.</li>
   <li><b>The calibration set is input too.</b> GPTQ and AWQ shape the weights to fit it. Use your own trusted text, and keep it with the record of the file.</li>
   <li><b>Read back what you got.</b> A silent fall-back, as with Q2_K here, means the file is not what its name says. Check tensor types and sizes before you sign a file.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet quantisation", body='''
  <ul>
   <li><b>Model downloads.</b> Open models are shared in GGUF files named by their type, such as Q4_K_M, and in GPTQ and AWQ versions for graphics cards. The name tells you the method, never the quality on your task.</li>
   <li><b>Photos and music.</b> JPEG and MP3 also store fewer bits where the eye and ear notice least. AWQ’s idea, protect what matters most to the output, is the same idea.</li>
   <li><b>Phones.</b> The models in a phone’s keyboard and camera run at 8 bits or fewer, so they fit beside everything else and use less battery.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("Shrink", "Sections 1–3 · why, GPTQ, AWQ", ["why", "gptq", "awq"]),
         ("Check", "Sections 4–5 · what llama.cpp wrote, the key-value cache", ["gguf", "kv"]),
         ("Try and deploy", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A group of 32 weights at 3 bits, with a 16-bit step and a 16-bit lowest level. How many bits is that a weight?", ["3, because the scales are too small to count", "35, because each group holds 32 weights", "4", "6, because each group has two extra numbers"], 2, "3 + 32 / 32 = 4.",
   ["32 bits shared by 32 weights is 1 more each.", "That is the group size plus three.", None, "The two extra numbers are shared by all 32 weights."]],
  ["What does GPTQ do after it rounds one column of a layer?", ["It changes the columns not yet rounded, to make up", "It rounds the same column again with a much finer step size", "It trains the whole model again", "It throws the error away"], 0, "Errors cancel instead of adding up.",
   [None, "The levels stay the same.", "No training, only one pass.", "That is plain rounding."]],
 ],
 "q2": [
  ["You asked llama.cpp for Q2_K and the file is the size of a Q4_0 one. What happened?", ["The file was damaged on its way to the disk and is now unreadable", "The rows did not divide by 256, so it fell back", "Q2_K is the same thing as Q4_0", "The model was too small to store"], 1, "Read back the tensor types.",
   ["The file loads and runs.", None, "They are different formats.", "Size was not the problem."]],
  ["Which cut cost nothing measurable on our model?", ["Keeping only every second key in the cache and dropping the rest", "Storing the cache at 4 bits", "Storing the cache at 8 bits", "Dropping the cache altogether"], 2, "Half the memory, the same loss.",
   ["That throws information away.", "That cost more than 4-bit weights.", None, "Then every step recomputes everything (Lesson 35)."]],
 ],
 "final": [
  ["Why can plain rounding at 2 bits hurt a model so much more than at 4?", ["Two bits give 4 levels, so each error is large", "Two-bit numbers cannot be stored in any GGUF file at all", "The model forgets its vocabulary", "Rounding at 2 bits is slower"], 0, "Fewer levels, bigger steps.",
   [None, "Several 2-bit formats exist.", "The embedding was kept in 32-bit.", "Speed was not measured here."]],
  ["What does GPTQ need besides the weights?", ["The training code of the original model, to run it again", "Real text, to see the inputs each layer gets", "A graphics card", "The model's licence key"], 1, "A calibration set.",
   ["It never trains.", None, "Ours ran on a processor.", "There is none."]],
  ["Why did AWQ hardly help our model?", ["Our calibration set was far too small to show anything", "AWQ does not work on character models", "Its input channels were all of similar size", "It was run at the wrong number of bits"], 2, "Nothing big to protect.",
   ["GPTQ used the same set and helped.", "It works on any linear layer.", None, "We tried 8, 4, 3 and 2."]],
  ["At 3 bits, what did a larger group size do to the loss?", ["It made it go up", "It made it go down, because the bigger groups held more numbers", "Nothing", "It made the file larger"], 0, "One step shared by more weights fits each less well.",
   [None, "Fewer scales, worse fit.", "16 to 128 changed it.", "Larger groups store fewer scales."]],
  ["Why did a 4-bit cache cost more than 4-bit weights here?", ["Values are much larger numbers than the weights are", "Every attention step reads every stored key", "The cache is stored on the disk", "It was not really 4-bit"], 1, "Small errors in many keys move every attention score.",
   ["Size is not the issue.", None, "It is in memory.", "We set it to q4_0."]],
  ["A quantised file passed your tests at 16 bits. What should you do before you deploy the Q4 file?", ["Nothing, because it is the same model in a smaller file", "Rename it to match the original", "Delete the 16-bit file", "Record where it came from and test the Q4 file itself"], 3, "A new file is a new item.",
   ["It can behave differently.", "That hides what it is.", "You need it to check against.", None]],
  ["What is the safe way to know which types a GGUF file holds?", ["Trust the type that is written in the file name", "Read back the tensor table and count", "Look at its size", "Ask the model"], 1, "Names and sizes can mislead.",
   ["The Q2_K file held Q4_0.", None, "Two types gave the same size here.", "It does not know."]],
  ["Is TurboQuant a key-value cache type in the llama.cpp we used?", ["Yes, as q3_t", "Yes, but only for the keys and never for the values", "Only on graphics cards", "No; it lives in forks of llama.cpp"], 3, "Check what your runtime ships.",
   ["There is no such type there.", "Not in upstream.", "Not in upstream at all.", None]],
 ],
}

STEPSJS = r'''
const QS=[['start','Three weights in a row: 0.30, 0.35, 0.35. The levels are 0.0, 0.5, 1.0. Take the three inputs as equal, so the layer’s output moves by the sum of the errors.',[0.30,0.35,0.35],[null,null,null],''],
 ['round 1','Round the first: 0.30 → 0.5. Error +0.20.',[0.30,0.35,0.35],[0.5,null,null],'+0.20'],
 ['pass on','GPTQ passes the error on: the next weight changes to make up for it, 0.35 → 0.15.',[0.30,0.15,0.35],[0.5,null,null],'+0.20'],
 ['round 2','Round it: 0.15 → 0.0. Pass that error on too: the third weight becomes 0.35 + 0.15 = 0.50.',[0.30,0.15,0.50],[0.5,0.0,null],'+0.20 −0.15'],
 ['round 3','Round the third: 0.50 → 0.5. Against the original row, the errors are +0.20, −0.35, +0.15: the sum is 0.00.',[0.30,0.15,0.50],[0.5,0.0,0.5],'sum 0.00'],
 ['compare','Plain rounding gives 0.5, 0.5, 0.5: errors +0.20, +0.15, +0.15, which add up to +0.50. Real GPTQ weights the passing by H = XᵀX, so it knows how much each input matters.',[0.30,0.35,0.35],[0.5,0.5,0.5],'plain: +0.50']];
function drawQ(st,i){i=Math.max(0,Math.min(i,QS.length-1));const s=QS[i];let h='';
 [0,0.5,1].forEach(v=>{const y=230-v*180;h+=`<line x1="40" x2="420" y1="${y}" y2="${y}" style="stroke:var(--line);stroke-dasharray:4 4"/><text x="30" y="${y+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${v.toFixed(1)}</text>`});
 s[2].forEach((v,j)=>{const x=100+j*120;h+=`<circle cx="${x}" cy="${230-v*180}" r="7" style="fill:var(--acc)"/><text x="${x}" y="262" text-anchor="middle" style="font:12px var(--f-mono);fill:var(--ink)">w${j+1}=${v.toFixed(2)}</text>`;
  if(s[3][j]!==null)h+=`<rect x="${x-9}" y="${230-s[3][j]*180-9}" width="18" height="18" style="fill:none;stroke:var(--hot);stroke-width:2"/>`});
 h+=`<text x="440" y="24" text-anchor="end" style="font:600 12px var(--f-mono);fill:var(--hot)">${s[4]}</text>`;return h}
AM.stepper('qsteps',{steps:QS.map(x=>[x[0],x[1],'']),draw:drawQ});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const WR=[0.12,-0.31,0.07,0.22,-0.05,0.18,-0.27,0.03,0.29,-0.14,0.09,-0.02,0.25,-0.19,0.11,0.04];
function quant(ws,bits,gs,pass){const n=2**bits-1,out=[];for(let a=0;a<ws.length;a+=gs){const g=ws.slice(a,a+gs);const lo=Math.min(...g),hi=Math.max(...g),s=Math.max(hi-lo,1e-8)/n,z=Math.round(-lo/s);let carry=0;
 g.forEach(w=>{const t=pass?w-carry:w;let q=(Math.min(n,Math.max(0,Math.round(t/s)+z))-z)*s;carry=pass?q-t:0;out.push(q)})}return out}
function go(){const b=+$('qb').value,gs=+$('qg').value,P=$('qe').checked;$('qbv').textContent=b;const q=quant(WR,b,gs,P);
 let h='';const y=v=>100-v*250;h+=`<line x1="10" x2="450" y1="100" y2="100" style="stroke:var(--line)"/>`;
 WR.forEach((w,i)=>{const x=20+i*27;h+=`<line x1="${x}" x2="${x}" y1="${y(w)}" y2="${y(q[i])}" style="stroke:var(--hot)"/><circle cx="${x}" cy="${y(w)}" r="4" style="fill:var(--acc)"/><rect x="${x-4}" y="${y(q[i])-4}" width="8" height="8" style="fill:none;stroke:var(--ink)"/>`});
 $('qsvg').innerHTML=h;const e=WR.map((w,i)=>q[i]-w);const worst=Math.max(...e.map(Math.abs)),sum=e.reduce((a,b)=>a+b,0);
 $('qres').innerHTML=`<div><span>Worst single error</span><b class="num">${worst.toFixed(3)}</b></div><div><span>Sum of the row’s errors</span><b class="num">${sum.toFixed(3)}</b></div><div><span>Bits a weight with scales</span><b class="num">${(b+32/gs).toFixed(2)}</b></div>`}
['qb','qg','qe'].forEach(i=>$(i).oninput=go);go();
'''

LESSON = dict(
    num=74, slug="74-quantization", stage=12, stage_name="Edge and secure deployment", concept="quant",
    title="Quantisation in depth: GGUF, GPTQ, AWQ", short="Quantisation in depth",
    lede="To fit a board, a model’s weights and its key-value cache must shrink. You will write GPTQ and AWQ yourself, quantise the course’s own model down to 2 bits, read back what llama.cpp really wrote, and store the cache at 8 and 4 bits.",
    minutes=55, needs="needs Lessons 23 and 35",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-74-quantization.ipynb",
    nb_note="Sections 1 to 4 are NumPy and run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 5 runs llama.cpp’s own quantiser and needs <code>pip install llama-cpp-python gguf</code>, so run it in Colab or on your own computer.",
    nb_intro="Now quantise the model yourself: round to nearest at 4, 3 and 2 bits, GPTQ block by block, AWQ on one layer, and ask llama.cpp for a type it cannot give.",
    keyterms=[("quantisation", "quantisation"), ("gptq", "GPTQ"), ("awq", "AWQ"), ("calibration-set", "calibration set"), ("kv-cache", "key-value cache")],
    prev=("Lesson 73 · The LLM threat model", "What can attack it.", "../73-threat-model/"),
    next=("Lesson 75 · Edge hardware budgets", "What fits, and how fast.", "../75-edge-hardware/"),
    next_text="A smaller file is only half the answer. Lesson 75 works out what a board’s memory and memory speed allow, and measures why the speed of a model is set by how fast its weights can be read.",
    read=f'Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 9, Inference Optimization, the quantisation part; then the abstracts and method sections of <a href="{GP}">GPTQ</a> (section 3) and <a href="{AW}">AWQ</a> (section 3).',
)

CHEAT = dict(
    lede="Bits a weight, GPTQ, AWQ, llama.cpp’s fall-backs and the key-value cache, with what each measured. Prints on one sheet.",
    key_aria="quantisation stores weights with fewer bits; GPTQ passes each rounding error on to the weights not yet rounded; AWQ scales the channels that meet large inputs; read back what the file holds",
    key=[(None, "b + 32/group bits", "Below 4 bits", "GPTQ"), ("Cache", "8 bits first", "Always", "read back the types")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#quantisation">Quantisation</a> stores numbers with fewer bits. <a href="../../../glossary/#gptq">GPTQ</a> rounds one column at a time and makes up for each error in the columns not yet rounded; <a href="../../../glossary/#awq">AWQ</a> scales the weights that meet large inputs. Both need a <a href="../../../glossary/#calibration-set">calibration set</a>.</p>'),
     dict(h="Loss, our model", body=f'<table><tr><td>32-bit</td><td class="eq">{F32:.4f}</td></tr><tr><td>3-bit rounding</td><td class="eq">{L("rtn-3"):.4f}</td></tr><tr><td>3-bit GPTQ</td><td class="eq">{L("gptq-3"):.4f}</td></tr><tr><td>2-bit rounding / GPTQ</td><td class="eq">{L("rtn-2"):.3f} / {L("gptq-2"):.3f}</td></tr></table>'),
     dict(h="Key-value cache", body=f'<table><tr><td>16-bit</td><td class="eq">{KV["f16"]:.4f}</td></tr><tr><td>8-bit</td><td class="eq">{KV["q8_0"]:.4f}</td></tr><tr><td>4-bit</td><td class="eq">{KV["q4_0"]:.4f}</td></tr><tr><td>Qwen3-0.6B, 4,096 tokens</td><td class="eq">448 / 238 MiB</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>K-quants need rows of 256.</li><li>Fall-backs are silent.</li><li>A quantised file is a new item.</li><li>Measure AWQ on your model.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>q = (clip(round(W[:, i] / s) + z, 0, n) - z) * s             # round one column\nerr = (W[:, i] - q) / Hinv[i, i]                              # its error\nW[:, i + 1:] -= outer(err, Hinv[i, i + 1:])                   # GPTQ: the rest make up for it</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 4 are NumPy and run in the browser lab; "
          "section 5 needs llama-cpp-python, so run it in Colab or on your own computer. The model is Lesson 32's, from its 8-bit copy in data/.")
NOTEBOOK = [
 ("md", "## 1. Lesson 32's model, its loss, and where each layer's input can be caught\n\nThe page's numbers came from the 32-bit model in PyTorch; here we start from its 8-bit copy, so the losses are a little different."),
 ("code", NB("c1")),
 ("md", "## 2. Round to nearest, in groups of 32"),
 ("code", NB("c2")),
 ("md", "## 3. GPTQ, block by block"),
 ("code", NB("c3")),
 ("md", "## 4. AWQ on one layer"),
 ("code", NB("c4")),
 ("md", "## 5. llama.cpp's quantiser and a type it cannot give (Colab)"),
 ("code", NB("c5")),
 ("md", "## Try changing this\n\n- Run GPTQ with groups of 128 instead of 32. How many bits a weight do you save, and what does it cost in loss?\n- Quantise only the attention layers to 2 bits and leave the feed-forward layers at 4. Which part of the model is more sensitive?\n- Give `forward` a 4-bit key and value store (round each key and value as it is made). Does the loss change as it did in llama.cpp?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l74_yt.py"))

F = "../lessons/74-quantization/"
TERMS = [
 dict(id="gptq", name="GPTQ", also="post-training quantisation with second-order information", defn="A way of quantising a model's weights after training: round one input column at a time and change the columns not yet rounded so that the layer's output on real inputs changes as little as possible.",
      phys=f"On Lesson 32's model at 3 bits, rounding added {L('rtn-3') - F32:.3f} to the loss and GPTQ {L('gptq-3') - F32:.3f}; at 2 bits {L('rtn-2') - F32:.3f} against {L('gptq-2') - F32:.3f}.", first=(F + "#gptq", "Lesson 74 · 2 GPTQ"), rel=["quantisation", "awq", "calibration-set"]),
 dict(id="awq", name="AWQ", also="activation-aware weight quantisation", defn="A way of quantising weights that scales up the weights meeting large inputs before rounding, and divides those inputs by the same scale, so the weights that matter most lose least.",
      phys=f"On our model it changed little ({L('awq-3'):.4f} against {L('rtn-3'):.4f} at 3 bits), because no input channel was more than about three times the typical one.", first=(F + "#awq", "Lesson 74 · 3 AWQ"), rel=["gptq", "quantisation"]),
 dict(id="calibration-set", name="Calibration set", also="calibration data", defn="A small set of real inputs run through a model so that a quantisation method can see which inputs each layer actually gets; the result is shaped to fit it.",
      phys="128 sequences of 128 characters of training text were enough for GPTQ on our model.", first=(F + "#gptq", "Lesson 74 · 2 GPTQ"), rel=["gptq", "awq"]),
]
