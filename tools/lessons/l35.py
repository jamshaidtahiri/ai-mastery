"""Lesson 35 · Local inference: llama.cpp, GGUF and the KV cache.
Facts checked at source on 24 Dec 2026:
- GGUF spec (github.com/ggml-org/ggml, docs/gguf.md): magic "GGUF", version 3; header magic, version, tensor_count (u64),
  metadata_kv_count (u64); then metadata, tensor infos, padding to general.alignment (default 32), tensor data;
  general.architecture names the architecture, such as llama.
- llama-cpp-python 0.3.38 from PyPI, MIT licence (pip show). llama.cpp's own repository: MIT (Lesson 33).
- Block formats read from the course's own files: Q8_0 = 16-bit scale + 32 signed bytes (34 bytes, 8.5 bits a weight; scale = largest |w| / 127);
  Q4_0 = 16-bit scale + 16 bytes of 4-bit numbers (18 bytes, 4.5 bits; weight = scale * (n - 8); low halves are numbers 0-15, high halves 16-31).
  llama.cpp's quantiser said rows must divide by 32 (Q8_0, Q4_0) or 256 (K-quants), else it falls back.
- Qwen3-0.6B config (Lesson 34): 596,049,920 weights counted; keys and values 112 KiB a token in 16-bit (Lesson 31).
Experiment (course machine, /home/user/s6/l35): Lesson 32's model written as a Llama-type GGUF (to_gguf.py), run in llama.cpp through
llama-cpp-python; quantised with llama.cpp's own quantiser; bench.py and bench2.py. Results in l35_results.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, your_turn

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l35_results.json")))
FL = R["files"]
NB = lambda f: open(os.path.join(HERE, "l35_nb", f + ".py")).read().rstrip("\n")
mb = lambda b: f"{b / 1e6:.2f} MB"
rng = lambda xs, d=2: f"{min(xs):.{d}f} to {max(xs):.{d}f}"
bpw = lambda k: f"{8 * FL[k]['bytes'] / 800_000:.1f}"
on_ms = [1000 * x for x in R["cache_on_s"]]; off_ms = [1000 * x for x in R["cache_off_s"]]
bw = R["copy_GBps"][1:]

ROWS = [("F32, the original", "f32"), ("F16", "f16"), ("Q8_0", "q8_0"), ("Q4_0", "q4_0"), ("Q4_K_M asked for; got Q5_0, F16 and Q8_0", "q4_k_m")]
TABLE = "".join(f'<tr><td>{lab}</td><td class="num">{mb(FL[k]["bytes"])}</td><td class="num">{bpw(k)}</td><td class="num">{FL[k]["loss"]:.4f}</td><td class="num">{rng(FL[k]["tg_ms"])}</td></tr>' for lab, k in ROWS)

S = []
S.append(dict(id="why", toc="Why run it yourself", h2="Running a model on your own machine", body=f'''
  <p>Everything so far ran in Python or in this page’s JavaScript. Real deployments use an <b>inference runtime</b>: a program built only to run a trained model fast on the hardware in front of it. On laptops, desktops and small boards the open-source favourite is <b>llama.cpp</b> (MIT licence), written in C and C++, CPU first, with GPU support when there is one.</p>
  <p>Running locally means the text never leaves the machine, there is nothing to pay per word, and it works with no network at all. The price is that you choose the file, the precision and the memory yourself, which is what this lesson is about.</p>
  <p>A runtime does four jobs: read the model file, run the layers with fast arithmetic, keep the keys and values it has already worked out, and pick the next token. This lesson runs Lesson 32’s own model in llama.cpp, through its Python binding <code>llama-cpp-python</code> (version 0.3.38 from PyPI, MIT licence), so every number below is measured, not quoted.</p>
'''))

S.append(dict(id="gguf", toc="The GGUF file", h2="GGUF: one file that holds everything", body=f'''
  <p>llama.cpp reads models in <a href="{G}gguf">GGUF</a> files. One file carries the weights and everything needed to use them: the architecture, the sizes, the tokenizer and how each tensor is stored. Nothing else has to travel with it, which is exactly what an offline machine wants.</p>
  <h3>Worked example: our model as GGUF</h3>
  <p>Lesson 32’s block is the Llama block (RMSNorm, RoPE, SwiGLU, no biases), so we only renamed the tensors and wrote it as a Llama-type file. llama.cpp then wrote “No, my lord, I will stay the court of the course.” from “ROMEO:”, character for character what PyTorch writes. The GGUF specification lays the file out in five parts:</p>
  <ol>
   <li><b>Header:</b> the four letters <code>GGUF</code>, the version (3), the number of tensors (38) and of metadata entries (21).</li>
   <li><b>Metadata:</b> named values such as <code>general.architecture = llama</code>, <code>llama.block_count = 4</code> and the list of 65 tokens.</li>
   <li><b>Tensor table:</b> for each tensor, its name, shape, storage type and where its bytes start.</li>
   <li><b>Padding</b> up to a multiple of 32 bytes: our header and table take 4,263 bytes, so the weights start at byte 4,288.</li>
   <li><b>The weights,</b> one tensor after another.</li>
  </ol>
  <p>Because the table says where each tensor sits, llama.cpp can map the file straight into memory and read only what it needs, instead of copying it all first.</p>
'''))

S.append(dict(id="blocks", toc="Block formats", h2="How GGUF stores weights in 8 and 4 bits", body=f'''
  <p>Lesson 23 rounded weights to a few bits with one scale per row. GGUF’s common formats give a scale to every <b>block of 32 weights</b>, so one large weight only spoils the precision of its own block.</p>
  <h3>Worked example: Q8_0 and Q4_0, read from our files</h3>
  <ul>
   <li><b>Q8_0:</b> the scale is the block’s largest size divided by 127, stored as a 16-bit number (2 bytes), then 32 whole numbers from −127 to 127, one byte each. 2 + 32 = 34 bytes for 32 weights: 34 × 8 ÷ 32 = <b>8.5 bits a weight</b>. A weight is scale × number.</li>
   <li><b>Q4_0:</b> a 16-bit scale, then 32 numbers of 4 bits, two to a byte: 2 + 16 = 18 bytes, <b>4.5 bits a weight</b>. A weight is scale × (number − 8), so the 16 levels run from −8 to 7 times the scale.</li>
  </ul>
  <p>For the first block of our first query matrix, the largest weight is 0.3084 in size, so the Q8_0 scale is 0.3084 ÷ 127 = 0.00243. Decoded back, Q8_0 weights differ from the originals by 0.5% on average and Q4_0 by 8.4%.</p>
  <h3>Block size has to fit the rows</h3>
  <p>Blocks run along each row, so a row must divide into whole blocks. llama.cpp’s own quantiser told us so: our feed-forward “down” matrices have rows of 344 numbers, not a multiple of 32, so it kept them in 16-bit (F16). The better K-quant formats, such as Q4_K, use super-blocks of 256; our rows of 128 do not fit, so it fell back to Q5_0 (5.5 bits). Real models choose widths such as 1,024 and 3,072, which divide by 256.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="ours", toc="Measured", h2="Our model in five file types", body=f'''
  <p>We quantised the F32 file with llama.cpp’s own quantiser and ran each result on the course machine (four cores of an Intel Xeon at 2.10 GHz). The loss is the cross-entropy on 20 fixed windows of unseen Shakespeare, each predicting 127 characters, so it is not the same figure as Lesson 32’s random batches.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>file type</th><th>file size</th><th>bits a weight, overall</th><th>loss on unseen text</th><th>ms per new character</th></tr></thead><tbody>{TABLE}</tbody></table></div>
  <p class="small">Five timing runs each. Asked for Q4_K_M, llama.cpp’s quantiser wrote no 4-bit K blocks at all: our 128-wide rows fell back to Q5_0 (582,000 weights), the 344-wide down matrices to F16 (176,000), and the embedding table and two value matrices went to Q8_0. “Bits a weight” divides the whole file, metadata included, by the 800,000 weights.</p>
  <ul>
   <li><b>Size fell {FL["f32"]["bytes"] / FL["q4_0"]["bytes"]:.2f} times</b> from F32 to Q4_0, from {FL["f32"]["bytes"]:,} to {FL["q4_0"]["bytes"]:,} bytes. It is not the full 7 times, because the F16 down matrices and the norms stay large.</li>
   <li><b>The loss hardly moved:</b> {FL["f32"]["loss"]:.4f} in F32 and {FL["q4_0"]["loss"]:.4f} in Q4_0. Q4_0’s greedy text changed after 32 characters, “countenance” instead of “court of the course”: same quality, a different path.</li>
   <li><b>Speed did not change</b> on a model this small: every type wrote a character in {rng([v for k in FL for v in FL[k]["tg_ms"]])} ms. Section 8 explains why that changes for real models.</li>
  </ul>
'''))

S.append(dict(id="lab", toc="GGUF and cache lab", h2="Try it: open a GGUF file, then time the cache", body='''
  <p>Two of the course’s GGUF files sit beside this page. The reader below follows the specification byte by byte in JavaScript, like llama.cpp does when it loads a file.</p>
  <div class="btns" id="gfile" role="group" aria-label="File"><button data-f="charlm-q8_0.gguf" aria-pressed="true">Q8_0 file</button><button data-f="charlm-q4_0.gguf" aria-pressed="false">Q4_0 file</button></div>
  <div class="res" id="gres" aria-live="polite"></div>
  <pre id="gout" style="white-space:pre;overflow:auto;min-height:12em;max-height:26em;font:12px/1.5 var(--f-mono)">Loading…</pre>
  <h3>The key-value cache, timed in your browser</h3>
  <p>Lesson 32’s model writes 40 characters twice: once keeping its keys and values, once throwing them away and reading the whole text again before every character. The text comes out the same; the time does not.</p>
  <p class="btns"><button type="button" class="am-btn pri" id="kgo" disabled>Loading the model…</button></p>
  <div class="res" id="kres" aria-live="polite"></div>
  <ol class="try">
   <li>Compare the two files’ tensor tables: which tensors are not Q4_0 in the Q4_0 file, and why?</li>
   <li>Press the timing button twice; the first run also warms up the browser.</li>
  </ol>
'''))

STEPS = stepper_html("kvsteps", "Worked example: writing three characters with the cache",
    "The model has read “ROMEO:” and writes on. Press Play, or use Back and Next.",
    "Step-through of the key-value cache: the prompt is read once in a batch, its keys and values are kept, and each new character adds one key and value and reads all the kept ones")

S.append(dict(id="kv", toc="The KV cache", h2="The key-value cache", body=f'''
  <p>Attention (Lesson 28) compares the newest query with the keys of every earlier position and mixes their values. The keys and values of earlier positions never change, so a runtime keeps them: the <a href="{G}kv-cache">key-value cache</a>. Each new character then runs the model for one position only.</p>
  {STEPS}
  <h3>What it saves</h3>
  <p>Without the cache, writing 100 characters after a 20-character prompt pushes 20 + 21 + … + 119 = 6,950 positions through the model; with it, 120. llama.cpp on the course machine:</p>
  <ul>
   <li><b>With the cache:</b> {rng(on_ms, 1)} ms for the 100 characters.</li>
   <li><b>Without it:</b> {rng(off_ms, 0)} ms, about {round(sum(off_ms) / sum(on_ms))} times as long, though 58 times as many positions. Re-reading is done in batches, which is far cheaper per position than one at a time.</li>
   <li><b>Reading against writing:</b> a 120-character prompt took {rng(FL["f16"]["pp_ms"], 1)} ms in one batch, about 0.05 ms a character; writing took about 0.28 ms a character. That is why a long prompt appears quickly and the answer arrives one token at a time.</li>
  </ul>
  <h3>What it costs</h3>
  <p>The cache holds a key and a value per position, per layer, per key-value head. For our model llama.cpp reported {R["kv_f16_mib"]:.2f} MiB for {R["kv_cells"]} positions in 16-bit, which is 2 × 4 layers × 128 numbers × 2 bytes per position.</p>
  <p>It can store the cache in Q8_0 too: {R["kv_q8_mib"]:.2f} MiB, and the loss went from {R["kv_f16"]:.4f} to {R["kv_q8_0"]:.4f}. For Qwen3-0.6B the cache is 112 KiB a token in 16-bit, 3.5 GiB at its full 32,768 tokens: on a small machine, the window you allow decides the memory as much as the weights do.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="real", toc="Real open models", h2="Real open models on this machine", body=f'''
  <div class="note"><p><b>Measurements of real open models will be added here.</b> This machine cannot download model files yet. Once it can, this section gets the same table as section 4 for Qwen3-0.6B in GGUF: size, loss, prompt speed and writing speed in F16, Q8_0 and Q4_K_M.</p></div>
  <p>Until then, here is what the numbers above predict, worked out rather than measured. Writing one token reads every weight once, so a machine cannot write faster than its memory can deliver the whole model. The course machine copied memory at {min(bw):.1f} to {max(bw):.1f} GB/s in four runs.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>Qwen3-0.6B stored as</th><th>weights to read per token</th><th>most tokens a second, at 20 GB/s</th></tr></thead><tbody>
   <tr><td>F16, 16 bits</td><td class="num">about 1.19 GB</td><td class="num">about 17</td></tr>
   <tr><td>Q8_0, 8.5 bits</td><td class="num">about 0.63 GB</td><td class="num">about 32</td></tr>
   <tr><td>Q4_0, 4.5 bits</td><td class="num">about 0.34 GB</td><td class="num">about 60</td></tr>
  </tbody></table></div>
  <p class="small">596 million weights, counted from the model’s configuration in Lesson 34. Real speeds come in below these limits.</p>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: what decides speed on a small machine", body=f'''
  <ul>
   <li><b>Memory speed, for writing.</b> Each new token reads the whole model, so tokens a second are at most memory speed ÷ model size. Halving the bits roughly doubles that limit, which is why 4-bit files are the norm on laptops and boards. Our 3 MB model fits in the processor’s own caches (8 MiB of level-2 cache on this machine), so this limit never showed up in section 4.</li>
   <li><b>Arithmetic, for reading.</b> A prompt is read in batches, where many positions share each weight once it has been loaded, so reading is limited by how fast the processor multiplies.</li>
   <li><b>The window, for memory.</b> Weights plus the cache for the longest text you allow. Set the context no longer than the job needs.</li>
   <li><b>Your board will differ.</b> These figures come from one cloud machine with four cores. A Raspberry Pi or a Jetson has different memory speed and arithmetic, so measure there with the notebook’s timing cell before you plan around a number.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where local inference is used", body='''
  <div class="cards">
   <div class="card"><h3>Private assistants</h3><p>A company runs an open model on its own server so that contracts, patient notes or source code never leave the building.</p></div>
   <div class="card"><h3>Laptops in the field</h3><p>An engineer on a site with no signal asks a 4-bit model about a manual stored on the same laptop.</p></div>
   <div class="card"><h3>Air-gapped systems</h3><p>Secure networks with no internet link carry one checked GGUF file across, and nothing else is needed to run it.</p></div>
   <div class="card"><h3>Robots and drones</h3><p>A small board runs a small model next to its sensors, so a command is understood even when the radio link drops.</p></div>
  </div>
'''))

S.append(dict(id="further", toc="Bytes on disk", num=False, fold=True, h2="Why the bits add up the way they do", body=f'''
  <p>Our Q4_0 file holds 24 matrices in Q4_0 at 4.5 bits, the token table in Q8_0 at 8.5 bits, four down matrices in F16 at 16 bits and nine norm vectors in F32 at 32 bits, plus 4,288 bytes of header, metadata and padding, and a few bytes more that start each tensor on a 32-byte boundary: {FL["q4_0"]["bytes"]:,} bytes on disk in all.</p>
  <p>On a real model, almost all the bytes are the big matrices, so the file size is very close to weights × bits ÷ 8.</p>
'''))

ROUTE = [("The idea", "Sections 1–3 · running locally, the GGUF file, block formats", ["why", "gguf", "blocks"]),
         ("The evidence", "Sections 4–6 · five file types, the lab, the key-value cache", ["ours", "lab", "kv"]),
         ("Real machines", "Sections 7–8 · real models and what decides speed", ["real", "edge"]),
         ("Use it and prove it", "Section 9, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A Q8_0 block stores 32 weights in 34 bytes. How many bits is that per weight?", ["8 bits", "8.5 bits", "10.6 bits", "34 bits"], 1, "34 bytes are 272 bits; 272 ÷ 32 = 8.5. The extra half bit is the block’s 16-bit scale, shared by 32 weights.",
   ["The 16-bit scale adds half a bit to every weight.", None, "That divides by 26 instead of 32.", "That is the block’s size in bytes, not bits per weight."]],
  ["Why did llama.cpp keep our 344-wide down matrices in 16-bit when we asked for Q4_0?", ["16-bit is always more accurate", "344 does not divide into blocks of 32", "Down matrices are never quantised", "The file would have been too large otherwise"], 1, "Blocks run along each row; 344 = 10 × 32 + 24 leaves a part-block, so the quantiser fell back to F16.",
   ["Accuracy was not the reason; the shape was.", None, "Real models quantise them; their widths divide by 32.", "Keeping 16-bit made the file larger, not smaller."]],
 ],
 "q2": [
  ["What does the key-value cache keep?", ["The weights of the model in memory", "The keys and values of earlier positions", "The text the model wrote last time, ready to show again", "The probabilities of every token"], 1, "Earlier positions’ keys and values never change, so they are kept and each new token is computed once.",
   ["The weights are loaded anyway; the cache is extra.", None, "It keeps numbers from inside the layers, not text.", "Probabilities are recomputed for each new token."]],
  ["Without the cache, llama.cpp read 58 times as many positions but took only about 14 times as long. Why?", ["The cache was never really switched off during that run", "Re-reading runs in batches, which is cheaper per position", "The model skips positions it has seen", "The timer was wrong"], 1, "A batch shares each loaded weight across many positions, so a position costs far less than when written one at a time.",
   ["The text came out the same, and the time rose 14 times.", None, "Without the cache every position goes through again.", "Five runs agreed."]],
 ],
 "final": [
  ["What does a GGUF file hold besides the weights?", ["Nothing else at all", "The architecture, the sizes and the tokenizer", "The training data the model learned from", "A copy of llama.cpp itself"], 1, "Metadata in the file names the architecture, its sizes and the token list, so the file alone is enough to run the model.",
   ["Our file has 21 metadata entries.", None, "Training data is not stored in the model file.", "The runtime is a separate program."]],
  ["Why does GGUF pad the start of the weights to a multiple of 32 bytes?", ["To make the file look larger", "So tensors start at aligned addresses for fast reading", "To store the scales of each block", "Because the tokenizer needs exactly 32 bytes"], 1, "Aligned data can be mapped straight into memory and read efficiently; the default alignment is 32.",
   ["Padding is a few bytes at most.", None, "Scales sit inside each block.", "The tokenizer is in the metadata."]],
  ["A Q4_0 weight is stored as the number 3 with block scale 0.02. What is the weight?", ["0.06", "−0.10", "0.10", "−0.06"], 1, "Q4_0 subtracts 8 first: 0.02 × (3 − 8) = −0.10.",
   ["That forgets to subtract 8.", None, "The sign is negative: 3 − 8 = −5.", "That uses 3 − 5, not 3 − 8."]],
  ["In our measurements, what did Q4_0 change most compared with F32?", ["The loss on unseen text, by a lot", "The file size", "The speed per character", "The text written for every prompt"], 1, f"The file fell from {mb(FL['f32']['bytes'])} to {mb(FL['q4_0']['bytes'])}; the loss and the speed barely changed.",
   [f"It went from {FL['f32']['loss']:.4f} to {FL['q4_0']['loss']:.4f}.", None, f"Every type took {rng([v for k in FL for v in FL[k]['tg_ms']])} ms a character.", "The greedy text changed only after 32 characters."]],
  ["Why does a long prompt appear quickly while the answer arrives slowly?", ["The prompt is cached in advance", "Reading a prompt is batched; writing is one token at a time", "Answers are written by a larger and slower model", "The answer is checked by a grammar"], 1, "A batch of prompt positions shares each weight read; each new token needs a full pass of its own.",
   ["Nothing is cached before the prompt arrives.", None, "The same model reads and writes.", "Grammars add little time (Lesson 33)."]],
  ["A machine moves 20 GB/s and a model’s weights are 0.5 GB. At most about how many tokens a second can it write?", ["10", "40", "100", "1,000"], 1, "Each token reads every weight once: 20 ÷ 0.5 = 40 tokens a second at most.",
   ["That divides by 2 GB.", None, "That would need 5 times the memory speed.", "Far beyond what the memory can deliver."]],
  ["What did storing the cache in Q8_0 do for our model?", ["Doubled the loss", "Nearly halved the cache memory with no real change in loss", "Made the weights themselves smaller, like a Q4_0 file does", "Stopped the model from running"], 1, f"{R['kv_f16_mib']:.2f} MiB became {R['kv_q8_mib']:.2f} MiB; the loss moved from {R['kv_f16']:.4f} to {R['kv_q8_0']:.4f}.",
   ["The loss changed in the fourth decimal place.", None, "The cache type does not touch the weights.", "It ran and wrote the same text."]],
  ["You plan to run a model on a Raspberry Pi. What should you do with this lesson’s speed figures?", ["Use them as they are", "Measure on the Pi itself before planning", "Halve them for safety, since boards are slower than clouds", "Ignore memory speed"], 1, "Speeds depend on the machine’s memory and arithmetic; these came from one cloud machine.",
   ["They came from a different machine.", None, "A guess is no better than a measurement.", "Memory speed is the main limit for writing."]],
 ],
}

STEPSJS = r'''
const KS=[['Read the prompt','“ROMEO:\n” goes through the model in one batch: 7 positions at once.','7 positions, one pass'],
 ['Keep keys and values','Each layer keeps the 7 keys and 7 values it computed.','cache: 7 positions'],
 ['Write “N”','Only the newest position runs: its query meets the 7 kept keys, and it adds its own key and value.','1 position, reads 7 kept'],
 ['Write “o”','Again one position: its query meets 8 kept keys.','cache: 9 positions'],
 ['Write “,”','One more position, 9 kept keys read. Without the cache this step would push all 10 positions through again.','1 position, reads 9 kept'],
 ['The bill','Three characters: 7 + 1 + 1 + 1 = 10 positions with the cache, against 7 + 8 + 9 + 10 = 34 without.','10 vs 34 positions']];
function kbox(x,y,w,t,on,dim){return `<rect x="${x}" y="${y}" width="${w}" height="26" rx="4" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':'var(--line)'};opacity:${dim?0.35:1}"/><text x="${x+w/2}" y="${y+17}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink);opacity:${dim?0.35:1}">${t}</text>`}
function drawKV(st){let h='';const ch=['R','O','M','E','O',':','↵','N','o',','],n=st<1?7:Math.min(10,7+Math.max(0,st-1));
 h+=`<text x="10" y="22" style="font:12px var(--f-body);fill:var(--mute)">positions</text>`;
 for(let i=0;i<10;i++){const shown=i<n,cur=(st===0&&i<7)||(st>=2&&st<=4&&i===st+5);h+=kbox(10+i*40,30,34,ch[i],cur,!shown)}
 h+=`<text x="10" y="92" style="font:12px var(--f-body);fill:var(--mute)">kept keys and values (each layer)</text>`;
 const kept=st===0?0:Math.min(10,st<2?7:6+st);for(let i=0;i<10;i++)h+=kbox(10+i*40,100,34,'k,v',st>=1&&i<kept&&i===kept-1&&st>=2,i>=kept);
 if(st>=2&&st<=4){const q=st+5;h+=`<text x="${10+q*40+17}" y="160" text-anchor="middle" style="font:700 12px var(--f-body);fill:var(--hot)">query</text>`;for(let i=0;i<q;i++)h+=`<line x1="${10+q*40+17}" y1="148" x2="${10+i*40+17}" y2="128" style="stroke:var(--hot);stroke-width:1;opacity:.5"/>`}
 if(st===5)h+=`<text x="10" y="200" style="font:600 14px var(--f-body);fill:var(--ink)">with the cache: 10 positions · without: 34</text>`;
 return h}
AM.stepper('kvsteps',{steps:KS,draw:drawKV});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
@@GGUF@@
@@CLM@@
function fmtv(v){if(Array.isArray(v))return '['+v.slice(0,6).map(x=>typeof x==='string'?JSON.stringify(x):(typeof x==='number'&&!Number.isInteger(x)?x.toFixed(2):x)).join(', ')+(v.length>6?', … '+v.length+' in all':'')+']';if(typeof v==='number'&&!Number.isInteger(v))return v.toPrecision(6);return JSON.stringify(v)}
async function show(f){$('gout').textContent='Loading '+f+'…';try{const b=await (await fetch(f)).arrayBuffer(),r=GGUF.read(b);
 const hex=[...new Uint8Array(b,0,24)].map(x=>x.toString(16).padStart(2,'0')).join(' ');
 let s=`first 24 bytes: ${hex}\n  "GGUF" | version ${r.version} | ${r.nt} tensors | ${r.nkv} metadata entries\n\nmetadata\n`;
 for(const [k,t,v] of r.kv)s+=`  ${k.padEnd(40)} ${fmtv(v)}\n`;
 s+=`\nheader, metadata and table end at byte ${r.headerBytes.toLocaleString('en')}; weights start at byte ${r.dataStart.toLocaleString('en')}\n\ntensors\n`;
 for(const t of r.tensors)s+=`  ${t.name.padEnd(24)} ${('['+t.dims.join(', ')+']').padEnd(12)} ${t.type.padEnd(5)} ${String(t.bytes).padStart(7)} bytes  ${(8*t.bytes/t.n).toFixed(1).padStart(4)} bits each\n`;
 $('gout').textContent=s;const cnt={};r.tensors.forEach(t=>cnt[t.type]=(cnt[t.type]||0)+1);
 const sum=r.tensors.reduce((a,t)=>a+t.bytes,0);
 $('gres').innerHTML=`<div><span>File size</span><b class="num">${r.total.toLocaleString('en')} B</b></div><div><span>Weights</span><b class="num">${sum.toLocaleString('en')} B</b></div><div><span>Tensor types</span><b class="num">${Object.entries(cnt).map(([k,v])=>v+' '+k).join(', ')}</b></div>`}
 catch(e){$('gout').textContent='The file could not be read ('+(e&&e.message||e)+'). Reload the page to try again.'}}
document.querySelectorAll('#gfile button').forEach(b=>b.onclick=()=>{document.querySelectorAll('#gfile button').forEach(x=>x.setAttribute('aria-pressed',x===b));show(b.dataset.f)});
show('charlm-q8_0.gguf');
let LM=null;const P="ROMEO:\nWhat light through yonder";
function am(lg){let b=0;for(let j=1;j<lg.length;j++)if(lg[j]>lg[b])b=j;return b}
$('kgo').onclick=async()=>{if(!LM)return;$('kgo').disabled=true;$('kres').innerHTML='<div><span>Timing</span><b class="num">…</b></div>';await new Promise(r=>setTimeout(r,30));
 let t=performance.now(),lg=CLM.prime(LM,P).lg,a='';for(let i=0;i<40;i++){const k=am(lg);a+=LM.chars[k];lg=CLM.step(LM,k)}const on=performance.now()-t;
 await new Promise(r=>setTimeout(r,0));t=performance.now();let b='';for(let i=0;i<40;i++){b+=LM.chars[am(CLM.prime(LM,P+b).lg)]}const off=performance.now()-t;
 $('kres').innerHTML=`<div><span>With the cache</span><b class="num">${on.toFixed(0)} ms</b></div><div><span>Without it</span><b class="num">${off.toFixed(0)} ms</b></div><div><span>Same text</span><b class="num">${a===b?'yes':'no'} · ${(off/on).toFixed(0)}×</b></div>`;$('kgo').disabled=false};
CLM.load('../32-llm/charlm.bin').then(m=>{LM=m;$('kgo').disabled=false;$('kgo').textContent='Time 40 characters'}).catch(e=>{$('kgo').textContent='The model did not load'});
'''
LABJS = LABJS.replace("@@GGUF@@", open(os.path.join(HERE, "l35_gguf.js")).read()).replace("@@CLM@@", open(os.path.join(HERE, "l32_clm.js")).read())

LESSON = dict(
    num=35, slug="35-local-inference", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="localinf",
    title="Local inference: llama.cpp, GGUF and the KV cache", short="Local inference",
    lede="Run a model the way real deployments do. You will put Lesson 32’s model into llama.cpp as a GGUF file, open that file byte by byte, store its weights in 8 and 4 bits, time the key-value cache, and work out what limits speed on a small machine.",
    minutes=50, needs="needs Lessons 23 and 32",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-35-local-inference.ipynb",
    nb_note="Notebook sections 1 to 4 and 6 (its own numbering, not the page’s) run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Notebook section 5 runs llama.cpp itself and needs <code>pip install llama-cpp-python</code>, so run it in Colab or on your own computer. The two GGUF files sit in <code>data/</code>; Colab fetches them once.",
    nb_intro="Now take a GGUF file apart. The notebook reads the header, metadata and tensor table with nothing but Python’s struct module, decodes Q8_0 and Q4_0 blocks by hand, counts what the key-value cache saves and costs, and, with llama.cpp installed, times the cache for real.",
    keyterms=[("gguf", "GGUF"), ("kv-cache", "key-value cache"), ("block-quantisation", "block quantisation"), ("quantisation", "quantisation")],
    prev=("Lesson 34 · LoRA and QLoRA", "Fine-tune a model cheaply.", "../34-lora/"),
    next=("Lesson 36 · Vision Transformer", "Attention for images.", "../36-vit/"),
    next_text="Next, Lesson 36: the transformer reads images too. Cut a picture into patches, treat each patch as a token, and train a small Vision Transformer.",
    read='<a href="../../sources/#src-aie">Huyen, AI Engineering</a>, chapter 9, Inference Optimization. The file format: the <a href="https://github.com/ggml-org/ggml/blob/master/docs/gguf.md">GGUF specification</a> in the ggml repository. The runtime: <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a> (MIT licence) and its Python binding <a href="https://pypi.org/project/llama-cpp-python/">llama-cpp-python</a> (MIT licence).',
)

CHEAT = dict(
    lede="A runtime reads a GGUF file, runs the layers, keeps keys and values, and picks tokens. Prints on one sheet.",
    key_aria="bits per weight equals 8 times bytes per block divided by weights per block; tokens per second at most memory speed divided by model bytes",
    key=[(None, "bits = 8 × bytes ÷ weights in block", "Block formats", "Q8_0 8.5 · Q4_0 4.5"), ("speed", "tokens/s ≤ memory GB/s ÷ model GB", "Writing", "reading prompts is batched")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>One <a href="../../../glossary/#gguf">GGUF</a> file holds a model and its tokenizer; <a href="../../../glossary/#block-quantisation">block formats</a> store weights in 8 or 4 bits; the <a href="../../../glossary/#kv-cache">key-value cache</a> means each new token runs one position only.</p>'),
     dict(h="GGUF, in order", body='<ul><li>"GGUF", version, counts</li><li>metadata (architecture, sizes, tokens)</li><li>tensor table (name, shape, type, where)</li><li>padding to 32 bytes</li><li>weights</li></ul>'),
     dict(h="Measured, our model", body=f'<table><tr><td>F32</td><td class="eq">{mb(FL["f32"]["bytes"])}, loss {FL["f32"]["loss"]:.3f}</td></tr><tr><td>Q8_0</td><td class="eq">{mb(FL["q8_0"]["bytes"])}, loss {FL["q8_0"]["loss"]:.3f}</td></tr><tr><td>Q4_0</td><td class="eq">{mb(FL["q4_0"]["bytes"])}, loss {FL["q4_0"]["loss"]:.3f}</td></tr></table>'),
     dict(h="Key-value cache", body=f'<table><tr><td>100 chars, cache on</td><td class="eq">{rng(on_ms, 0)} ms</td></tr><tr><td>cache off</td><td class="eq">{rng(off_ms, 0)} ms</td></tr><tr><td>memory, 16-bit</td><td class="eq">2 × layers × kv heads × head size × 2 B per token</td></tr></table>'),
     dict(h="Block rules", body='<ul><li>Q8_0, Q4_0: rows divide by 32</li><li>K-quants: rows divide by 256</li><li>otherwise llama.cpp falls back</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>from llama_cpp import Llama\nllm = Llama(model_path="model-q4_0.gguf", n_ctx=2048, n_threads=4)\nprint(llm("ROMEO:\\n", max_tokens=50)["choices"][0]["text"])</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Most of it is plain Python and NumPy and runs in the browser lab; "
          "section 5 needs llama-cpp-python (Colab or your own computer). It reads the course’s two GGUF files from <code>data/</code>.")

NOTEBOOK = [
 ("md", "## 0. Setup: the course's GGUF files\n\nLesson 32's model, written as a Llama-type GGUF and quantised by llama.cpp into Q8_0 and Q4_0."),
 ("code", NB("c1")),
 ("md", "## 1. Read a GGUF file by hand\n\nThe header, the metadata and the tensor table, read field by field with Python's `struct` module, in the order the GGUF specification gives."),
 ("code", NB("c2")),
]
NOTEBOOK += your_turn(1, "bits per weight",
    "A block format stores a fixed number of weights in a fixed number of bytes. Complete `bits_per_weight`.",
    NB("yt1"), NB("yt1c"), NB("yt1a"))
NOTEBOOK += [
 ("md", "## 2. Decode the blocks\n\nQ8_0 first: a 16-bit scale and 32 signed bytes per block."),
 ("code", NB("c3")),
]
NOTEBOOK += your_turn(2, "decode Q4_0",
    "Two 4-bit numbers share each byte. Fill in the two lines that split the bytes into their low and high halves, then compare with the 8-bit copy.",
    NB("yt2"), NB("yt2c"), NB("yt2a"))
NOTEBOOK += [
 ("md", "Not every tensor in the 'Q4_0' file is Q4_0: rows that do not divide into blocks of 32 stay in 16-bit."),
 ("code", NB("c4")),
 ("md", "## 3. What the key-value cache saves\n\nCounting the positions that go through the model, with and without the cache."),
 ("code", NB("c5")),
 ("md", "## 4. What the cache costs"),
]
NOTEBOOK += your_turn(3, "size of the cache",
    "Each position keeps a key and a value in every layer and every key-value head. Complete `kv_bytes`; the check compares it with what llama.cpp reported for the course model.",
    NB("yt3"), NB("yt3c"), NB("yt3a"))
NOTEBOOK += [
 ("md", "## 5. llama.cpp itself (needs llama-cpp-python)\n\nThe Q4_0 file in llama.cpp, writing 100 characters with the cache and again without it. Installing compiles llama.cpp, which takes a few minutes the first time."),
 ("code", NB("c6")),
 ("md", "## 6. Edge corner: your machine's speed limit\n\nWriting a token reads every weight once, so memory speed sets a ceiling. Measure yours, then work out the ceiling for Qwen3-0.6B."),
 ("code", NB("c7")),
 ("md", "## Try changing this\n\n- In section 1, print every metadata key of the Q8_0 file. Which ones would you need to rebuild the model?\n- In section 3, try a 4,000-character prompt and a 500-character answer.\n- In section 6, run the cell on another computer or a small board and compare the ceilings."),
]
F = "../lessons/35-local-inference/"
TERMS = [
 dict(id="gguf", name="GGUF", also="GGUF file", defn="The single-file model format read by llama.cpp: a header, named metadata (architecture, sizes, tokenizer), a table of tensors with their storage types and positions, padding to an aligned boundary, then the weights.",
      phys="The course’s Q4_0 file holds 38 tensors and 21 metadata entries in 715,616 bytes; its weights start at byte 4,288.", first=(F + "#gguf", "Lesson 35 · 2 The GGUF file"), rel=["block-quantisation", "kv-cache"]),
 dict(id="block-quantisation", name="Block quantisation", also="Q8_0, Q4_0, K-quants", defn="Storing weights in a few bits with one scale for each small block of them, usually 32, so a single large weight only coarsens its own block. Bits per weight = 8 × bytes per block ÷ weights per block.",
      phys="Q8_0 keeps 32 weights in 34 bytes (8.5 bits each); Q4_0 in 18 bytes (4.5 bits). The course model’s Q4_0 weights sit within about 8% of the originals.", first=(F + "#blocks", "Lesson 35 · 3 Block formats"), rel=["quantisation", "gguf"]),
 dict(id="kv-cache", name="Key-value cache", also="KV cache", defn="The keys and values of earlier positions, kept by a runtime so that each new token runs the model for one position only and reads the kept ones in attention.",
      phys=f"In llama.cpp, the course model wrote 100 characters in {rng(on_ms, 0)} ms with the cache and {rng(off_ms, 0)} ms without it. Qwen3-0.6B keeps 112 KiB per token in 16-bit.", first=(F + "#kv", "Lesson 35 · 6 The KV cache"), rel=["attention", "gguf"]),
]
