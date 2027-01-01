"""Lesson 75 · Edge hardware budgets.
Sources opened on 29 Dec 2026: Raspberry Pi 5 product page: Broadcom BCM2712 2.4GHz quad-core 64-bit Arm Cortex-A76; LPDDR4X-4267 SDRAM
(1, 2, 4, 8 and 16 GB); 5V/5A DC power via USB-C; memory bandwidth not stated on the product page. Raspberry Pi's launch post (Sep 2023): "a 32-bit LPDDR4X SDRAM subsystem, running at 4267MT/s", so 4267e6 x 4 bytes = 17.1 GB/s theoretical peak (our arithmetic). NVIDIA Jetson Orin Nano Super Developer Kit page: 67 INT8
TOPS; Ampere GPU with 1024 CUDA cores and 32 tensor cores; 6-core Arm Cortex-A78AE; 8GB 128-bit LPDDR5 102 GB/s; 7W to 25W.
Experiment (Intel Xeon 2.10 GHz, 4 cores, llama-cpp-python 0.3.38, l75_ref.py; results l75_results.json): a Llama-type GGUF with random
weights and the shape of a small model (308,347,904 weights; 1,024 wide, 24 layers, 16 heads; 96 KiB of keys and values a token at 16 bits),
quantised by llama.cpp; 5 rounds in shuffled order, medians. Memory read (sum of 400 MB): 16.5 GB/s with 1 thread, 54.1 with 4. Generation
with 4 threads: F16 616,911,456 bytes 38.9 tokens/s; Q8_0 327,835,328 bytes 71.2; Q4_K_M 185,843,680 bytes 78.1; Q4_0 173,678,560 bytes 131.4.
Prompt (256 tokens at once), 4 threads: 328.7 / 773.7 / 702.9 / 722.0 tokens/s. Peak memory of the process (no mmap): F16 691 / 836 MiB at
contexts 512 / 2,048; Q8_0 452 / 597; Q4_0 268 / 413; Python with llama_cpp loaded 41 MiB."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l75_results.json")))
B, M, MD, BD = R["bench"], R["mem"]["runs"], R["model"], R["boards"]
FI = B["files"]
def gbs(n, th=4): return FI[n]["bytes"] / 1e9 * FI[n]["tg"][str(th)]
RD1, RD4 = B["read_GBps_1"], B["read_GBps_4"]
EFF = sum(gbs(n) for n in ("f16", "q8_0", "q4_0")) / 3 / RD4
PI, OR = BD["Raspberry Pi 5"], BD["Jetson Orin Nano Super"]
def NB(n): return open(os.path.join(HERE, "l75_nb", n + ".py"), encoding="utf-8").read()
def mib(k): return M[k] / 1024
QW_W = 596e6 * 4.5 / 8   # Qwen3-0.6B at Q4_0's 4.5 bits a weight, bytes

S = []
S.append(dict(id="why", toc="Two budgets", h2="Two budgets: memory and memory speed", body=f'''
  <p>A small board has two limits that decide which model it can run. <b>Memory</b> decides whether the model fits at all. <b>Memory speed</b>, called <a href="{G}memory-bandwidth">memory bandwidth</a>, decides how fast it answers. Compute, the number of sums a second, matters less than you would think, for a reason this lesson measures.</p>
  <p>Think of a cook who must walk to the store room for every ingredient of every dish. A faster cook does not help if the walk takes most of the time. To write one token, a language model must read <b>every weight once</b>: hundreds of millions of numbers, carried from memory to the processor. The multiplying is quick; the carrying is slow.</p>
  <h3>The sum, once</h3>
  <p>A model with 600 million weights at 4.5 bits a weight is 600 × 10⁶ × 4.5 / 8 ≈ 338 MB. A board that can read 34 GB a second could, at best, read those weights 34,000 / 338 ≈ 100 times a second: at most about 100 tokens a second, whatever its processor. Halve the bits and you double that ceiling; that is the main reason edge models are quantised (Lesson 74).</p>
  {{STEPS}}
'''))

STEPS = stepper_html("bsteps", "Worked example: will it fit, and how fast?",
    "Qwen3-0.6B on a board with 8 GB and 102 GB/s. Press Play, or use Back and Next.",
    "Step-through of a memory and speed budget for a small model on a board", viewbox="0 0 460 280")

def trow(n, label):
    v = FI[n]; return f'<tr><td>{label}</td><td class="num">{v["bytes"] / 1e6:,.0f}</td><td class="num">{v["tg"]["4"]:.1f}</td><td class="num">{gbs(n):.1f}</td><td class="num">{v["pp"]["4"]:.0f}</td></tr>'
S.append(dict(id="speed", toc="What sets speed", h2="Measured: speed follows the size of the file", body=f'''
  <p>We built a Llama-type model with the shape of a small real one, {MD["weights"] / 1e6:.0f} million weights, filled them with random numbers, and let llama.cpp quantise it. The text it writes is nonsense, but its speed is real, because speed does not depend on the values. Then we timed it on this Intel Xeon 2.10 GHz with 4 threads, 5 rounds in shuffled order. This machine reads memory at {RD1} GB/s with one thread and {RD4} GB/s with four.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>file</th><th>MB</th><th>tokens a second, writing</th><th>GB read a second (MB × tokens)</th><th>tokens a second, reading a prompt</th></tr></thead><tbody>
   {trow("f16", "16-bit (F16)")}{trow("q8_0", "8-bit (Q8_0)")}{trow("q4_k_m", "4-bit (Q4_K_M)")}{trow("q4_0", "4-bit (Q4_0)")}
  </tbody></table></div>
  <ul>
   <li><b>Writing speed is set by bytes.</b> F16, Q8_0 and Q4_0 all read about {gbs("q8_0"):.0f} GB a second, so halving the file nearly doubled the speed: {FI["f16"]["tg"]["4"]:.0f}, {FI["q8_0"]["tg"]["4"]:.0f} and {FI["q4_0"]["tg"]["4"]:.0f} tokens a second. That is about {EFF * 100:.0f}% of what this machine can read, a fair rule of thumb for a processor.</li>
   <li><b>Q4_K_M was slower than Q4_0</b> although it is almost the same size: its blocks take more work to unpack, so on this processor it ran out of compute before memory. On another board the order can change. Measure.</li>
   <li><b>Reading a prompt is different.</b> Then all 256 tokens use each weight while it is in the processor, so it ran about 5 to 11 times faster than writing ({FI["q4_0"]["pp"]["4"] / FI["q4_0"]["tg"]["4"]:.1f} times for Q4_0, {FI["q8_0"]["pp"]["4"] / FI["q8_0"]["tg"]["4"]:.1f} for Q8_0), and the bits matter much less. Here compute is the limit.</li>
  </ul>
  {quizbox("q1")}
'''))

S.append(dict(id="memory", toc="What fits", h2="Measured: what fits in memory", body=f'''
  <p>The memory a model needs is its weights, plus its <a href="{G}kv-cache">key-value cache</a>, which grows with every token of context, plus the program around it. We measured the peak memory of the whole process, with the file loaded into memory:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>file</th><th>context 512</th><th>context 2,048</th></tr></thead><tbody>
   {"".join(f'<tr><td>{l}</td><td class="num">{mib(k + " ctx 512"):.0f} MiB</td><td class="num">{mib(k + " ctx 2048"):.0f} MiB</td></tr>' for k, l in (("f16", "16-bit"), ("q8_0", "8-bit"), ("q4_0", "4-bit")))}
  </tbody></table></div>
  <ul>
   <li><b>The cache is the same size whatever the weights.</b> Going from 512 to 2,048 tokens added {mib("q4_0 ctx 2048") - mib("q4_0 ctx 512"):.0f} MiB in every row: 1,536 tokens × {MD["kv_kib_token_f16"]} KiB, exactly what the model’s shape predicts (2 × 24 layers × 1,024 numbers × 2 bytes a token).</li>
   <li><b>Weights shrink with bits.</b> The 4-bit process at 512 tokens took {mib("q4_0 ctx 512"):.0f} MiB, the 16-bit one {mib("f16 ctx 512"):.0f} MiB.</li>
   <li><b>The program costs something too.</b> Python with llama.cpp loaded took {R["mem"]["python_and_llama_cpp_kib"] / 1024:.0f} MiB before any model, and llama.cpp keeps working buffers beside the cache. Leave room for the operating system and the rest of your agent.</li>
  </ul>
  <p>So the budget is: <b>memory ≈ weights + tokens × cache per token + program</b>, and <b>writing speed ≤ bandwidth ÷ bytes of weights</b>.</p>
'''))

S.append(dict(id="boards", toc="Two boards", h2="Two boards, by their makers’ numbers", body=f'''
  <p>We did not have either board, so these are their makers’ figures and our arithmetic, not measurements.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th><a href="{PI["src"]}">Raspberry Pi 5</a></th><th><a href="{OR["src"]}">Jetson Orin Nano Super</a></th></tr></thead><tbody>
   <tr><td>processor</td><td>{PI["cpu"]}</td><td>{OR["cpu"]}, and a GPU: {OR["gpu"]}</td></tr>
   <tr><td>memory</td><td>{PI["ram"]}</td><td>{OR["ram"]}</td></tr>
   <tr><td>memory speed</td><td>not given on the product page; 32-bit at 4267 MT/s (launch post), so at most 17.1 GB/s by our arithmetic</td><td>{OR["bandwidth"]} GB/s</td></tr>
   <tr><td>power</td><td>{PI["power"]}</td><td>{OR["power"]}</td></tr>
  </tbody></table></div>
  <p>For Qwen3-0.6B at 4.5 bits a weight (about {QW_W / 1e6:.0f} MB), the Orin’s ceiling is 102,000 / {QW_W / 1e6:.0f} ≈ {102e9 / QW_W:.0f} tokens a second; if it reached the share this Xeon did, about {102e9 / QW_W * EFF:.0f}. For the Pi 5 the product page gives no memory speed, but Raspberry Pi’s launch post describes a 32-bit memory running at 4,267 million transfers a second: 4,267 million × 4 bytes ≈ 17.1 GB/s at most, so a ceiling of 17,100 / {QW_W / 1e6:.0f} ≈ {17.07e9 / QW_W:.0f} tokens a second. That is our upper limit from the memory’s paper speed, not a maker’s figure or a measurement; a real board reads less than its peak, so run the notebook’s read test on it and use the same formula. Both boards hold that model easily in 8 GB: about {QW_W / 2**20:.0f} MiB of weights and 238 MiB of 8-bit cache for 4,096 tokens (Lesson 74).</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Budget lab", h2="Try it: plan a model for a board", body='''
  <p>Set the model, the bits, the context and the board. The page works out the memory and the most tokens a second the board could give, and an estimate at the share this Xeon reached.</p>
  <div class="ctl"><label for="bw">Weights (millions)</label><input type="range" id="bw" min="100" max="8000" step="100" value="600"><b id="bwv" class="num">600</b>
   <label for="bb">Bits a weight</label><select id="bb"><option>16</option><option>8.5</option><option selected>4.5</option><option>3.5</option></select>
   <label for="bc">Context tokens</label><input type="range" id="bc" min="512" max="32768" step="512" value="4096"><b id="bcv" class="num">4096</b>
   <label for="bk">Cache KiB a token at 16 bits</label><input type="number" id="bk" value="112" min="8" max="1024" style="width:5rem">
   <label for="bs">Board</label><select id="bs"><option value="8,102">Orin Nano Super (8 GB, 102 GB/s)</option><option value="8,17.1">Raspberry Pi 5, 8 GB (17.1 GB/s at most, derived)</option><option value="16,54">this Xeon (16 GB, 54 GB/s)</option></select></div>
  <div class="res" id="bres" aria-live="polite"></div>
  <ol class="try">
   <li>Raise the weights until the model no longer fits the Orin at 4.5 bits with 4,096 tokens. Now try 3.5 bits.</li>
   <li>Set 32,768 tokens of context. Which part of the memory is biggest now?</li>
   <li>Compare 16 and 4.5 bits on the Orin. How much faster is the ceiling, and why exactly that much?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: measuring a board of your own", body=f'''
  <ul>
   <li><b>Measure three numbers on the board:</b> memory read speed (the notebook’s first cell), tokens a second while writing, and peak memory. Those three tell you more than any spec sheet.</li>
   <li><b>Use all the cores, and only the real ones.</b> Here writing went from {FI["q4_0"]["tg"]["1"]:.0f} tokens a second on 1 thread to {FI["q4_0"]["tg"]["4"]:.0f} on 4. More threads than cores usually makes it slower.</li>
   <li><b>Heat and power change the answer.</b> A board in a closed box slows itself down when hot, and many boards have power modes (the Orin’s run from 7 W to 25 W). Measure in the case, in the power mode, at the temperature you will deploy in, for several minutes, not a few seconds.</li>
   <li><b>Watch the other work.</b> On a drone the same memory carries camera frames and flight logs. The agent gets what is left.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: limits are a defence", body='''
  <ul>
   <li><b>Unbounded consumption</b> (OWASP LLM06) on a board means running out of memory or heat. A request that asks for a huge context or a never-ending answer can stop everything else on it. Set a maximum context and a maximum answer length in the runtime, not in the prompt.</li>
   <li><b>Keep memory for the flight software.</b> Run the model in its own process with a memory limit (Lesson 78), so that if it grows, it is the model that stops, not the autopilot.</li>
   <li><b>Timing can leak.</b> On a shared board, how long an answer takes can tell another process something about it. Where that matters, keep sensitive work on its own hardware.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where the same budget appears", body='''
  <ul>
   <li><b>Phones.</b> Phone makers quote memory bandwidth for their chips because on-device models live or die by it, exactly as here.</li>
   <li><b>Graphics cards.</b> A card with more memory bandwidth writes tokens faster even with the same number of cores; a card with more memory fits a bigger model. Buyers compare both.</li>
   <li><b>Road trips.</b> How far you get depends on the tank (memory) and how fast you can refuel (bandwidth), not only on the engine.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("The budget", "Sections 1–2 · two limits, what sets speed", ["why", "speed"]),
         ("Fit and choose", "Sections 3–4 · what fits, two boards", ["memory", "boards"]),
         ("Plan your own", "Sections 5–8, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why is writing one token limited by memory speed rather than compute?", ["Every weight is read from memory once a token", "The processor is switched off for most of the time it runs", "Each token is saved to the disk", "The model sleeps between tokens"], 0, "The carrying is slow; the sums are quick.",
   [None, "It is busy waiting for data.", "Nothing is written to disk.", "It does not wait on purpose."]],
  ["Our Q4_0 file was about a third of the F16 one. What happened to writing speed?", ["It stayed the same, because the model has the same shape", "It went up about three and a half times", "It went down", "It doubled exactly"], 1, "Fewer bytes to read per token.",
   ["Speed follows bytes, not shape.", None, "Smaller is faster here.", "The ratio of sizes was about 3.5."]],
 ],
 "q2": [
  ["What did going from 512 to 2,048 tokens of context add to memory?", ["The same 144 MiB in every row: the cache", "Nothing at all, because the weights did not change in size", "More for the 16-bit file", "Half the weights again"], 0, "The cache depends on tokens, not on the weights' bits.",
   [None, "The cache grows with tokens.", "It was the same in every row.", "Weights are loaded once."]],
  ["Why is the Pi 5’s 51 tokens a second only an upper limit?", ["It cannot run llama.cpp at all, even in a slow way", "Real boards read less than the paper speed", "It has no memory", "It is too fast to measure"], 1, "Derived from 32 bits at 4,267 MT/s; measure it on the board.",
   ["It can.", None, "It has up to 16 GB.", "Nothing is too fast to measure."]],
 ],
 "final": [
  ["A board reads 50 GB a second. What is the most a 500 MB model can write?", ["About 100 tokens a second", "About 1,000 tokens a second", "About 10 tokens a second", "It depends only on the cores"], 0, "50,000 / 500 = 100.",
   [None, "Ten times too many.", "Ten times too few.", "Memory speed sets the ceiling."]],
  ["Reading a prompt ran much faster than writing. Why?", ["The prompt was shorter than the answer that came after it", "Prompts skip the key-value cache", "All prompt tokens share each trip for the weights", "Prompts are read from the disk"], 2, "Many tokens share one trip for the weights, so compute limits.",
   ["Both were timed per token.", "They fill it.", None, "Everything is in memory."]],
  ["Q4_K_M and Q4_0 are about the same size. Why was Q4_K_M slower here?", ["Its file was damaged on the way and had to be read twice", "It was larger", "It used fewer threads", "Its blocks take more work to unpack"], 3, "Compute ran out before memory.",
   ["It loaded and ran.", "Only 7% larger.", "Same threads.", None]],
  ["Which formula gives the memory a model needs?", ["Weights only, since the rest is too small to count at all", "Cores × clock speed", "Weights + tokens × cache per token + the program", "Bandwidth ÷ bytes"], 2, "Three parts.",
   ["The cache and program count.", "That is compute.", None, "That is the speed ceiling."]],
  ["What should you measure on a board before you choose a model?", ["Memory read speed, writing speed and peak memory", "Only its price, compared with the other boards on sale", "Only its number of cores", "Only the size of the model file"], 0, "Three numbers beat a spec sheet.",
   [None, "Price says nothing about speed.", "Cores matter less than memory.", "One part of the budget."]],
  ["Why measure in the box, in the power mode you will use, for minutes?", ["Boxes make boards faster by keeping out the dust and the wind", "To use up the battery", "To keep the fan quiet", "Heat and power modes slow a board down"], 3, "Short tests on a bench flatter it.",
   ["They trap heat.", "Not the aim.", "Not the aim.", None]],
  ["A request asks for a 100,000-token answer on a drone's board. What should stop it?", ["The prompt asking politely for shorter answers", "A maximum answer length set in the runtime", "The model noticing it is too long", "Nothing; let it run"], 1, "Limits in code, not in text (OWASP LLM06).",
   ["Text cannot limit itself.", None, "It may not.", "It could starve the flight software."]],
  ["The Orin Nano Super quotes 67 INT8 TOPS. Why is that not the number that sets writing speed?", ["Because TOPS are only marketing words with no real meaning", "Because it has no INT8 units", "Writing reads every weight, so memory speed limits", "Because llama.cpp ignores the GPU"], 2, "Compute is rarely the limit when writing.",
   ["It is a real figure, for compute.", "It does.", None, "It can use it."]],
 ],
}

STEPSJS = r'''
const BS=[['model','Qwen3-0.6B: 596 million weights. At 4.5 bits a weight that is about 335 MB.',[335,0,0],0],
 ['cache','4,096 tokens of context, cache at 8 bits: 112 KiB × 4,096 × 8.5/16 ≈ 238 MiB.',[335,238,0],0],
 ['program','The program and its buffers: say 60 MiB. Total about 630 MB, well under 8 GB.',[335,238,60],0],
 ['speed','Each token reads all 335 MB. 102 GB/s ÷ 335 MB ≈ 304 tokens a second at most.',[335,238,60],304],
 ['real','A processor reached about 43% of its read speed here, so expect less than the ceiling: measure.',[335,238,60],130]];
function drawB(st,i){i=Math.max(0,Math.min(i,BS.length-1));const s=BS[i];let h='',x=40;const sc=380/8000;
 h+=`<rect x="40" y="60" width="380" height="40" rx="6" style="fill:none;stroke:var(--line)"/><text x="40" y="50" style="font:600 12px var(--f-mono);fill:var(--mute)">8 GB of memory</text>`;
 const col=['--acc','--hot','--ok'];['weights','cache','program'].forEach((n,j)=>{const w=Math.max(s[2][j]*sc*1.05,0);if(w>0){h+=`<rect x="${x}" y="60" width="${w}" height="40" style="fill:var(${col[j]})"/>`;h+=`<text x="${x}" y="${120+j*16}" style="font:11px var(--f-mono);fill:var(--ink)">${n} ${s[2][j]} MB</text>`;x+=w}});
 if(s[3])h+=`<text x="40" y="200" style="font:700 16px var(--f-body);fill:var(--ink)">${i<4?'at most':'about'} ${s[3]} tokens a second</text>`;return h}
AM.stepper('bsteps',{steps:BS.map(x=>[x[0],x[1],'']),draw:drawB});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
function go(){const W=+$('bw').value,b=+$('bb').value,c=+$('bc').value,k=+$('bk').value;const [mem,bw]=$('bs').value.split(',').map(Number);
 $('bwv').textContent=W;$('bcv').textContent=c;
 const wm=W*1e6*b/8/2**20,kv=c*k*8.5/16/1024,tot=wm+kv+60,fits=tot<mem*1024*0.8;const mb=W*b/8;
 const ceil=bw?bw*1000/mb:null;
 $('bres').innerHTML=`<div><span>Weights</span><b class="num">${wm.toFixed(0)} MiB</b></div><div><span>Cache, 8-bit</span><b class="num">${kv.toFixed(0)} MiB</b></div><div><span>Total with program</span><b class="num">${tot.toFixed(0)} MiB ${fits?'fits':'too big'}</b></div><div><span>Most tokens a second</span><b class="num">${ceil?ceil.toFixed(0):'measure the board'}</b></div><div><span>At 43% of that</span><b class="num">${ceil?(ceil*0.43).toFixed(0):'–'}</b></div>`}
['bw','bb','bc','bk','bs'].forEach(i=>$(i).oninput=go);go();
'''

LESSON = dict(
    num=75, slug="75-edge-hardware", stage=12, stage_name="Edge and secure deployment", concept="edgehw",
    title="Edge hardware budgets", short="Edge hardware",
    lede="A board has two limits: how much memory it has, and how fast it can read it. You will measure why a model’s writing speed follows the size of its file, what really fills memory, and turn two makers’ spec sheets into a plan.",
    minutes=45, needs="needs Lesson 74",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-75-edge-hardware.ipynb",
    nb_note="Sections 1 to 3 are NumPy and run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 4 builds and times a llama.cpp model and needs <code>pip install llama-cpp-python gguf</code>, so run it in Colab, on your own computer or on the board itself.",
    nb_intro="Now measure your own machine: memory read speed, the time a token takes as the weights grow, a budget for a real model, and llama.cpp itself.",
    keyterms=[("memory-bandwidth", "memory bandwidth"), ("memory-bound", "memory-bound"), ("kv-cache", "key-value cache")],
    prev=("Lesson 74 · Quantisation in depth: GGUF, GPTQ, AWQ", "Make the model fit.", "../74-quantization/"),
    next=("Lesson 76 · Air-gapped deployment", "No network at all.", "../76-air-gapped-deploy/"),
    next_text="You know what fits and how fast. Lesson 76 puts it on a machine that is never connected to any network, with every file carried in and checked.",
    read='Huyen, <i>Designing Machine Learning Systems</i> (O’Reilly, 2022), chapter 7, Model Deployment and Prediction Service, the part on machine learning on the edge; then your board maker’s own data sheet.',
)

CHEAT = dict(
    lede="Memory and memory speed, what each measured here, and the two formulas. Prints on one sheet.",
    key_aria="memory needed is weights plus tokens times cache per token plus the program; writing speed is at most memory bandwidth divided by the bytes of the weights",
    key=[(None, "fit: weights + cache + program", "Speed", "≤ bandwidth ÷ bytes"), ("Prompt", "compute-bound", "Measure", "three numbers")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Writing a token reads every weight once, so it is <a href="../../../glossary/#memory-bound">memory-bound</a>: tokens a second ≤ <a href="../../../glossary/#memory-bandwidth">memory bandwidth</a> ÷ bytes of weights. Memory needed ≈ weights + tokens × cache per token + program.</p>'),
     dict(h="308M weights, 4 threads", body=f'<table><tr><td>F16, 617 MB</td><td class="eq">{FI["f16"]["tg"]["4"]:.0f} tokens/s</td></tr><tr><td>Q8_0, 328 MB</td><td class="eq">{FI["q8_0"]["tg"]["4"]:.0f} tokens/s</td></tr><tr><td>Q4_0, 174 MB</td><td class="eq">{FI["q4_0"]["tg"]["4"]:.0f} tokens/s</td></tr><tr><td>read speed</td><td class="eq">{RD4} GB/s</td></tr></table>'),
     dict(h="Memory, Q4_0", body=f'<table><tr><td>512 tokens</td><td class="eq">{mib("q4_0 ctx 512"):.0f} MiB</td></tr><tr><td>2,048 tokens</td><td class="eq">{mib("q4_0 ctx 2048"):.0f} MiB</td></tr><tr><td>cache a token</td><td class="eq">96 KiB</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Q4_K_M can be slower than Q4_0.</li><li>Heat and power modes slow boards.</li><li>Limit context in the runtime.</li><li>TOPS are not tokens a second.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>mem_mib = weights * bits / 8 / 2**20 + ctx * kv_kib_token / 1024 + program_mib\nceiling = bandwidth_gb_s * 1000 / (weights / 1e6 * bits / 8)     # tokens a second, at most</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 3 are NumPy and run in the browser lab; "
          "section 4 needs llama-cpp-python, so run it in Colab, on your own computer or, best of all, on the board you plan to use.")
NOTEBOOK = [
 ("md", "## 1. How fast can this machine read memory?"),
 ("code", NB("c1")),
 ("md", "## 2. One token reads every weight: time a matrix-vector product"),
 ("code", NB("c2")),
 ("md", "## 3. A budget for Qwen3-0.6B"),
 ("code", NB("c3")),
 ("md", "## 4. llama.cpp, 16-bit against 4-bit (Colab or your board)"),
 ("code", NB("c4")),
 ("md", "## Try changing this\n\n- Run section 1 on your phone's browser, your laptop and, if you have one, a board. Which is fastest, and by how much?\n- In section 2, use `np.float16` weights. Does the time per token halve? Why might it not, in NumPy?\n- In section 4, run with 1, 2 and all threads. Where does adding threads stop helping?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l75_yt.py"))

F = "../lessons/75-edge-hardware/"
TERMS = [
 dict(id="memory-bandwidth", name="Memory bandwidth", also="memory speed, GB/s", defn="How many bytes a second a processor can read from or write to its main memory; for writing tokens it sets the speed limit.",
      phys=f"This Xeon read {RD1} GB/s with one thread and {RD4} with four; the Jetson Orin Nano Super's maker quotes 102 GB/s.", first=(F + "#why", "Lesson 75 · 1 Two budgets"), rel=["memory-bound", "quantisation"]),
 dict(id="memory-bound", name="Memory-bound", also="bandwidth-bound", defn="A piece of work whose speed is set by how fast data can be carried from memory, not by how fast the sums can be done; writing tokens one at a time is memory-bound.",
      phys=f"F16, Q8_0 and Q4_0 files all read about {gbs('q8_0'):.0f} GB a second while writing, so tokens a second followed file size: {FI['f16']['tg']['4']:.0f}, {FI['q8_0']['tg']['4']:.0f}, {FI['q4_0']['tg']['4']:.0f}.", first=(F + "#speed", "Lesson 75 · 2 What sets speed"), rel=["memory-bandwidth", "kv-cache"]),
]
