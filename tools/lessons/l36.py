"""Lesson 36 · Vision Transformer.
Facts checked at source on 24 Dec 2026 (Dosovitskiy and others, arXiv 2010.11929, "An Image is Worth 16x16 Words"):
- a pure transformer on sequences of image patches; flattened 2D patches, a trainable linear projection, a learnable [class] token
  whose final state represents the image, standard learnable 1D position embeddings (no significant gain from 2D-aware ones);
- "much less image-specific inductive bias than CNNs"; on mid-sized data without strong regularisation, "a few percentage points below
  ResNets"; "the picture changes" on 14M-300M images; "large scale training trumps inductive bias"; ImageNet-21k 14M images, JFT-300M 303M;
- learned position embeddings: "closer patches tend to have more similar position embeddings", row-column structure appears.
Experiment (course machine, /home/user/s6/l36/vit.py): sklearn digits, Lesson 24's split; tiny ViT (2 x 2 patches, d 32, 4 heads, 2 layers,
18,218 weights) against Lesson 24's CNN (1,898) and MLP (4,810); 300 epochs, AdamW, best validation checkpoint; three seeds for the
data-size runs. Results in l36_results.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, your_turn

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l36_results.json")))
FR = R["frac"]; MN = R["main"]
NB = lambda f: open(os.path.join(HERE, "l36_nb", f + ".py")).read().rstrip("\n")
pc = lambda xs: f"{100 * min(xs):.0f} to {100 * max(xs):.0f}%" if round(100 * min(xs)) != round(100 * max(xs)) else f"{100 * min(xs):.0f}%"
NTR = {0.1: 107, 0.25: 269, 0.5: 539, 1.0: 1078}
TABLE = "".join(f'<tr><td class="num">{NTR[f]:,}</td><td class="num">{pc(FR[f"cnn_{f}"])}</td><td class="num">{pc(FR[f"mlp_{f}"])}</td><td class="num">{pc(FR[f"vit2_{f}"])}</td></tr>' for f in (0.1, 0.25, 0.5, 1.0))
gap = lambda f: 100 * (sum(FR[f"cnn_{f}"]) - sum(FR[f"vit2_{f}"])) / 3

S = []
S.append(dict(id="why", toc="Images as words", h2="An image is a sequence of patches", body=f'''
  <p>Lesson 24’s CNN looked at a picture through small sliding windows, and it was built to: a 3 × 3 filter only ever sees neighbouring pixels, and the same filter is used everywhere. Those are assumptions about images, built into the design. They help, because they are mostly true.</p>
  <p>In 2020 Dosovitskiy and colleagues asked whether those assumptions are needed at all. Their <a href="{G}vit">Vision Transformer</a> (ViT) cuts a picture into square <b>patches</b>, treats each patch like a word, and hands the sequence to the transformer of Lesson 31, almost unchanged. Their paper’s title says it: “An Image is Worth 16x16 Words”.</p>
  <p>Think of a jigsaw puzzle laid out in rows. A CNN studies each piece’s edges against its neighbours. A ViT reads all the pieces at once, each knowing only its own picture and its place number, and works out for itself which pieces belong together.</p>
'''))

STEPS = stepper_html("vitsteps", "Worked example: one 8 × 8 digit through the ViT",
    "The course’s ViT on the first test 0. Press Play, or use Back and Next.",
    "Step-through of a Vision Transformer: cut into 16 patches, flatten, project to 32 numbers, add a class token and positions, transformer blocks, read the class token")

S.append(dict(id="arch", toc="How a ViT reads", h2="How a ViT reads a picture", body=f'''
  <h3>Worked example: 16 tokens from one digit</h3>
  <p>Take an 8 × 8 digit. Cut it into a 4 × 4 grid of patches, each 2 × 2 pixels. Each patch becomes a row of 4 numbers, read left to right, top to bottom, so the picture is now a sequence of 16 short vectors, like 16 words.</p>
  <ol>
   <li><b>Project:</b> one shared weight matrix turns each patch’s 4 numbers into 32, the model’s width. This is the ViT’s only “look at pixels” step.</li>
   <li><b>Add a class token:</b> a 17th vector, learned, put at the front. It belongs to no patch; its job is to collect what the whole picture says.</li>
   <li><b>Add positions:</b> attention ignores order (Lesson 31), so each of the 17 slots adds its own learned position vector. Without it, a shuffled picture would look the same.</li>
   <li><b>Transformer blocks:</b> the same pre-norm blocks as Lesson 31. Every patch can attend to every other patch, near or far, from the first layer.</li>
   <li><b>Read the answer</b> from the class token alone: a final norm and one linear layer give 10 scores, one per digit.</li>
  </ol>
  {STEPS}
  <p>The paper’s standard picture is 224 × 224 pixels in 16 × 16 patches: 14 × 14 = 196 patches plus the class token, 197 tokens. Halve the patch size and the tokens grow four times, and attention, which compares every pair, about sixteen times.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="ours", toc="ViT against CNN", h2="Our experiment: ViT against CNN on the same digits", body=f'''
  <p>We trained a small ViT, 2 × 2 patches, width 32, 4 heads and 2 blocks, 18,218 weights, on the 1,797 digits of Lesson 24 with the same split, beside Lesson 24’s CNN (1,898 weights) and its plain network (4,810 weights). Then we trained all three again on smaller slices of the training set, three times each with different seeds. The table gives right answers on the 360 test digits.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>training digits</th><th>CNN</th><th>plain network</th><th>ViT</th></tr></thead><tbody>{TABLE}</tbody></table></div>
  <p class="small">Course machine, 300 passes over the data each, keeping the step that did best on the validation digits. Three seeds per cell: the range is the lowest and highest of the three.</p>
  <ul>
   <li><b>With 107 digits the ViT is far behind:</b> about {gap(0.1):.0f} points below the CNN on average. It has to learn from scratch what the CNN was given: that neighbouring pixels matter together and that a stroke means the same anywhere.</li>
   <li><b>The gap closes as data grows:</b> about {gap(0.5):.0f} points at 539 digits and {gap(1.0):.0f} at 1,078.</li>
   <li><b>That is the paper’s finding in small.</b> On mid-sized data the ViT came out a few points below strong CNNs; with 14 million to 303 million pictures it won. In the paper’s words, “large scale training trumps inductive bias”.</li>
  </ul>
  <p>Shifting the training digits by a pixel at random, a standard trick from Lesson 24, did not help any of the three here: an 8 × 8 digit loses too much at its edges when moved.</p>
'''))

S.append(dict(id="lab", toc="Attention lab", h2="Try it: see where the ViT looks", body='''
  <p>The trained ViT runs in your browser. Pick a test digit, or draw your own by clicking and dragging on the grid (click a lit square to clear it). Red shows how much the class token attends to each 2 × 2 patch in the last layer, averaged over the four heads.</p>
  <div class="btns" id="vpick" role="group" aria-label="Test digits"></div>
  <div style="display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start">
   <svg id="vgrid" viewBox="0 0 240 240" width="240" height="240" role="img" aria-label="8 by 8 digit with attention shading" style="touch-action:none;cursor:crosshair"></svg>
   <svg id="vbars" viewBox="0 0 300 240" width="300" height="240" role="img" aria-label="probability for each digit"></svg>
  </div>
  <p class="btns"><button type="button" class="am-btn" id="vclear">Clear the grid</button></p>
  <div class="res" id="vres" aria-live="polite"></div>
  <ol class="try">
   <li>Pick the digits the model gets wrong (marked ✗). Where was it looking?</li>
   <li>Draw a 1 as a single vertical stroke, then move it one column left. Does the answer change?</li>
   <li>Draw half a 0. When does it stop being a 0?</li>
  </ol>
'''))

S.append(dict(id="attn", toc="What attention shows", h2="What the attention map tells you, and what it does not", body=f'''
  <p>An attention map is the easiest window into a ViT, and the easiest to over-read. It shows where the class token took information from in one layer, not why the answer is right, and earlier layers may have already moved that information between patches. Treat it as a hint about what the model used, then test the hint: cover those patches and see whether the answer changes.</p>
  <p>The paper also looked at the learned <b>position</b> vectors. In its large models, neighbouring patches ended up with similar position vectors, and rows and columns showed up, so the model had learned the picture’s 2D layout from 1D numbering.</p>
  <p>Ours, trained on 1,078 digits, had not: the cosine similarity (Lesson 1) of neighbouring positions averages {R["pos_near"]:.3f}, and for patches four or more steps apart {R["pos_far"]:.3f}: both close to zero, so nearness made no difference. Another sign of the same story: structure the CNN is given, the ViT must learn, and it needs data to do so.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: ViTs on small devices", body=f'''
  <ul>
   <li><b>Weights against work:</b> our ViT has about ten times the CNN’s weights (18,218 against 1,898). Its cost per picture grows with the square of the number of patches, so bigger patches are the first lever on a small device.</li>
   <li><b>Measured:</b> the lab’s plain JavaScript runs one digit in about {R["js_ms"]:.1f} ms in Node.js 22 on the course machine; the notebook’s NumPy version takes about 1 to 2 ms. A board will be slower: time it there.</li>
   <li><b>Few pictures, small device:</b> with little data, a small CNN is still the safer choice, as our first row shows. ViTs pay off when they start from weights pretrained on many images, which is how they are almost always used.</li>
   <li><b>Lesson 37 builds on this:</b> vision-language models put a ViT in front of a language model, turning a picture into tokens the language model can read.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where Vision Transformers are used", body='''
  <div class="cards">
   <div class="card"><h3>Image understanding at scale</h3><p>Pretrained ViTs are a standard starting point for classifying, searching and grouping large photo collections.</p></div>
   <div class="card"><h3>Reading documents</h3><p>The image side of many document and vision-language models is a ViT that turns a page into patch tokens.</p></div>
   <div class="card"><h3>Medical and satellite images</h3><p>A pretrained ViT is fine-tuned on a few thousand labelled scans or tiles, the setting where pretraining matters most.</p></div>
   <div class="card"><h3>Drones and robots</h3><p>Small ViT variants, or a CNN front end with attention on top, run on boards next to the camera.</p></div>
  </div>
'''))

S.append(dict(id="further", toc="Patch size", num=False, fold=True, h2="Bigger patches: fewer tokens, coarser view", body=f'''
  <p>With 4 × 4 patches our digits become only 4 tokens of 16 numbers. The ViT then has fewer pairs to compare and the same 18,218 weights, and on the full training set it scored {100 * MN["vit4"]["test"]:.0f}% against {100 * MN["vit2"]["test"]:.0f}% for 2 × 2 patches, one run each. The real choice on large pictures is the same trade: smaller patches see finer detail but cost far more attention.</p>
'''))

ROUTE = [("The idea", "Sections 1–2 · images as words, how a ViT reads", ["why", "arch"]),
         ("The evidence", "Sections 3–5 · ViT against CNN, the lab, attention maps", ["ours", "lab", "attn"]),
         ("Use it and prove it", "Sections 6–7, the quiz, then the notebook", ["edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A 32 × 32 picture is cut into 8 × 8 patches. How many tokens does the ViT read?", ["16", "17", "1,024", "64"], 1, "32 ÷ 8 = 4 patches a side, 4 × 4 = 16 patches, plus the class token: 17.",
   ["That forgets the class token.", None, "That counts pixels, not patches.", "That is the pixels in one patch."]],
  ["What is the class token for?", ["It holds the first patch’s pixels", "It collects what the whole picture says", "It tells the model which label it should be learning", "It marks where the picture ends"], 1, "It belongs to no patch; after the blocks, the answer is read from it alone.",
   ["The first patch has its own token.", None, "The label is never an input.", "Pictures need no end marker."]],
 ],
 "q2": [
  ["The class token pays most attention to two patches. What can you safely say?", ["The model is certainly right", "Those patches fed the answer most in that layer", "The other patches were ignored entirely by every layer", "The model understands the digit"], 1, "Attention shows where information came from in one layer; test the hint by covering those patches.",
   ["Attention says nothing about being right.", None, "Earlier layers may have mixed their information in.", "That is far more than one map can show."]],
  ["Our ViT’s neighbouring positions are no more alike than distant ones. Why, most likely?", ["Position vectors cannot learn layout", "Too few training pictures to learn it", "The patches were cut at the wrong size for 8 × 8 digits", "Attention ignores position vectors"], 1, "The paper’s large models learned layout from millions of pictures; ours saw 1,078.",
   ["The paper shows they can.", None, "Patch size does not stop it.", "Positions are added to the tokens attention reads."]],
 ],
 "final": [
  ["What is the ViT’s only step that looks at raw pixels?", ["The attention between patches in the very first block", "The shared projection of each flattened patch", "The final linear layer", "The position vectors"], 1, "One matrix turns each patch’s pixels into the model’s width; everything after works on those vectors.",
   ["Attention works on projected tokens.", None, "That reads the class token.", "Positions are learned, not read from pixels."]],
  ["Why does a ViT need position vectors?", ["To make the model larger", "Attention ignores order, so a shuffled picture would look the same", "To store the colour and brightness of each patch, which the pixels cannot carry", "Because patches overlap"], 1, "Without positions, the set of patches has no layout; attention treats them as a bag.",
   ["Size is not the point.", None, "Colour is in the patch itself.", "ViT patches do not overlap."]],
  ["With 107 training digits, how did our ViT compare with the CNN?", ["About the same, within a point or two either way", f"Far behind, by about {gap(0.1):.0f} points", "Far ahead", "It could not train at all"], 1, f"CNN {pc(FR['cnn_0.1'])}, ViT {pc(FR['vit2_0.1'])} over three seeds.",
   ["The gap was large at this size.", None, "The CNN won clearly.", "It trained, just less well."]],
  ["What does “less inductive bias” mean for a ViT?", ["It is less accurate everywhere", "Fewer assumptions about images are built in", "It has fewer weights than a CNN of the same accuracy", "It cannot see local detail"], 1, "Nothing in its design says nearby pixels belong together; it must learn that from data.",
   ["With enough data it wins.", None, "Ours has ten times the CNN’s weights.", "It can learn local detail, with data."]],
  ["A 224 × 224 picture in 16 × 16 patches gives 197 tokens. With 8 × 8 patches, about how much more attention work?", ["Twice as much", "Sixteen times as much", "Four times as much", "The same"], 1, "785 tokens instead of 197: four times the tokens, and attention compares every pair, so about sixteen times.",
   ["Tokens alone grow four times.", None, "That is the token count, not the pairs.", "More tokens always cost more."]],
  ["When does a ViT beat a CNN, according to the paper?", ["Always, on any data", "When trained on very large datasets", "Only on tiny pictures such as 8 × 8 digits", "Never, on classification"], 1, "With 14 million to 303 million pictures the picture changed in the ViT’s favour.",
   ["On mid-sized data it fell a few points behind.", None, "The paper used 224 × 224 and larger.", "It reported excellent classification results."]],
  ["Shifting the training digits by one pixel did not help here. Why?", ["Shifts always hurt transformers", "An 8 × 8 digit loses too much at its edges", "The shift was applied to the test set", "The model ignores pixels near the edge"], 1, "On such small pictures a one-pixel move can cut off part of a stroke.",
   ["Shifts often help on larger pictures.", None, "Only training digits were shifted.", "Edge pixels are used like any other."]],
  ["You must classify parts on a small board with 500 labelled photos and no pretrained model. What is the safer first choice?", ["A large ViT trained from scratch", "A small CNN", "A ViT with 1 × 1 patches", "No model: 500 photos are never enough"], 1, "With few pictures, the CNN’s built-in assumptions help most, as our first table row shows.",
   ["Too little data for that.", None, "That makes thousands of tokens and still learns little.", "Our CNN did well with 539 digits."]],
 ],
}

STEPSJS = r'''
const VS=[['The digit','An 8 × 8 test digit: 64 brightness values from 0 to 1.','64 pixels'],
 ['Cut into patches','A 4 × 4 grid of 2 × 2 patches. Each patch is flattened to 4 numbers, left to right, top to bottom.','16 patches × 4 numbers'],
 ['Project','One shared matrix turns each patch’s 4 numbers into 32.','16 tokens × 32'],
 ['Class token','A learned 17th token goes in front. It belongs to no patch.','17 tokens × 32'],
 ['Positions','Each slot adds its own learned position vector, so order is known.','tokens + positions'],
 ['Two blocks','Every token attends to every other token, then a small network: Lesson 31’s block, twice.','17 × 17 attention, twice'],
 ['Answer','The class token goes through a norm and one linear layer: 10 scores, one per digit.','10 scores → softmax']];
const VD=[0,0,4,14,16,4,0,0,0,0,12,8,9,12,0,0,0,2,11,0,0,12,3,0,0,4,7,0,0,5,8,0,0,6,4,0,0,4,8,0,0,4,9,0,0,6,8,0,0,0,14,9,6,15,2,0,0,0,4,16,15,5,0,0];
function drawVit(st){let h='';const c=18,x0=10,y0=40;
 for(let r=0;r<8;r++)for(let q=0;q<8;q++){const v=VD[r*8+q]/16,gx=st>=1?Math.floor(q/2)*4:0,gy=st>=1?Math.floor(r/2)*4:0;
  h+=`<rect x="${x0+q*c+gx}" y="${y0+r*c+gy}" width="${c-1}" height="${c-1}" style="fill:var(--ink);opacity:${0.08+0.85*v}"/>`}
 if(st>=2){const tx=230;for(let i=0;i<(st>=3?17:16);i++){const isC=st>=3&&i===0,y=y0+i*13;
   h+=`<rect x="${tx}" y="${y}" width="${st>=4?110:90}" height="10" rx="2" style="fill:${isC?'var(--hot)':'var(--bg2)'};stroke:var(--line)"/>`;
   if(st>=4)h+=`<rect x="${tx+92}" y="${y}" width="18" height="10" rx="2" style="fill:var(--hot-soft);stroke:var(--line)"/>`}
  h+=`<text x="${tx}" y="${y0-8}" style="font:12px var(--f-body);fill:var(--mute)">${st>=3?'17':'16'} tokens × 32${st>=4?' + position':''}</text>`}
 if(st>=5)h+=`<text x="230" y="290" style="font:600 12px var(--f-body);fill:var(--ink)">${st===5?'blocks: every token sees every token':'answer: read the class token'}</text>`;
 if(st===6)h+=`<text x="230" y="306" style="font:600 12px var(--f-body);fill:var(--hot)">→ 0, 99.96% sure</text>`;
 return h}
AM.stepper('vitsteps',{steps:VS,draw:drawVit});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
@@VIT@@
let M=null,img=new Array(64).fill(0),drawing=false,paint=1;
function render(){if(!M)return;const r=VIT.run(M,img),mx=Math.max(...r.attn),c=30;let h='';
 for(let i=0;i<64;i++){const y=Math.floor(i/8),x=i%8,pi=Math.floor(y/2)*4+Math.floor(x/2),a=r.attn[pi]/mx;
  h+=`<rect x="${x*c}" y="${y*c}" width="${c}" height="${c}" style="fill:var(--bg2)"/><rect x="${x*c}" y="${y*c}" width="${c}" height="${c}" style="fill:var(--hot);opacity:${(0.55*a).toFixed(3)}"/>`;
  h+=`<rect x="${x*c+4}" y="${y*c+4}" width="${c-8}" height="${c-8}" rx="3" style="fill:var(--ink);opacity:${(img[i]*0.9).toFixed(3)}"/>`}
 for(let k=1;k<4;k++)h+=`<line x1="${k*60}" y1="0" x2="${k*60}" y2="240" style="stroke:var(--line)"/><line x1="0" y1="${k*60}" x2="240" y2="${k*60}" style="stroke:var(--line)"/>`;
 $('vgrid').innerHTML=h;const best=r.probs.indexOf(Math.max(...r.probs));let b='';
 r.probs.forEach((p,d)=>{b+=`<text x="4" y="${d*23+17}" style="font:600 13px var(--f-mono);fill:var(--ink)">${d}</text><rect x="22" y="${d*23+4}" width="${Math.max(1,p*260)}" height="16" rx="3" style="fill:${d===best?'var(--hot)':'var(--mute)'};opacity:${d===best?1:0.5}"/><text x="${28+p*260}" y="${d*23+17}" style="font:12px var(--f-body);fill:var(--mute)">${p>0.005?(100*p).toFixed(0)+'%':''}</text>`});
 $('vbars').innerHTML=b;const self=1-r.attn.reduce((a,v)=>a+v,0);
 $('vres').innerHTML=`<div><span>The ViT says</span><b class="num">${best}, ${(100*r.probs[best]).toFixed(0)}%</b></div><div><span>Patch it looks at most</span><b class="num">row ${Math.floor(r.attn.indexOf(mx)/4)+1}, column ${r.attn.indexOf(mx)%4+1}</b></div><div><span>Attention to itself</span><b class="num">${(100*self).toFixed(0)}%</b></div>`}
function cell(e){const s=$('vgrid').getBoundingClientRect(),x=Math.floor((e.clientX-s.left)/s.width*8),y=Math.floor((e.clientY-s.top)/s.height*8);return (x>=0&&x<8&&y>=0&&y<8)?y*8+x:-1}
$('vgrid').addEventListener('pointerdown',e=>{const i=cell(e);if(i<0)return;drawing=true;paint=img[i]>0.5?0:1;img[i]=paint;render();$('vgrid').setPointerCapture(e.pointerId)});
$('vgrid').addEventListener('pointermove',e=>{if(!drawing)return;const i=cell(e);if(i>=0&&img[i]!==paint){img[i]=paint;render()}});
$('vgrid').addEventListener('pointerup',()=>drawing=false);
$('vclear').onclick=()=>{img=new Array(64).fill(0);render()};
fetch('vit-digits.json').then(r=>{if(!r.ok)throw new Error('status '+r.status);return r.json()}).then(m=>{M=m;
 const box=$('vpick');m.test.forEach((t,i)=>{const b=document.createElement('button');b.textContent=t.label+(t.pred!==t.label?' ✗':'');b.setAttribute('aria-pressed','false');b.setAttribute('aria-label','test digit '+t.label+(t.pred!==t.label?', the model gets it wrong':''));
  b.onclick=()=>{img=t.img.map(v=>v/16);box.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));render()};box.appendChild(b)});
 box.firstChild.click()}).catch(e=>{$('vres').textContent='The model could not be loaded ('+(e&&e.message||e)+'). Reload the page to try again.'});
'''
LABJS = LABJS.replace("@@VIT@@", open(os.path.join(HERE, "l36_vit.js")).read())

LESSON = dict(
    num=36, slug="36-vit", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="vit",
    title="Vision Transformer", short="Vision Transformer",
    lede="Read a picture as a sequence of words. You will cut digits into patches, run them through Lesson 31’s transformer, race a small ViT against Lesson 24’s CNN as the training set grows, and see in your browser which patches the model looks at.",
    minutes=45, needs="needs Lessons 24 and 31",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-36-vit.ipynb",
    nb_note="Sections 1 to 4 and 6 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 5 trains a ViT and a CNN and needs PyTorch, so run it in Colab or on your own computer. The trained ViT sits in <code>data/</code>; Colab fetches it once.",
    nb_intro="Now build it yourself. The notebook cuts digits into patches, runs the course’s trained ViT in plain NumPy and draws its attention, counts tokens for real picture sizes, checks what the position vectors learned, and, with PyTorch, repeats the data-size race.",
    keyterms=[("vit", "Vision Transformer"), ("patch-embedding", "patch embedding"), ("class-token", "class token"), ("inductive-bias", "inductive bias")],
    prev=("Lesson 35 · Local inference", "llama.cpp, GGUF and the KV cache.", "../35-local-inference/"),
    next=("Lesson 37 · Vision-language models", "Pictures and pages into words.", "../37-vision-language-ocr/"),
    next_text="Next, Lesson 37: put a vision encoder in front of a language model, so a model can read a page or describe a picture, and build a small text reader of our own.",
    read='The paper: Dosovitskiy and others, <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words</a> (2020), sections 3 and 4: the model, then the experiments and the look inside the trained model. Lesson 31’s block and Lesson 24’s CNN are the two halves of the comparison.',
)

CHEAT = dict(
    lede="Cut the picture into patches, treat each as a token, add a class token and positions, run a transformer. Prints on one sheet.",
    key_aria="tokens equal picture side over patch side, squared, plus one class token",
    key=[(None, "tokens = (side ÷ patch)² + 1", "Tokens", "224, 16 → 197"), ("then", "answer = head(norm(class token))", "Reading out", "no pooling needed")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#vit">Vision Transformer</a> is Lesson 31’s transformer reading <a href="../../../glossary/#patch-embedding">patch embeddings</a>, with a <a href="../../../glossary/#class-token">class token</a> for the answer. It has less <a href="../../../glossary/#inductive-bias">inductive bias</a> than a CNN, so it needs more data.</p>'),
     dict(h="Measured, right answers", body=f'<table><tr><td>107 digits: CNN</td><td class="eq">{pc(FR["cnn_0.1"])}</td></tr><tr><td>107 digits: ViT</td><td class="eq">{pc(FR["vit2_0.1"])}</td></tr><tr><td>1,078: CNN</td><td class="eq">{pc(FR["cnn_1.0"])}</td></tr><tr><td>1,078: ViT</td><td class="eq">{pc(FR["vit2_1.0"])}</td></tr></table>'),
     dict(h="The steps", body='<ol><li>cut into patches</li><li>flatten, project</li><li>class token in front</li><li>add positions</li><li>transformer blocks</li><li>head on the class token</li></ol>'),
     dict(h="Choosing", body='<ul><li>Few pictures, no pretraining: small CNN.</li><li>Pretrained ViT available: fine-tune it.</li><li>Smaller patches: finer detail, far more attention work.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>p = x.unfold(2, 2, 2).unfold(3, 2, 2).reshape(B, 16, 4)   # 16 patches of 2 x 2\nt = torch.cat([cls.expand(B, -1, -1), proj(p)], 1) + pos  # 17 tokens\nfor block in blocks: t = block(t)\nlogits = head(norm(t[:, 0]))                               # the class token</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Most of it is plain NumPy and runs in the browser lab; "
          "section 5 trains models and needs PyTorch (Colab or your own computer). It uses the course’s trained ViT from <code>data/</code>.")

NOTEBOOK = [
 ("md", "## 0. Setup: the digits and the course's ViT\n\nLesson 24's 8 x 8 digits with the same split, and the trained ViT's weights."),
 ("code", NB("c1")),
 ("md", "## 1. A picture as a sequence of patches"),
 ("code", NB("c2")),
]
NOTEBOOK += your_turn(1, "patches of any size",
    "Generalise the cut above to any patch size `p` that divides the picture.",
    NB("yt1"), NB("yt1c"), NB("yt1a"))
NOTEBOOK += [
 ("md", "## 2. The whole ViT in NumPy\n\nProjection, class token, positions, two pre-norm blocks and the head, using the trained weights. It also returns the class token's attention in the last layer."),
 ("code", NB("c3")),
 ("md", "## 3. Where it looks\n\nOne test digit of each class with the class token's attention laid over it."),
 ("code", NB("c4")),
]
NOTEBOOK += your_turn(2, "count the tokens",
    "A ViT reads one token per patch plus the class token. Complete `tokens` and compare real picture sizes.",
    NB("yt2"), NB("yt2c"), NB("yt2a"))
NOTEBOOK += [
 ("md", "## 4. What did the position vectors learn?\n\nThe paper found that, in large models, neighbouring patches get similar position vectors. Check ours."),
]
NOTEBOOK += your_turn(3, "compare position vectors",
    "Complete `cosine_matrix`, then the check compares neighbouring positions with distant ones.",
    NB("yt3"), NB("yt3c"), NB("yt3a"))
NOTEBOOK += [
 ("md", "## 5. The data-size race (needs PyTorch)\n\nA CNN and a ViT on 10% and on all of the training digits, one seed. About a minute on a laptop CPU."),
 ("code", NB("c5")),
 ("md", "## 6. Edge corner: weights and time"),
 ("code", NB("c6")),
 ("md", "## Try changing this\n\n- In section 3, cover the patch the model looks at most (set it to 0) and run `vit` again. Does the answer change?\n- In section 5, try 25% of the training digits, or a ViT with 4 x 4 patches.\n- In section 2, swap two patches before projecting. Without the position vectors, would the model notice?"),
]
F = "../lessons/36-vit/"
TERMS = [
 dict(id="vit", name="Vision Transformer", also="ViT", defn="A transformer that reads a picture as a sequence of patch tokens, with a learned class token and position vectors, and gives its answer from the class token.",
      phys=f"The course’s ViT reads an 8 × 8 digit as 16 patches of 2 × 2 pixels plus a class token; with 1,078 training digits it got {pc(FR['vit2_1.0'])} right, with 107 only {pc(FR['vit2_0.1'])}.", first=(F + "#arch", "Lesson 36 · 2 How a ViT reads"), rel=["patch-embedding", "class-token", "transformer-block"]),
 dict(id="patch-embedding", name="Patch embedding", also="patchify, patch projection", defn="Cutting a picture into square patches, flattening each one, and turning it into a vector of the model’s width with one shared linear projection.",
      phys="A 224 × 224 picture in 16 × 16 patches gives 196 patch tokens.", first=(F + "#arch", "Lesson 36 · 2 How a ViT reads"), rel=["vit"]),
 dict(id="class-token", name="Class token", also="[CLS] token", defn="An extra learned token placed in front of the sequence; it belongs to no input part, gathers information through attention, and its final state is used for the answer.",
      phys="In the course’s ViT the answer comes from the class token alone after two blocks.", first=(F + "#arch", "Lesson 36 · 2 How a ViT reads"), rel=["vit", "attention"]),
 dict(id="inductive-bias", name="Inductive bias", also="built-in assumptions", defn="The assumptions a model’s design makes about its data before it learns anything, such as a CNN’s idea that nearby pixels belong together and that a pattern means the same anywhere.",
      phys=f"With 107 training digits, the CNN’s assumptions were worth about {gap(0.1):.0f} points over the ViT; with 1,078, about {gap(1.0):.0f}.", first=(F + "#ours", "Lesson 36 · 3 ViT against CNN"), rel=["vit", "convolution"]),
]
