"""Lesson 37 · Vision-language models and document OCR.
Facts checked at source on 24 Dec 2026:
- LLaVA (Liu, Li, Wu and Lee, arXiv 2304.08485, "Visual Instruction Tuning"): a frozen CLIP ViT-L/14 vision encoder, the Vicuna language
  model, and a trainable projection matrix W, "a simple linear layer", that turns picture features into word-embedding tokens. Stage 1
  trains only W on a filtered CC3M subset; stage 2 trains W and the language model on instruction data.
- Tesseract (github.com/tesseract-ocr/tesseract): Apache-2.0; since version 4 an LSTM-based engine "focused on line recognition".
Experiment (course machine, /home/user/s6/l37): the course's own OCR set (data.py), 32 x 128 strips, labels drawn with open fonts
(DejaVu Sans and Sans Mono, Liberation Sans and Serif, FreeSans; FreeSerif kept back as the new font). Prefix VLM (vlm.py): CNN front end
-> 64 picture tokens -> 3 blocks of d 96, 4 heads -> characters. 40,000 training pictures; results in l37_results.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, your_turn

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l37_results.json")))
C, N, CF = R["clean"], R["noise"], R["conf"]["noise"]["0.7"]
NB = lambda f: open(os.path.join(HERE, "l37_nb", f + ".py")).read().rstrip("\n")
pc = lambda x, d=0: f"{100 * x:.{d}f}%"
L36 = "../36-vit/"; L32 = "../32-pretraining-scaling/"; L34 = "../34-lora/"; L23 = "../23-number-formats/"

S = []
S.append(dict(id="why", toc="Pictures into words", h2="Giving a language model eyes", body=f'''
  <p>A language model reads tokens. A picture is not tokens, but Lesson 36 showed how to make it so: cut it into patches and turn each patch into a vector. A <a href="{G}vlm">vision-language model</a> (VLM) does exactly that, then hands those picture tokens to a language model as if they were the first words of the prompt. The language model then writes about what it “sees”: a caption, an answer, or the text printed in the picture.</p>
  <p>Reading the text in a picture is <a href="{G}ocr">OCR</a>, optical character recognition. It is the most useful thing a small VLM can do on the edge: a part label on a motor, a serial number on a battery, a page of a maintenance manual before it goes into a search index (Lesson 51).</p>
  <p>Think of a mechanic reading a worn label on a motor. Their eyes pass the picture to their brain, and their brain, which knows the part names, writes down the words. When the label is clear they read it letter by letter; when it is smudged they guess from what part names usually look like, and sometimes they guess wrong. Our model behaves the same way, and section 5 measures it.</p>
'''))

STEPS = stepper_html("vlmsteps", "Worked example: one label through the reader",
    "The course’s reader on the practice picture BATT 018. Press Play, or use Back and Next.",
    "Step-through of the reader: picture, CNN features, 64 picture tokens, positions, then the language side writes B, A, T, T, space, 0, 1, 8 and stops",
    viewbox="0 0 560 320")

S.append(dict(id="arch", toc="How a VLM reads", h2="How a VLM is put together", body=f'''
  <p>Every VLM has three parts. The open LLaVA model of 2023 is the clearest example, and its paper names them plainly:</p>
  <ol>
   <li><b>A vision encoder</b> turns the picture into a grid of feature vectors. LLaVA uses a pretrained <a href="{L36}">Vision Transformer</a> (CLIP ViT-L/14) and keeps it frozen.</li>
   <li><b>A <a href="{G}projector">projector</a></b> turns each feature vector into a vector of the language model’s width, so it looks like a word embedding. In LLaVA this is a single trainable matrix, “a simple linear layer”.</li>
   <li><b>A language model</b> reads the picture tokens first, then the text, and writes the answer one token at a time, as in Lesson 32.</li>
  </ol>
  <p>LLaVA trained in two stages: first only the projector, so the picture tokens start to mean something to the language model, then the projector and the language model together on question-and-answer examples. The expensive parts were reused, not trained from zero.</p>
  {STEPS}
  <h3>The prefix mask</h3>
  <p>Lesson 32’s language model used a causal mask: each token sees only the tokens before it. A VLM changes one thing. The picture tokens all see each other, because a picture has no reading order, and every text token sees the whole picture. Only the text stays causal. This is a <a href="{G}prefix-mask">prefix mask</a>: the picture is a prefix that is read whole, then the text follows it one token at a time.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="ours", toc="Our reader", h2="Our experiment: a tiny reader for part labels", body=f'''
  <p>No real VLM could be downloaded on the course machine, so we built one small enough to train in half an hour and to run in your browser. The data is the course’s own: 32 × 128 pixel strips with a drone part label (MOTOR 2207, BATT-018) or a random code of 4 to 9 letters and digits (WN4L0C6), drawn in five open fonts at random sizes and places. 40,000 pictures for training, 1,000 others for testing.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>part</th><th>ours</th><th>LLaVA</th></tr></thead><tbody>
   <tr><td>vision encoder</td><td>two small convolution layers (Lesson 24), trained with the rest</td><td>CLIP ViT-L/14, frozen</td></tr>
   <tr><td>picture tokens</td><td>64 (4 rows × 16 columns, each an 8 × 8 pixel area)</td><td>one per patch</td></tr>
   <tr><td>projector</td><td>one linear layer, 128 → 96</td><td>one linear layer</td></tr>
   <tr><td>language model</td><td>3 blocks, width 96, 4 heads, 40 characters</td><td>Vicuna</td></tr>
   <tr><td>weights</td><td class="num">{R["weights"]:,}</td><td>billions</td></tr>
  </tbody></table></div>
  <p>We first tried the plain ViT front end of Lesson 36: a linear projection of 8 × 8 patches. After 4,000 training steps it still got {pc(R["patch4k"]["cer"])} of characters wrong and not one label right. With the two convolution layers in front, the same 4,000 steps got that down to {pc(R["cnn4k"]["cer"])}. With only 40,000 small pictures, the CNN’s built-in assumptions help, just as Lesson 36 found.</p>
  <p>Then the long run: 16,000 steps, {R["train_seconds"] // 60} minutes on four processor cores. On the 1,000 test pictures the reader gets <b>{pc(C["same"]["exact"], 1)}</b> of labels exactly right, with a <a href="{G}cer">character error rate</a> (CER) of {pc(C["same"]["cer"], 2)} (shown rounded to {pc(C["same"]["cer"], 1)} in the table of section 5): the number of single-character fixes needed, divided by the number of characters.</p>
  <p>The language side helps where it can. Part labels, which follow a pattern it has learned, are read exactly {pc(C["labels"]["exact"], 1)} of the time; random codes, where no letter can be guessed from the others, {pc(C["codes"]["exact"], 1)}. The mistakes it does make are the ones a person makes: W read as V, a 6 read as S.</p>
'''))

S.append(dict(id="lab", toc="Reading lab", h2="Try it: watch the reader look", body='''
  <p>The trained reader runs in your browser, about half a megabyte of weights. Pick a practice picture (✗ marks the three it gets wrong), add noise, or type your own label. Then click a character in the reading to see where the reader looked while writing it.</p>
  <div class="btns" id="opick" role="group" aria-label="Practice pictures"></div>
  <div class="ctl"><label for="otext">Your own label</label><input type="text" id="otext" value="MOTOR 2207" maxlength="12" spellcheck="false" style="min-width:0;font:inherit;padding:6px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg2);color:var(--ink);text-transform:uppercase"><button type="button" class="am-btn" id="odraw">Draw it</button></div>
  <div class="ctl"><label for="onoise">Noise</label><input type="range" id="onoise" min="0" max="0.3" step="0.05" value="0"><output id="onoiseo" class="num">0</output></div>
  <div class="btns" role="group" aria-label="Which reader"><button type="button" class="am-btn" id="omclean" aria-pressed="true">Reader trained on clean pictures</button><button type="button" class="am-btn" id="omnoise" aria-pressed="false">Reader trained with noise</button><button type="button" class="am-btn" id="ojunk">A picture of pure noise</button></div>
  <canvas id="ocv" width="512" height="128" style="width:100%;max-width:512px;border-radius:8px;border:1px solid var(--line);image-rendering:pixelated" role="img" aria-label="The picture being read, with the reader's attention in red"></canvas>
  <div id="ochars" class="btns" role="group" aria-label="Characters of the reading: pick one to see where the reader looked"></div>
  <div class="res" id="ores" aria-live="polite"></div>
  <ol class="try">
   <li>Pick the ✗ pictures. Click the wrong character: was the reader looking at the right place?</li>
   <li>Raise the noise to 0.1 with the clean-trained reader, then switch to the one trained with noise.</li>
   <li>Press “A picture of pure noise” with each reader. Both write something. Which warning tells you not to trust it?</li>
   <li>Type a label and draw it. Your browser’s font is new to the reader, so expect more mistakes than on the practice pictures.</li>
  </ol>
'''))

S.append(dict(id="fails", toc="Where it fails", h2="Where the reader fails, and two fixes", body=f'''
  <p>A model only knows the pictures it was trained on. We tested three kinds of picture it had never seen:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>test pictures</th><th>clean-trained: exact</th><th>CER</th><th>noise-trained: exact</th><th>CER</th></tr></thead><tbody>
   <tr><td>same fonts, clean</td><td class="num">{pc(C["same"]["exact"], 1)}</td><td class="num">{pc(C["same"]["cer"], 1)}</td><td class="num">{pc(N["same"]["exact"], 1)}</td><td class="num">{pc(N["same"]["cer"], 1)}</td></tr>
   <tr><td>a new font (FreeSerif)</td><td class="num">{pc(C["new_font"]["exact"], 1)}</td><td class="num">{pc(C["new_font"]["cer"], 1)}</td><td class="num">{pc(N["new_font"]["exact"], 1)}</td><td class="num">{pc(N["new_font"]["cer"], 1)}</td></tr>
   <tr><td>noise of strength 0.1</td><td class="num">{pc(C["n01"]["exact"], 1)}</td><td class="num">{pc(C["n01"]["cer"])}</td><td class="num">{pc(N["n01"]["exact"], 1)}</td><td class="num">{pc(N["n01"]["cer"], 1)}</td></tr>
   <tr><td>noise of strength 0.2</td><td class="num">{pc(C["n02"]["exact"], 1)}</td><td class="num">{pc(C["n02"]["cer"])}</td><td class="num">{pc(N["n02"]["exact"], 1)}</td><td class="num">{pc(N["n02"]["cer"], 1)}</td></tr>
  </tbody></table></div>
  <p>A new font costs the clean-trained reader almost half its exact readings. Noise is worse: at 0.1 it reads almost nothing right, and the CER passes 100% at 0.2 because it writes long strings of wrong characters, more edits than the label has letters. That is <a href="{G}distribution-shift">distribution shift</a>: the test pictures no longer look like the training pictures.</p>
  <h3>Fix 1: train on what you will meet</h3>
  <p>We trained the reader for {N["seconds"] // 60} more minutes with noise added to half of each batch. At noise 0.1 it now reads {pc(N["n01"]["exact"])} exactly instead of {pc(C["n01"]["exact"], 1)}. The price was small: clean pictures fell from {pc(C["same"]["exact"], 1)} to {pc(N["same"]["exact"], 1)}. The new font did not improve, because noise was not its problem; it needs pictures in more fonts.</p>
  <h3>Fix 2: know when not to trust it</h3>
  <p>On a picture of pure noise, the clean-trained reader writes things like <code>{C["noise_pic"][0]}</code>. The noise-trained one writes something worse, because it looks real: <code>{N["noise_pic"][1]}</code>, <code>{N["noise_pic"][7]}</code>. It never learned to say “there is no text here”. Large VLMs do the same when they describe things that are not in the picture; it is called <a href="{G}hallucination">hallucination</a>.</p>
  <p>A cheap guard is the model’s own confidence. Each character comes with a probability. If any character of a reading is below 0.7, send it to a person. On the noise-trained reader this rule flagged all 200 pure-noise pictures we tried, {pc(CF["clean_wrong_flagged"])} of its wrong readings of clean labels, and only {pc(CF["clean_right_flagged"])} of its right ones.</p>
  <p>It cannot catch a confident mistake, so for anything that matters, check the reading against something else: a list of known part numbers, or a checksum on a serial number.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="real", toc="Real open models", h2="Real open models: what goes here", body=f'''
  <div class="note"><p><b>Measurements of real open models will be added here.</b> The course machine could not download model weights when this lesson was written, so this section names the tools and what we will measure, and holds no figures for them yet. Everything else on this page was measured on the course’s own reader.</p></div>
  <p>Two families of open tools read text from pictures:</p>
  <ul>
   <li><b>Classic OCR engines.</b> <a href="https://github.com/tesseract-ocr/tesseract">Tesseract</a> (Apache-2.0) has used an LSTM line reader since version 4. It is small, fast, runs on a CPU and has no language model to make things up, but it expects clean printed text laid out in lines.</li>
   <li><b>Small open-weight VLMs.</b> The LLaVA recipe of this page, built with an open vision encoder and an open language model. They can read messy labels and answer questions about a page, but they need far more memory, and they can hallucinate.</li>
  </ul>
  <p>When weights can be downloaded, this section will report, on the same test pictures and on the course machine: exact readings and CER on clean, new-font and noisy labels; what each writes on a blank and a pure-noise picture; time per label; and memory, at full precision and quantised as in <a href="{L23}">Lesson 23</a>.</p>
  <p>Until then, the notebook’s section 5, “Adapt the reader to a new font”, shows how to adapt our own reader: 300 steps on a font it had never seen took it from 82% to 93% exact, while the old practice pictures fell from 95% to 85%.</p>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: reading on a small device", body=f'''
  <ul>
   <li><b>Measured, size:</b> {R["weights"]:,} weights, {R["f16"]["clean"]["bytes"] / 1e6:.2f} MB stored as 16-bit numbers. Rounding to 16 bits changed none of the 1,000 test readings.</li>
   <li><b>Measured, speed:</b> the lab’s plain JavaScript reads one label in about 76 ms in Node.js 22 on the course machine (it recomputes the text side for every character); the notebook’s NumPy version about 30 ms. A small board will be slower: time it there.</li>
   <li><b>Picture tokens cost context:</b> a 224 × 224 picture in 14 × 14 patches is 16 × 16 = 256 picture tokens before the question starts; 448 × 448 is 1,024. On a small device, picture size is the first thing to choose. Crop to the label before reading it.</li>
   <li><b>The picture is read once:</b> picture tokens never look at the text, so their keys and values can be computed once and kept, like the KV cache of <a href="../35-local-inference/">Lesson 35</a>. Only the text side runs for each new character.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where reading machines are used", body='''
  <ul>
   <li><b>Stores and workshops:</b> reading part numbers and serial labels into a stock list, with a check against the known parts list before anything is changed.</li>
   <li><b>Documents into search:</b> scanned manuals and forms become text, then chunks in a retrieval index; Stage 9 builds that pipeline. Here OCR mistakes become search mistakes, so the error rate matters.</li>
   <li><b>Field devices:</b> a phone or a small board reads a meter, a number plate or a sign without sending the picture anywhere.</li>
   <li><b>Accessibility:</b> reading printed text aloud for someone who cannot see it.</li>
  </ul>
'''))

S.append(dict(id="further", toc="The language side helps", num=False, fold=True, h2="Why part labels are read better than codes", body=f'''
  <p>On part labels the reader is wrong in {pc(1 - C["labels"]["exact"], 1)} of cases; on random codes in {pc(1 - C["codes"]["exact"], 1)}. Both are drawn the same way, so the difference is the language side. After “MOT” the only label word it knows is MOTOR, so the next two letters are nearly free; in a random code every letter must be seen.</p>
  <p>This is the same language model that, on pure noise, invents labels that look real. Its knowledge of what text usually says is a help on clear pictures and a danger on unclear ones.</p>
'''))

ROUTE = [("The idea", "Sections 1–2 · pictures into words, how a VLM is built", ["why", "arch"]),
         ("The evidence", "Sections 3–5 · our reader, the lab, where it fails", ["ours", "lab", "fails"]),
         ("Use it and prove it", "Sections 6–8, the quiz, then the notebook", ["real", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In LLaVA, which part was trained in the first stage?", ["The vision encoder", "Only the projector", "The whole model, end to end", "Only the language model"], 1, "Stage 1 trains only the matrix W, so picture tokens start to make sense to the frozen language model.",
   ["It stays frozen throughout.", None, "That would mean retraining the costly parts.", "The language model joins in stage 2."]],
  ["In a prefix mask, what may a picture token look at?", ["Only the picture tokens before it", "The whole picture, but no text", "The whole picture and all the text after it", "Nothing but itself"], 1, "A picture has no reading order, so its tokens see each other; they never see the text.",
   ["That would force a reading order on the picture.", None, "Then the picture would depend on the answer being written.", "Then the picture tokens could not combine information."]],
 ],
 "q2": [
  ["The noise-trained reader writes “ARM-0356” for a picture of pure noise. What is this?", ["A correct reading", "A hallucination", "A training bug", "A rounding error from 16-bit weights"], 1, "It writes plausible text that is not in the picture, as large VLMs sometimes do.",
   ["There is no text in the picture.", None, "It is how such a model behaves.", "The 16-bit weights changed no reading."]],
  ["Which change fixed the noisy pictures best?", ["A bigger confidence threshold", "Training with noise added", "Rounding the weights to 16 bits", "Training for longer on clean pictures"], 1, f"At noise 0.1: {pc(C['n01']['exact'], 1)} exact before, {pc(N['n01']['exact'])} after.",
   ["That flags readings, it does not fix them.", None, "That changed nothing.", "The clean run was already long."]],
 ],
 "final": [
  ["What does the projector in a VLM do?", ["It shrinks the picture to fewer pixels", "It turns picture features into vectors of the language model’s width", "It decides which part of the picture to crop before the model reads it at all", "It turns the text answer back into a picture"], 1, "Picture features and word embeddings have different sizes and meanings; the projector maps one to the other.",
   ["The encoder sees the whole picture.", None, "Cropping happens before the model, if at all.", "VLMs write text, not pictures."]],
  ["A 336 × 336 picture is cut into 14 × 14 patches. How many picture tokens?", ["24", "576", "1,024", "196"], 1, "336 ÷ 14 = 24 a side, and 24 × 24 = 576.",
   ["That is one side only.", None, "That is a 448 × 448 picture.", "That is 196 = 14 × 14, a 196-pixel picture."]],
  ["Our reader’s CER is 0.55%. What does that mean?", ["0.55% of labels are wrong", "About one character fix per 180 characters", "It is 99.45% sure of every single character it reads", "It reads 0.55 labels a second"], 1, "Character error rate: edits needed divided by characters; 1 ÷ 0.0055 is about 180.",
   ["That is the exact-match rate, a different number.", None, "Confidence is a separate thing.", "It is a rate of errors, not speed."]],
  ["Why can the CER be more than 100%?", ["A bug in how it was counted", "The reader can write more wrong characters than the label has", "The test labels were empty", "Noise adds extra characters to the true label, so the label gets longer"], 1, "Every extra wrong character is another edit, so a long wrong reading of a short label costs more than its length.",
   ["It is how edit distance works.", None, "All labels had 4 to 10 characters.", "The true labels are unchanged."]],
  ["Why were part labels read better than random codes?", ["They were drawn in larger letters", "The language side knows the label words", "There were more of them in the test", "Codes use letters that the reader never saw in training"], 1, "After “MOT” only MOTOR fits; in a random code every letter must be seen.",
   ["Both were drawn the same way.", None, "There were about 500 of each.", "Codes use the same 40 characters."]],
  ["A new font cut exact readings almost in half. What is the right fix?", ["Add noise to the training pictures", "Train on pictures in more fonts", "Lower the confidence threshold", "Use a bigger language side"], 1, "The problem is the new letter shapes; the reader must see more of them. The notebook’s last section does this.",
   ["Noise training left the new font no better.", None, "That hides mistakes, it does not fix them.", "The language side cannot see shapes it never learned."]],
  ["Every character of a reading is above 0.99 confidence. What can you safely say?", ["The reading is right", "The model saw nothing unusual, but it can still be wrong", "The picture is clean", "The reading came from a part label"], 1, "Confidence catches many mistakes, not all; check important readings against a known list.",
   ["Confident mistakes happen.", None, "Confidence says nothing direct about the picture.", "Codes can be read with high confidence too."]],
  ["On a small board, what saves the most work for a VLM?", ["A longer text answer", "A smaller or cropped picture", "More attention heads", "A bigger vocabulary"], 1, "Picture tokens grow with the square of the side; fewer tokens mean less work for every layer.",
   ["Longer answers cost more.", None, "More heads cost more.", "A bigger vocabulary costs more."]],
 ],
}

STEPSJS = r'''
const OS=[['The picture','A 32 × 128 strip, one brightness value per pixel.','32 × 128 = 4,096 numbers'],
 ['CNN features','Two 3 × 3 convolutions, each followed by 2 × 2 pooling: 32 feature maps of 8 × 32.','32 maps × 8 × 32'],
 ['64 picture tokens','Each 2 × 2 cell of the maps, 128 numbers, goes through the projector to 96 numbers: 4 rows × 16 columns.','64 tokens × 96'],
 ['Positions','Each picture token adds its own learned position, so the model knows left from right.','tokens + positions'],
 ['Start writing','A start token follows the picture. The blocks run with the prefix mask; the last token’s output gives a probability for each of 40 characters.','first character: B'],
 ['One character at a time','The written character is added and the model runs again. Each new character looks at a different place in the picture.','B → A → T → T'],
 ['Stop','After 8 characters the most likely next token is the end token, so the reader stops.','BATT 018']];
function drawOcr(st){let h='';const x0=20,y0=30,cw=4,txt='BATT 018',shown=st<4?0:st===4?1:st===5?4:8;
 h+=`<rect x="${x0}" y="${y0}" width="512" height="128" rx="6" style="fill:var(--bg2);stroke:var(--line)"/>`;
 h+=`<text x="${x0+70}" y="${y0+86}" style="font:600 56px var(--f-body);fill:var(--ink);opacity:${st>=1?0.35:0.95}">BATT 018</text>`;
 if(st>=1){for(let r=0;r<4;r++)for(let q=0;q<16;q++){h+=`<rect x="${x0+q*32}" y="${y0+r*32}" width="32" height="32" style="fill:none;stroke:var(--line)"/>`}}
 if(st>=2){for(let r=0;r<4;r++)for(let q=0;q<16;q++){const lit=(r===1||r===2)&&q>=2&&q<=13;h+=`<circle cx="${x0+q*32+16}" cy="${y0+r*32+16}" r="${lit?6:4}" style="fill:${lit?'var(--hot)':'var(--mute)'};opacity:${lit?0.7:0.35}"/>`}}
 if(st===3)h+=`<text x="${x0}" y="${y0+150}" style="font:12px var(--f-body);fill:var(--mute)">each token knows its row and column</text>`;
 if(st>=4){const look=[3,4,5,6,8,9,10,11];const k=Math.min(shown,8)-1;if(k>=0&&st<6){const q=look[k];h+=`<rect x="${x0+q*32-16}" y="${y0+24}" width="64" height="80" rx="6" style="fill:var(--hot);opacity:0.25"/>`}
  for(let i=0;i<8;i++){const on=i<shown;h+=`<rect x="${x0+i*44}" y="${y0+180}" width="38" height="44" rx="6" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:var(--line)"/>`;if(on)h+=`<text x="${x0+i*44+19}" y="${y0+210}" text-anchor="middle" style="font:600 20px var(--f-mono);fill:var(--ink)">${txt[i]===' '?'␣':txt[i]}</text>`}
  if(st===6)h+=`<text x="${x0+8*44+6}" y="${y0+210}" style="font:600 14px var(--f-body);fill:var(--hot)">end</text>`}
 return h}
AM.stepper('vlmsteps',{steps:OS,draw:drawOcr});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
@@VLM@@
const PICK=[0,3,9,12,14,19,23,29,32,34,35,36],WRONG=new Set([14,34,35]);
let M={},which='clean',D=null,base=null,pic=null,res=null,sel=0,seed=1;
function rng(s){return()=>{s+=0x6D2B79F5;let t=s;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296}}
function gauss(r){let u=0,v=0;while(!u)u=r();while(!v)v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function withNoise(src){const s=+$('onoise').value;if(!s)return src.slice();const r=rng(seed),o=new Float32Array(4096);for(let i=0;i<4096;i++)o[i]=Math.min(1,Math.max(0,src[i]+s*gauss(r)));return o}
async function reader(){if(!M[which]){$('ores').textContent='Loading the reader…';M[which]=await VLM.load('reader-'+which+'.bin')}return M[which]}
function paint(){const cv=$('ocv'),g=cv.getContext('2d'),im=g.createImageData(128,32);for(let i=0;i<4096;i++){const v=Math.round(pic[i]*255);im.data.set([v,v,v,255],i*4)}
 const tmp=document.createElement('canvas');tmp.width=128;tmp.height=32;tmp.getContext('2d').putImageData(im,0,0);g.imageSmoothingEnabled=false;g.drawImage(tmp,0,0,512,128);
 if(res&&res.attn[sel]){const a=res.attn[sel],mx=Math.max(...a);g.fillStyle='rgb(230,60,60)';for(let k=0;k<64;k++){g.globalAlpha=0.6*a[k]/mx;g.fillRect((k%16)*32,Math.floor(k/16)*32,32,32)}g.globalAlpha=1}}
function chips(){const box=$('ochars');box.innerHTML='';if(!res)return;[...res.text].forEach((c,i)=>{const b=document.createElement('button');b.type='button';b.className='am-btn';b.textContent=(c===' '?'␣':c)+' '+Math.round(100*res.probs[i])+'%';
  b.setAttribute('aria-pressed',i===sel);b.setAttribute('aria-label','character '+(i+1)+', '+(c===' '?'space':c)+', '+Math.round(100*res.probs[i])+' percent sure');if(res.probs[i]<0.7)b.style.borderColor='var(--hot)';b.onclick=()=>{sel=i;chips();paint()};box.appendChild(b)})}
async function run(){if(!base)return;const m=await reader();pic=withNoise(base);res=VLM.read(m,pic);sel=0;chips();paint();
 const low=res.probs.length?Math.min(...res.probs):0,flag=!res.probs.length||low<0.7;
 $('ores').innerHTML=`<div><span>The reader writes</span><b class="num">${res.text?res.text.replace(/ /g,'␣'):'(nothing)'}</b></div><div><span>Lowest character confidence</span><b class="num">${res.probs.length?(100*low).toFixed(0)+'%':'none'}</b></div><div><span>Verdict</span><b>${flag?'check this reading':'looks trustworthy'}</b></div>`}
function useBase(b){base=b;seed++;run()}
function drawText(){const t=$('otext').value.toUpperCase().replace(/[^ \-./0-9A-Z]/g,'').slice(0,12);$('otext').value=t;const c=document.createElement('canvas');c.width=128;c.height=32;const g=c.getContext('2d');g.fillStyle='#000';g.fillRect(0,0,128,32);
 let size=18;g.font=size+'px sans-serif';let w=g.measureText(t).width;if(w>124){size=Math.max(10,Math.floor(size*124/w));g.font=size+'px sans-serif';w=g.measureText(t).width}
 g.fillStyle='rgb(230,230,230)';g.textBaseline='top';g.fillText(t,Math.max(1,(128-w)/2),(32-size)/2);const d=g.getImageData(0,0,128,32).data,o=new Float32Array(4096);for(let i=0;i<4096;i++)o[i]=d[i*4]/255;
 document.querySelectorAll('#opick button').forEach(x=>x.setAttribute('aria-pressed','false'));useBase(o)}
$('odraw').onclick=drawText;$('otext').addEventListener('keydown',e=>{if(e.key==='Enter')drawText()});
$('onoise').oninput=()=>{$('onoiseo').textContent=$('onoise').value;run()};
$('omclean').onclick=()=>{which='clean';$('omclean').setAttribute('aria-pressed','true');$('omnoise').setAttribute('aria-pressed','false');run()};
$('omnoise').onclick=()=>{which='noise';$('omnoise').setAttribute('aria-pressed','true');$('omclean').setAttribute('aria-pressed','false');run()};
$('ojunk').onclick=()=>{const r=rng(seed*7+3),o=new Float32Array(4096);for(let i=0;i<4096;i++)o[i]=Math.min(1,Math.max(0,0.2+0.25*gauss(r)));document.querySelectorAll('#opick button').forEach(x=>x.setAttribute('aria-pressed','false'));useBase(o)};
fetch('ocr-lab-pics.json').then(r=>{if(!r.ok)throw new Error('status '+r.status);return r.json()}).then(async d=>{D=d;const box=$('opick');
 PICK.forEach(i=>{const b=document.createElement('button');b.type='button';b.textContent=d.texts[i]+(WRONG.has(i)?' ✗':'');b.setAttribute('aria-pressed','false');b.setAttribute('aria-label','practice picture '+d.texts[i]+(WRONG.has(i)?', the reader gets it wrong':''));
  b.onclick=()=>{const raw=atob(d.pics[i]),o=new Float32Array(4096);for(let k=0;k<4096;k++)o[k]=raw.charCodeAt(k)/255;box.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));useBase(o)};box.appendChild(b)});
 box.firstChild.click()}).catch(e=>{$('ores').textContent='The reader could not be loaded ('+(e&&e.message||e)+'). Reload the page to try again.'});
'''
LABJS = LABJS.replace("@@VLM@@", open(os.path.join(HERE, "l37_vlm.js")).read())

LESSON = dict(
    num=37, slug="37-vision-language-ocr", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="vlm",
    title="Vision-language models and document OCR", short="Vision-language models",
    lede="Put eyes in front of a language model. You will see how a VLM turns a picture into tokens, train a tiny one that reads drone part labels, watch where it looks in your browser, break it with a new font and noise, and fix it.",
    minutes=50, needs="needs Lessons 32 and 36",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-37-vision-language-ocr.ipynb",
    nb_note="Sections 1 to 5 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 6 fine-tunes the reader with PyTorch, so run it in Colab or on your own computer. The two trained readers and the practice pictures sit in <code>data/</code>; Colab fetches them once.",
    nb_intro="Now build it yourself. The notebook runs the course’s reader in plain NumPy, draws where it looks for each character, builds the prefix mask, measures the character error rate, adds a confidence guard, and, with PyTorch, adapts the reader to a font it has never seen.",
    keyterms=[("vlm", "vision-language model"), ("projector", "projector"), ("prefix-mask", "prefix mask"), ("ocr", "OCR"), ("cer", "character error rate"), ("hallucination", "hallucination")],
    prev=("Lesson 36 · Vision Transformer", "Pictures as sequences of patches.", "../36-vit/"),
    next=("Lesson 38 · Diffusion", "Making pictures from noise.", "../38-diffusion/"),
    next_text="Next, Lesson 38: run the arrow the other way. Instead of reading a picture, make one, by learning to remove noise step by step.",
    read='The paper: Liu and others, <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a> (2023), the LLaVA paper: section 4 (the architecture and the two training stages) is short and clear. For classic OCR, the <a href="https://github.com/tesseract-ocr/tesseract">Tesseract</a> project’s own documentation.',
)

CHEAT = dict(
    lede="Vision encoder, projector, language model, joined by a prefix mask. Prints on one sheet.",
    key_aria="picture tokens equal picture side over patch side squared; character error rate equals edits over characters",
    key=[(None, "picture tokens = (side ÷ patch)²", "Tokens", "224, 14 → 256"), ("and", "CER = edits ÷ characters", "Error rate", "0.55% ≈ 1 in 180")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#vlm">vision-language model</a> turns a picture into tokens with a vision encoder and a <a href="../../../glossary/#projector">projector</a>, then a language model reads them first, under a <a href="../../../glossary/#prefix-mask">prefix mask</a>, and writes the answer. <a href="../../../glossary/#ocr">OCR</a> is its most useful edge job.</p>'),
     dict(h="Measured, exact readings", body=f'<table><tr><td>clean test labels</td><td class="eq">{pc(C["same"]["exact"], 1)}</td></tr><tr><td>new font</td><td class="eq">{pc(C["new_font"]["exact"], 1)}</td></tr><tr><td>noise 0.1, clean-trained</td><td class="eq">{pc(C["n01"]["exact"], 1)}</td></tr><tr><td>noise 0.1, noise-trained</td><td class="eq">{pc(N["n01"]["exact"], 1)}</td></tr></table>'),
     dict(h="Trust rules", body='<ul><li>Train on pictures like the ones you will meet.</li><li>Flag any character below 0.7 confidence.</li><li>Check readings against a known list.</li><li>Expect made-up text on empty pictures.</li></ul>'),
     dict(h="On a small device", body='<ul><li>Crop to the text first.</li><li>Fewer picture tokens: less work everywhere.</li><li>Picture keys and values: compute once.</li><li>16-bit weights changed no reading here.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>pic_tokens = projector(encoder(picture)) + positions      # 64 tokens\nx = concat(pic_tokens, embed(text_so_far))\ny = blocks(x, prefix_mask)                                 # picture whole, text causal\nnext_char = argmax(head(y[-1]))</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 5 are plain NumPy and run in the browser lab; "
          "section 6 fine-tunes with PyTorch (Colab or your own computer). It uses the course’s two trained readers from <code>data/</code>.")

NOTEBOOK = [
 ("md", "## 0. Setup: the readers and the practice pictures\n\nTwo trained readers (one trained on clean pictures, one also with noise), stored as 16-bit numbers, and 40 practice pictures the readers never trained on."),
 ("code", NB("c1")),
 ("md", "## 1. The reader in NumPy\n\nThe vision side (two convolutions, the projector, positions), then three transformer blocks with the prefix mask, then one character at a time."),
 ("code", NB("c2")),
 ("md", "## 2. Where it looks\n\nFor each character it writes, the reader's last block attends to the 64 picture tokens. Red shows where."),
 ("code", NB("c3")),
]
NOTEBOOK += your_turn(1, "build the prefix mask",
    "Write the prefix mask yourself: picture tokens see the whole picture and no text; text tokens see the whole picture and the text up to themselves.",
    NB("yt1"), NB("yt1c"), NB("yt1a"))
NOTEBOOK += [
 ("md", "## 3. Noise, and pictures with no text\n\nThe same 20 pictures with noise of strength 0.2, read by both readers, then pictures of pure noise."),
 ("code", NB("c4")),
]
NOTEBOOK += your_turn(2, "the character error rate",
    "The character error rate counts the fewest single-character fixes. Complete the edit distance (Lesson 1's idea of comparing, applied to strings).",
    NB("yt2"), NB("yt2c"), NB("yt2a"))
NOTEBOOK += your_turn(3, "a confidence guard",
    "Complete `needs_check` so that weak readings go to a person.",
    NB("yt3"), NB("yt3c"), NB("yt3a"))
NOTEBOOK += [
 ("md", "## 4. Edge corner: size, speed and picture tokens"),
 ("code", NB("c6")),
 ("md", "## 5. Adapt the reader to a new font (needs PyTorch)\n\nPillow's built-in font is new to the reader. Measure it, fine-tune for 300 steps on 3,000 pictures in that font, and measure again, on the new font and on the old practice pictures. About a minute on a laptop CPU."),
 ("code", NB("c5")),
 ("md", "## Try changing this\n\n- In section 5, mix the practice pictures into the fine-tuning batches. Does the old score stop falling? (Lesson 34 met the same problem.)\n- In section 3, try noise 0.1 and 0.3. Where does the noise-trained reader give up?\n- In your confidence guard, try thresholds 0.5 and 0.9 on the noisy pictures. How many right readings does each one flag?"),
]

F = "../lessons/37-vision-language-ocr/"
TERMS = [
 dict(id="vlm", name="Vision-language model", also="VLM, multimodal model", defn="A model that turns a picture into tokens with a vision encoder and a projector, then lets a language model read them before the text and write an answer.",
      phys=f"The course’s reader is a tiny VLM: 64 picture tokens, 3 blocks, {R['weights']:,} weights; it reads {pc(C['same']['exact'], 1)} of its test labels exactly.", first=(F + "#arch", "Lesson 37 · 2 How a VLM is put together"), rel=["vit", "projector", "prefix-mask"]),
 dict(id="projector", name="Projector", also="vision-language connector, adapter", defn="The layer that maps the vision encoder’s features to vectors of the language model’s width, so picture features can be read like word embeddings.",
      phys="In LLaVA it is a single trainable matrix; in the course’s reader, one linear layer from 128 to 96 numbers.", first=(F + "#arch", "Lesson 37 · 2 How a VLM is put together"), rel=["vlm"]),
 dict(id="prefix-mask", name="Prefix mask", also="prefix-LM mask", defn="An attention mask in which the first tokens (the prefix, such as a picture) all see each other and are seen by everything after them, while the rest stays causal.",
      phys="In the course’s reader, the 64 picture tokens see each other and never the text; each character sees the whole picture and the characters before it.", first=(F + "#arch", "Lesson 37 · 2 How a VLM is put together"), rel=["causal-mask", "vlm"]),
 dict(id="ocr", name="OCR", also="optical character recognition", defn="Reading the text in a picture and writing it out as characters.",
      phys="Reading MOTOR 2207 off a photo of a motor label, or a scanned manual page into searchable text.", first=(F + "#why", "Lesson 37 · 1 Giving a language model eyes"), rel=["vlm", "cer"]),
 dict(id="cer", name="Character error rate", also="CER", defn="The fewest single-character insertions, deletions and swaps that turn the readings into the true texts, divided by the number of true characters.",
      phys=f"The course’s reader has a CER of {pc(C['same']['cer'], 2)} on clean labels, about one fix in 180 characters; above 100% means it writes more wrong characters than the label has.", first=(F + "#ours", "Lesson 37 · 3 Our reader"), rel=["ocr"]),
 dict(id="hallucination", name="Hallucination", also="confabulation", defn="A model output that sounds right but is not supported by the input, such as text read from a picture that has none.",
      phys=f"Shown a picture of pure noise, the course’s noise-trained reader writes labels such as {N['noise_pic'][1]}.", first=(F + "#fails", "Lesson 37 · 5 Where it fails"), rel=["vlm", "distribution-shift"]),
 dict(id="distribution-shift", name="Distribution shift", also="dataset shift, domain shift", defn="When the data a model meets in use differs from the data it was trained on, so its tested accuracy no longer holds.",
      phys=f"A font the reader never saw cut its exact readings from {pc(C['same']['exact'])} to {pc(C['new_font']['exact'])}.", first=(F + "#fails", "Lesson 37 · 5 Where it fails"), rel=["hallucination"]),
]
