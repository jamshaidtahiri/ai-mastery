"""Lesson 32 · LLMs: tokens, pretraining and sampling.
Worked numbers (all recomputed in the notebook):
BPE on sing x10, ring x5, rung x12, sung x4, sings x5: merges ng (36), ing (20), ung (16), sing (15), rung (12); 'singing' -> sing ing.
UTF-8: 'Pakistan' 8 characters, 8 bytes; 'پاکستان' 7 characters, 14 bytes. 'Lahore' 6/6; 'لاہور' 5/10.
Cross-entropy: p = 0.9 -> 0.105; p = 0.5 -> 0.693; uniform over 65 characters -> ln 65 = 4.174 (the model's loss at step 1 was 4.15).
Softmax of logits (2, 1, 0): T 1 -> 0.665 0.245 0.090; T 0.5 -> 0.867 0.117 0.016; T 2 -> 0.506 0.307 0.186.
Top-p 0.9 at T 1: keep 0.665 + 0.245 = 0.910 >= 0.9, renormalise -> 0.731, 0.269.
Qwen3: byte-level BPE, 151,669 tokens in the tokenizer (Qwen3 Technical Report, arXiv 2505.09388); embedding table 151,936 rows (config);
pretrained on 36 trillion tokens covering up to 119 languages and dialects (same report).
The page's model: trained on the course machine, see /home/user/s6/l32 (train.py, charlm.py, export.py); numbers in MODEL below."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, models_table, your_turn

G = "../../glossary/#"
MODEL = json.load(open(os.path.join(os.path.dirname(__file__), "l32_model.json")))
M = MODEL

STEPS = stepper_html("writesteps", "Worked example: one turn of the writing loop",
    "How the model on this page adds one character. Press Play, or use Back and Next.",
    "Step-through of one turn of text generation: text, token IDs, blocks, logits, temperature, top-p, pick and append", "0 0 440 290")

S = []
S.append(dict(id="why", toc="What a model does", h2="What a language model does: guess the next piece", body=f'''
  <p>A <a href="{G}language-model">language model</a> does one small thing. Given some text, it gives a probability to every piece of text that could come next. To write, it picks one piece, adds it to the end, and asks again. A whole essay is that loop run a few thousand times.</p>
  <p>Your phone keyboard does a tiny version: after “see you” it offers “tomorrow”, “soon” and “later”. A large model does the same with a far better sense of what came before, because it is a stack of the transformer blocks from Lesson 31 that has read a large share of the written internet.</p>
  <p>This lesson builds that loop in three parts:</p>
  <ul>
   <li><b>Tokens:</b> how text is cut into the pieces the model guesses.</li>
   <li><b>Pretraining:</b> how guessing the next piece, trillions of times, teaches a model about language and the world.</li>
   <li><b>Sampling:</b> how the model’s probabilities become a choice, and how temperature and top-p change what it writes.</li>
  </ul>
  <p>On this page a real, small model trained for this course writes Shakespeare-like text in your browser, and you can change how it picks.</p>
'''))

S.append(dict(id="tokens", toc="Tokens", h2="Tokens: cutting text into pieces", body=f'''
  <p>A model cannot read letters; it reads numbers. So text is first cut into <a href="{G}token">tokens</a>, and each token gets an ID, a row in the embedding table of Lesson 31. There are three ways to cut:</p>
  <ul>
   <li><b>Characters:</b> a small vocabulary (the model on this page uses {M["vocab"]}), but every word costs many steps, and the model must learn spelling.</li>
   <li><b>Whole words:</b> few steps, but the vocabulary explodes, and a word never seen in training has no ID at all.</li>
   <li><b>Subwords:</b> the middle road every open model uses. Common words are one token; rare words split into common pieces.</li>
  </ul>
  <p>The usual way to find subwords is <a href="{G}bpe">byte-pair encoding</a>, BPE. Start from single characters, count which neighbouring pair appears most often, merge it into one new token, and repeat until the vocabulary is as big as you want.</p>
  <h3>Worked example: five merges by hand</h3>
  <p>A tiny text: “sing” 10 times, “ring” 5, “rung” 12, “sung” 4 and “sings” 5.</p>
  <ul>
   <li>Merge 1: n + g appears 36 times (in every word), so “ng” becomes a token.</li>
   <li>Merge 2: i + ng, 20 times (sing, ring, sings), gives “ing”.</li>
   <li>Merge 3: u + ng, 16 times, gives “ung”.</li>
   <li>Merge 4: s + ing, 15 times, gives “sing”. Merge 5: r + ung, 12 times, gives “rung”.</li>
  </ul>
  <p>Now a word the text never had, “singing”, splits as sing + ing: two tokens, both meaningful. That is the physical meaning of subwords: common endings and stems such as “ing” become pieces of their own, the way a reader sees “sing-ing” at a glance.</p>
  <h3>Bytes, not letters</h3>
  <p>Open models start from the 256 possible bytes rather than letters, so any text in any script has a spelling, emoji included. The catch is that scripts differ in cost.</p>
  <p>In UTF-8, “Pakistan” is 8 characters and 8 bytes; “پاکستان” is 7 characters but 14 bytes, because each Urdu letter takes two. A tokenizer that saw little Urdu in training learned few Urdu merges, so the same sentence costs more tokens, which means more of the context window and more time.</p>
  <p>Qwen3’s tokenizer is byte-level BPE with 151,669 tokens. Its embedding table, from Lesson 31, has 151,936 rows: a few hundred spare rows round it up to a size computers handle well.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="pretrain", toc="Pretraining", h2="Pretraining: learning by guessing the next token", body=f'''
  <p>Pretraining needs no labels. Take any text, and at every position the next token is the right answer. One window of 128 characters gives 128 training examples at once, because the causal mask of Lesson 28 stops each position from seeing the answer.</p>
  <p>The score is <a href="{G}cross-entropy">cross-entropy</a> from Lesson 6: minus the log of the probability the model gave to the token that really came next.</p>
  <h3>Worked example: what the loss means</h3>
  <ul>
   <li>The model gives the right next character 0.9: loss −ln 0.9 = 0.105. Gives it 0.5: loss 0.693.</li>
   <li>A model that knows nothing spreads 1 ÷ {M["vocab"]} over {M["vocab"]} characters: loss ln {M["vocab"]} = {M["ln_vocab"]}. Our model started at {M["loss0"]}, which is exactly that: it knew nothing.</li>
   <li><a href="{G}perplexity">Perplexity</a> is e to the loss: how many choices the model is, in effect, torn between. The model this page uses scores {M["val"]} on text it never saw, a perplexity of {M["ppl"]}: about {M["ppl_round"]} likely characters at each step instead of {M["vocab"]}.</li>
  </ul>
  <p>Why does such a plain task teach so much? To guess the next word of “The capital of Pakistan is”, a model has to know a fact. To finish a line of Python, it has to follow the code. Guessing well, across trillions of tokens, forces the model to store grammar, facts and patterns of reasoning in its weights.</p>
'''))

S.append(dict(id="ours", toc="Our model", h2="The model on this page", body=f'''
  <p>To see pretraining happen, the course trained a small model on Tiny Shakespeare: about 1.1 million characters of Shakespeare’s plays, which are in the public domain, collected by Andrej Karpathy for his char-rnn project. It is Lesson 31’s modern block (RMSNorm, RoPE, SwiGLU), {M["layers"]} blocks of width {M["d"]}, {M["params_txt"]} weights, reading characters with a window of {M["ctx"]}.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>training step</th>{M["head_cells"]}</tr></thead><tbody>
   <tr><td>loss on unseen text</td>{M["val_cells"]}</tr>
   <tr><td>loss on one training batch</td>{M["train_cells"]}</tr>
   <tr><td>minutes so far</td>{M["min_cells"]}</tr>
  </tbody></table></div>
  <p class="small">Course machine: cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the processor. Batches of 32 windows of {M["ctx"]} characters; loss averaged over 40 batches from the last tenth of the text, which training never saw.</p>
  <p>Look along the two loss rows. Up to about step 2,500 both fell. After that the loss on training text kept falling, to {M["train5000"]} by step 5,000, while the loss on unseen text crept back up to {M["val5000"]}.</p>
  <p>The model had started to memorise its million characters instead of learning what they have in common: overfitting, the trap of Lesson 9. So the course kept the model saved at step 2,500, which is Lesson 9’s early stopping; on unseen text it scores {M["val"]}. Real pretraining rarely meets this, because it sees most of its text only once.</p>
  <p>What it wrote, starting from “ROMEO:”, at three points in training (temperature 0.8, top-p 0.95, the same random seed each time):</p>
  {M["samples_html"]}
  <p>Watch the order in which it learned: first which characters are common, then words and spaces, then names in capitals followed by a colon and a new line, the shape of a play. It never learned meaning, because {M["params_txt"]} weights and a million characters are far too few. The same recipe with a billion times more of both is what makes a model like Qwen3, trained on 36 trillion tokens in up to 119 languages and dialects.</p>
'''))

S.append(dict(id="sampling", toc="Sampling", h2="Sampling: from probabilities to a choice", body=f'''
  <p>The model gives scores, <a href="{G}logit">logits</a>, which softmax turns into probabilities. Then something must pick. Always taking the most likely token, greedy decoding, sounds safe but writes dull, looping text. Picking at random from the probabilities is livelier but sometimes picks nonsense. Two dials sit between them.</p>
  <ul>
   <li><a href="{G}temperature">Temperature</a> T divides the logits before softmax. Below 1 it sharpens the distribution towards the favourite; above 1 it flattens it.</li>
   <li><a href="{G}top-p">Top-p</a>, or nucleus sampling, keeps only the most likely tokens until their probabilities add up to p, drops the long tail of unlikely ones, and rescales the rest.</li>
  </ul>
  <h3>Worked example: three tokens with logits 2, 1 and 0</h3>
  <ul>
   <li>T = 1: softmax gives 0.665, 0.245 and 0.090.</li>
   <li>T = 0.5 (logits doubled): 0.867, 0.117, 0.016. The favourite grows.</li>
   <li>T = 2 (logits halved): 0.506, 0.307, 0.186. Closer to even.</li>
   <li>Top-p 0.9 at T = 1: 0.665 alone is below 0.9, so keep the second too: 0.910. The third is dropped, and the two kept become 0.731 and 0.269.</li>
  </ul>
  <p>The physical picture: temperature is how adventurous the writer feels; top-p is a rule never to say anything truly unlikely, however adventurous.</p>
  <p>Here is what each setting does to the model on this page, measured with the same random seed:</p>
  {M["dial_html"]}
  <p>Greedy decoding found one likely line and repeated it. Temperature 2 gave the rare characters so much weight that the words fell apart. Cutting the tail with top-p 0.6, at the same temperature, brought the play back. Model makers publish the settings they tested.</p>
  <p>Qwen3-0.6B’s model page, read on 24 December 2026, suggests temperature 0.7 and top-p 0.8 for plain chat, temperature 0.6 and top-p 0.95 when it thinks step by step, and says plainly not to use greedy decoding, because it can repeat itself endlessly, just as ours did.</p>
  {STEPS}
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Writing lab", h2="Try it: make the model write", body=f'''
  <p>This is the model from section 4, about {M["bin_kb"]} KB of 8-bit weights, running in your browser with no server. Type a beginning, set the dials and press Write. The bars show its probabilities for the very next character after your text, after temperature and top-p.</p>
  <div class="ctl"><label for="lprompt">Beginning</label><input type="text" id="lprompt" value="ROMEO:" maxlength="90" spellcheck="false" style="grid-column:2 / span 2;min-width:0;font:inherit;padding:6px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg2);color:var(--ink)"></div>
  <div class="ctl"><label for="ltemp">Temperature</label><input type="range" id="ltemp" min="0" max="2" step="0.1" value="0.8"><output id="ltempo" class="num">0.8</output></div>
  <div class="ctl"><label for="ltopp">Top-p</label><input type="range" id="ltopp" min="0.1" max="1" step="0.05" value="0.95"><output id="ltoppo" class="num">0.95</output></div>
  <p class="btns"><button type="button" class="am-btn pri" id="lwrite" disabled>Loading the model…</button><button type="button" class="am-btn" id="lstep" disabled>One character</button><button type="button" class="am-btn" id="lclear">Start again</button></p>
  <svg class="fig2" id="lbars" viewBox="0 0 560 220" role="img" aria-label="The model's probabilities for the next character"></svg>
  <pre id="lout" class="lmout" aria-live="polite" style="white-space:pre-wrap;min-height:9em;max-height:22em;overflow:auto;padding:12px 14px;border-radius:10px;border:1px solid var(--line);background:var(--bg2);font:14px/1.5 var(--f-mono)"></pre>
  <div class="res" id="lres" aria-live="polite"></div>
  <ol class="try">
   <li>Set temperature to 0. The model always takes its favourite, and soon repeats itself.</li>
   <li>Set temperature to 2 with top-p at 1. Watch the bars flatten and the words fall apart.</li>
   <li>Keep temperature at 2 but bring top-p down to 0.6. The tail is cut off and the text holds together again.</li>
   <li>Type “KING” or “To be”, and look at which character the model expects next.</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a model small enough to ship in a web page", body=f'''
  {M["edge_html"]}
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where next-token prediction works", body='''
  <div class="cards">
   <div><h3>Writing and chat</h3><p>Every chat model is this loop with a far larger model, then further training (Lessons 34 and 43) to follow instructions.</p></div>
   <div><h3>Code completion</h3><p>Editors suggest the rest of a line by sampling from a model trained on code, usually at low temperature, because code must be exact.</p></div>
   <div><h3>Phone keyboards</h3><p>Next-word suggestions run a small model on the phone itself, a direct cousin of the one on this page.</p></div>
   <div><h3>Speech and translation</h3><p>Whisper and translators write their output token by token the same way, often with greedy decoding or a small beam search.</p></div>
  </div>
'''))

S.append(dict(id="base", toc="Base and chat", num=False, fold=True, h2="Base model or chat model?", body='''
  <p>A pretrained model, a <i>base</i> model, only continues text. Ask it a question and it may answer, or it may write three more questions, because that also looks like text from the internet.</p>
  <p>Chat models are base models trained further on examples of instructions and good replies, and then on human or automatic preferences. Lesson 34 fine-tunes a model with LoRA, and Lesson 43 covers reasoning models trained with reinforcement learning. Open model releases usually publish both: Qwen3-0.6B-Base and Qwen3-0.6B, for example.</p>
'''))

ROUTE = [("The idea", "Section 1 · next-token prediction", ["why"]),
         ("Tokens and training", "Sections 2–4 · tokens and BPE, pretraining and loss, the model on this page", ["tokens", "pretrain", "ours"]),
         ("Writing", "Sections 5–6 · temperature and top-p, then the writing lab", ["sampling", "lab"]),
         ("Use it and prove it", "Sections 7–8, the quiz, then the notebook", ["edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["After the five merges, how does BPE split the new word “singing”?", ["s i n g i n g", "sing ing", "singing", "si ng ing"], 1, "n + g, then i + ng, then s + ing: the word becomes sing + ing.",
   ["The merges do apply here.", None, "No merge made the whole word.", "Merge 4 joins s and ing into sing."]],
  ["Why can an Urdu sentence cost more tokens than an English one of the same meaning?", ["Urdu sentences always need many more words to say it", "Its letters take more bytes and fewer merges", "Tokenizers ignore Urdu letters", "Urdu text cannot be byte-encoded"], 1, "Each Urdu letter is two UTF-8 bytes, and a tokenizer trained mostly on English learned fewer Urdu merges.",
   ["The meaning is the same.", None, "Byte-level tokenizers spell anything.", "Every script has a UTF-8 spelling."]],
 ],
 "q2": [
  ["What does a temperature below 1 do to the probabilities?", ["Flattens them so all tokens are nearly even", "Sharpens them towards the favourite", "Removes the least likely token", "Leaves them exactly unchanged"], 1, "Dividing the logits by T < 1 makes them further apart, so softmax gives the top token more.",
   ["That is T above 1.", None, "That is top-k or top-p.", "Only T = 1 leaves them unchanged."]],
  ["Probabilities 0.5, 0.3, 0.15, 0.05 with top-p 0.75. Which tokens are kept?", ["Only the first", "The first two", "The first three", "All four"], 1, "0.5 is below 0.75; 0.5 + 0.3 = 0.8 reaches it, so the first two are kept.",
   ["0.5 alone does not reach 0.75.", None, "0.8 already reached 0.75.", "Top-p drops the tail."]],
 ],
 "final": [
  ["What does a language model output at each step?", ["The next word, chosen for certain", "A probability for every token", "A summary of the text so far", "A grammar tree of the input"], 1, "It scores every token in its vocabulary; picking one is a separate step, sampling.",
   ["Choosing is the sampler’s job.", None, "It only guesses the next piece.", "No tree is built."]],
  ["Why do open models use subword tokens?", ["Fewer steps than characters, no unknown words", "They are faster to type on a keyboard", "They need no embedding table at all", "They make every single word exactly one token"], 0, "Common words take one token and rare ones split into known pieces, so nothing is unknown and sequences stay short.",
   [None, "Typing is not involved.", "Every token still has a row.", "Rare words split into several."]],
  ["A model gives the right next token probability 0.5. What is its loss for that step?", ["0.5", "0.105", "0.693", "1.0"], 2, "−ln 0.5 = 0.693.",
   ["The loss is minus the log of the probability.", "That is the loss for 0.9.", None, "That would be ln e."]],
  ["A model that knows nothing about 65 characters scores what loss?", ["0", "1", "65, one for each possible character", "4.174, which is ln 65"], 3, "Uniform guessing gives each character 1/65, and −ln(1/65) = ln 65 = 4.174.",
   ["Zero means always right.", "That is not tied to 65.", "That is the count, not the loss.", None]],
  ["What is perplexity?", ["e to the loss: the choices the model is torn between", "The share of tokens predicted right", "The number of layers in the model", "How long training took"], 0, "Perplexity e^loss reads as an effective number of equally likely choices at each step.",
   [None, "That is accuracy.", "Unrelated to depth.", "Unrelated to time."]],
  ["Greedy decoding often…", ["writes the most varied text", "repeats itself in loops", "needs a higher temperature", "skips the softmax step"], 1, "Always taking the favourite tends to fall into the same likely phrase again and again.",
   ["It is the least varied.", None, "Greedy is temperature 0.", "Softmax order is all it needs."]],
  ["Temperature 2 and top-p 1 make text fall apart. What brings it back while keeping T = 2?", ["Lowering top-p", "Raising top-p above 1", "A longer beginning", "Doubling the vocabulary"], 0, "A lower top-p cuts the unlikely tail that a high temperature has inflated.",
   [None, "1 already keeps everything.", "The beginning does not cut the tail.", "The model is fixed."]],
  ["Qwen3’s tokenizer has 151,669 tokens but its embedding table has 151,936 rows. Why?", ["The extra rows are spare, rounding the size up", "They hold the positions of each token", "They are the model’s layers stored", "The tokenizer drops 267 tokens"], 0, "The table is padded to a size computers handle efficiently; the spare rows are never used by the tokenizer.",
   [None, "RoPE handles positions, without rows.", "Layers are separate weights.", "The tokenizer keeps all its tokens."]],
 ],
}

STEPSJS = r'''
const WS=[['Text in','The text so far: “To be, or not to”.','context = 18 characters'],
 ['Tokens','Each character becomes its ID, a row of the embedding table.','IDs, one per character'],
 ['Through the blocks','All four blocks run; only the last position’s output matters for the next guess.','4 blocks, 128 numbers each'],
 ['Logits','The output layer scores all 65 characters.','65 scores'],
 ['Temperature','Divide the scores by T, then softmax: probabilities that add to 1.','softmax(z ÷ T)'],
 ['Top-p','Keep the likeliest characters until they reach p; rescale.','nucleus of the distribution'],
 ['Pick and append','Draw one character, add it to the text, and go round again.','“To be, or not to ” + …']];
function wbox(x,y,w,t,on,sub){return `<rect x="${x}" y="${y}" width="${w}" height="30" rx="6" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':'var(--line)'}"/><text x="${x+w/2}" y="${y+19}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">${t}</text>`+(sub?`<text x="${x+w+10}" y="${y+19}" style="font:12px var(--f-body);fill:var(--mute)">${sub}</text>`:'')}
function drawWrite(st){let h='';const names=['text so far','token IDs','transformer blocks','logits','temperature + softmax','top-p cut','pick, append'];
 names.forEach((n,i)=>{const y=8+i*40;h+=wbox(20,y,200,n,i===st,i===st?WS[st][2]:'');if(i<names.length-1)h+=`<line x1="120" y1="${y+30}" x2="120" y2="${y+40}" style="stroke:var(--mute);stroke-width:1.5"/>`});
 h+=`<path d="M220 271 H236 V23 H222" style="fill:none;stroke:var(--acc);stroke-width:1.5;stroke-dasharray:4 3"/><text x="242" y="150" style="font:12px var(--f-body);fill:var(--acc)">loop</text>`;return h}
AM.stepper('writesteps',{steps:WS,draw:drawWrite});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
@@CLM@@
let LM=null,busy=false;
function probs(lg,T,P){const V=lg.length,idx=[...Array(V).keys()];let p=new Float32Array(V);
 if(T<=0.001){let b=0;for(let i=1;i<V;i++)if(lg[i]>lg[b])b=i;p[b]=1;return {p,kept:1}}
 let mx=-1e30;for(const v of lg)if(v>mx)mx=v;let s=0;for(let i=0;i<V;i++){p[i]=Math.exp((lg[i]-mx)/T);s+=p[i]}for(let i=0;i<V;i++)p[i]/=s;
 idx.sort((a,b)=>p[b]-p[a]);let c=0,k=0;for(;k<V;k++){c+=p[idx[k]];if(c>=P-1e-9){k++;break}}const keep=new Set(idx.slice(0,Math.min(k,V)));let t=0;
 for(let i=0;i<V;i++){if(!keep.has(i))p[i]=0;t+=p[i]}for(let i=0;i<V;i++)p[i]/=t;return {p,kept:keep.size}}
function pick(p){let r=Math.random(),c=0;for(let i=0;i<p.length;i++){c+=p[i];if(r<c)return i}return p.length-1}
function shown(c){return c==='\n'?'↵':c===' '?'␣':c}
let cur=null;
function drawBars(lg){const T=+$('ltemp').value,P=+$('ltopp').value,{p,kept}=probs(lg,T,P);
 const idx=[...p.keys()].sort((a,b)=>p[b]-p[a]).slice(0,12);let h='';const bw=40;
 idx.forEach((i,j)=>{const x=14+j*45,hh=p[i]*170;h+=`<rect x="${x}" y="${(185-hh).toFixed(1)}" width="${bw}" height="${hh.toFixed(1)}" rx="4" style="fill:${j===0?'var(--hot)':'var(--acc)'};fill-opacity:${p[i]>0?0.9:0.2}"/><text x="${x+bw/2}" y="203" text-anchor="middle" style="font:600 14px var(--f-mono);fill:var(--ink)">${shown(LM.chars[i]).replace('&','&amp;').replace('<','&lt;')}</text><text x="${x+bw/2}" y="${(180-hh).toFixed(1)}" text-anchor="middle" style="font:11px var(--f-body);fill:var(--mute)">${p[i]>=0.005?(p[i]*100).toFixed(0)+'%':''}</text>`});
 $('lbars').innerHTML=h;$('lres').innerHTML=`<div><span>Characters still possible</span><b class="num">${kept} of ${LM.chars.length}</b></div><div><span>Characters written</span><b class="num">${$('lout').textContent.length}</b></div>`;return p}
function restart(){if(!LM)return;const t=$('lprompt').value||'\n';$('lout').textContent=t;cur=CLM.prime(LM,t).lg;drawBars(cur)}
function one(){const p=drawBars(cur),i=pick(p),c=LM.chars[i];$('lout').textContent+=c;
 if(LM.pos>=LM.cfg.ctx){const t=$('lout').textContent;cur=CLM.prime(LM,t).lg}else cur=CLM.step(LM,i);$('lout').scrollTop=$('lout').scrollHeight}
async function write(n){if(busy)return;busy=true;$('lwrite').disabled=true;for(let k=0;k<n;k++){one();if(k%8===7){drawBars(cur);await new Promise(r=>setTimeout(r,0))}}drawBars(cur);busy=false;$('lwrite').disabled=false}
['ltemp','ltopp'].forEach(id=>$(id).oninput=()=>{$(id+'o').textContent=(+$(id).value).toFixed(id==='ltopp'?2:1);if(cur)drawBars(cur)});
$('lprompt').onchange=restart;$('lclear').onclick=restart;$('lstep').onclick=()=>{if(LM&&!busy){one();drawBars(cur)}};$('lwrite').onclick=()=>write(240);
setTimeout(()=>{if(!LM&&!$('lres').textContent)$('lres').textContent='Still loading the 808 KB weight file…'},8000);
CLM.load('charlm.bin').then(m=>{LM=m;$('lwrite').disabled=false;$('lwrite').textContent='Write 240 characters';$('lstep').disabled=false;restart()}).catch(e=>{$('lwrite').textContent='The model did not load';$('lres').textContent='The weight file could not be read ('+(e&&e.message||e)+'). Reload the page to try again.'});
'''

LABJS = LABJS.replace("@@CLM@@", open(os.path.join(os.path.dirname(__file__), "l32_clm.js")).read())

LESSON = dict(
    num=32, slug="32-llm", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="llm",
    title="LLMs: tokens, pretraining and sampling", short="LLMs: tokens, pretraining and sampling",
    lede="Stack the blocks into a language model. You will cut text into tokens with byte-pair encoding, see why guessing the next token teaches a model so much, follow a small model as it learns Shakespeare, and steer what it writes with temperature and top-p, live in your browser.",
    minutes=55, needs="needs Lesson 31",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-32-llm.ipynb",
    nb_note="The browser version needs nothing installed; the first start downloads Python, so give it a minute. The trained model sits beside the notebook in <code>data/</code>, so it runs offline; Colab fetches it once. Section 7, training from scratch, needs PyTorch, so it runs only in Colab or on your own computer.",
    pip="jupyterlab numpy matplotlib ipywidgets torch",
    nb_intro="Now do it yourself. The notebook learns BPE merges and tokenizes new words, counts bytes across scripts, works out loss and perplexity, writes temperature and top-p sampling, runs the trained Shakespeare model in plain NumPy, squeezes it to 4 bits to see what breaks, and, with PyTorch, trains one from scratch.",
    keyterms=[("language-model", "language model"), ("token", "token"), ("bpe", "byte-pair encoding"), ("cross-entropy", "cross-entropy"), ("perplexity", "perplexity"), ("logit", "logit"), ("temperature", "temperature"), ("top-p", "top-p")],
    prev=("Lesson 31 · The transformer block", "The block every model stacks.", "../31-transformer/"),
    next=("Lesson 33 · LLM engineering", "Prompts, structured output, tool calls.", "../33-llm-engineering/"),
    next_text="Next, Lesson 33: put a real open model to work. Write prompts that hold up, force answers into a fixed structure, and let the model call tools, all offline.",
    read='<a href="../../sources/#src-raschka">Raschka, Build a Large Language Model (From Scratch)</a>, chapter 2, Working with text data (tokens and BPE), and chapter 5, Pretraining on unlabeled data (loss, temperature and top-k). For tokenization in more depth, <a href="../../sources/#src-slp3">Jurafsky &amp; Martin, SLP3</a>, chapter 2, Words and Tokens.',
)

CHEAT = dict(
    lede="Next-token prediction, tokens and BPE, the pretraining loss, and temperature and top-p. Prints on one sheet.",
    key_aria="loss is minus log p of the next token; sampling uses softmax of z over T, then top-p",
    key=[(None, "loss = −ln p(next token)", "Pretraining", "every position, every window"), ("then", "p = softmax(z ÷ T), keep top-p", "Sampling", "pick, append, repeat")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#language-model">language model</a> gives a probability to every next <a href="../../../glossary/#token">token</a>. Training makes the true next token likely; writing picks one, appends it and asks again.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>−ln 0.9</td><td class="eq">0.105</td></tr><tr><td>−ln 0.5</td><td class="eq">0.693</td></tr><tr><td>ln 65 (know nothing)</td><td class="eq">4.174</td></tr><tr><td>softmax(2,1,0), T 1</td><td class="eq">.665 .245 .090</td></tr><tr><td>T 0.5</td><td class="eq">.867 .117 .016</td></tr><tr><td>T 2</td><td class="eq">.506 .307 .186</td></tr></table>'),
     dict(h="BPE in four lines", body='<ul><li>Start from bytes or characters.</li><li>Count neighbouring pairs.</li><li>Merge the most frequent into a new token.</li><li>Repeat until the vocabulary is big enough.</li></ul>'),
     dict(h="The two dials", body='<table><tr><td>T &lt; 1</td><td class="eq">sharper, safer</td></tr><tr><td>T &gt; 1</td><td class="eq">flatter, wilder</td></tr><tr><td>T = 0</td><td class="eq">greedy, loops</td></tr><tr><td>top-p</td><td class="eq">cut the unlikely tail</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Scripts with multi-byte letters cost more tokens.</li><li>A base model continues text; it is not a chat model.</li><li>Loss on training text flatters; judge on unseen text.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def sample(logits, T=0.8, p=0.95):\n    z = logits / T; q = np.exp(z - z.max()); q /= q.sum()\n    order = np.argsort(-q); keep = order[: np.searchsorted(np.cumsum(q[order]), p) + 1]\n    q2 = np.zeros_like(q); q2[keep] = q[keep]; q2 /= q2.sum()\n    return np.random.choice(len(q2), p=q2)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Everything but section 7 is plain NumPy and runs in the browser lab, including the trained model. "
          "It follows the lesson: tokens, loss, sampling, the model, an edge test, and training from scratch. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Byte-pair encoding from scratch\n\nThe lesson's tiny text: sing 10 times, ring 5, rung 12, sung 4, sings 5. Each merge joins the most frequent neighbouring pair."),
 ("code", "from collections import Counter\ndef merge_counts(vocab):\n    pairs = Counter()\n    for w, n in vocab.items():\n        for a, b in zip(w, w[1:]): pairs[(a, b)] += n\n    return pairs\ndef bpe_train(words, merges, show=True):\n    vocab = Counter(tuple(w) for w in words)\n    rules = []\n    for _ in range(merges):\n        pairs = merge_counts(vocab)\n        top = pairs.most_common(2)\n        (a, b), n = top[0]\n        if show: print(f\"merge {len(rules)+1}: '{a}' + '{b}' -> '{a+b}' (seen {n} times; next best {top[1][1]})\")\n        rules.append((a, b))\n        new = Counter()\n        for w, c in vocab.items():\n            out, i = [], 0\n            while i < len(w):\n                if i + 1 < len(w) and (w[i], w[i + 1]) == (a, b): out.append(a + b); i += 2\n                else: out.append(w[i]); i += 1\n            new[tuple(out)] += c\n        vocab = new\n    return rules, vocab\nwords = [\"sing\"]*10 + [\"ring\"]*5 + [\"rung\"]*12 + [\"sung\"]*4 + [\"sings\"]*5\nrules, vocab = bpe_train(words, 5)\nfor w, c in vocab.items(): print(c, \"x\", \" \".join(w))"),
]
NOTEBOOK += your_turn(1, "split a new word with the merges",
    "Complete `tokenize(word, rules)`: start from single characters and apply each learned merge in order, joining every neighbouring pair `a`, `b` that matches. The loop is written; replace the `...` with the token that a matching pair becomes.",
    "def tokenize(word, rules):\n    parts = list(word)\n    for a, b in rules:\n        out, i = [], 0\n        while i < len(parts):\n            if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:\n                out.append(...); i += 2      # replace ... with the joined token\n            else:\n                out.append(parts[i]); i += 1\n        parts = out\n    return parts\n\nprint(tokenize(\"singing\", rules))",
    "try:\n    a, b = tokenize(\"singing\", rules), tokenize(\"rings\", rules)\n    if a == [\"sing\", \"ing\"] and b == [\"r\", \"ing\", \"s\"]:\n        print(\"Right: singing -> sing + ing, rings -> r + ing + s.\")\n    else:\n        print(f\"Not yet: singing gave {a}, but it should be ['sing', 'ing']. Append a + b, the two parts joined.\")\nexcept (TypeError, NameError):\n    print(\"Not yet: run the cells above first, and replace the ... with a + b.\")",
    "def tokenize(word, rules):\n    parts = list(word)\n    for a, b in rules:\n        out, i = [], 0\n        while i < len(parts):\n            if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:\n                out.append(a + b); i += 2\n            else:\n                out.append(parts[i]); i += 1\n        parts = out\n    return parts")
NOTEBOOK += [
 ("md", "## 2. Bytes: why some scripts cost more\n\nByte-level tokenizers start from UTF-8 bytes. Urdu letters take two bytes each; an emoji takes four."),
 ("code", "for s in [\"Pakistan\", \"پاکستان\", \"Lahore\", \"لاہور\", \"🙂\"]:\n    b = s.encode(\"utf-8\")\n    print(f\"{s!r:>12}: {len(s)} character{'s' * (len(s) != 1)}, {len(b)} bytes ->\", list(b)[:8], \"...\" if len(b) > 8 else \"\")"),
 ("md", "## 3. The pretraining loss, by hand"),
 ("code", "for p in (0.9, 0.5, 0.1, 1 / 65):\n    print(f\"probability of the right character {p:.3f} -> loss {-np.log(p):.3f}, perplexity {1 / p:.1f}\")\nprint(\"knowing nothing about 65 characters: ln 65 =\", round(np.log(65), 3))"),
]
NOTEBOOK += your_turn(2, "perplexity from the model's probabilities",
    "Complete `perplexity(probs)`: the probabilities a model gave to the right token at each step go in; e to the average loss comes out. For 0.5, 0.25 and 0.125 the answer is 4: on average the model was as unsure as a choice among 4.",
    "def perplexity(probs):\n    probs = np.asarray(probs, dtype=float)\n    return ...                       # e to the mean of -ln p\n\nprint(perplexity([0.5, 0.25, 0.125]))",
    "try:\n    a, b = perplexity([0.5, 0.25, 0.125]), perplexity([1 / 65] * 10)\n    if abs(a - 4) < 1e-9 and abs(b - 65) < 1e-6:\n        print(\"Right: 4.0, and a model that knows nothing about 65 characters has perplexity 65.\")\n    else:\n        print(f\"Not yet: that gives {a:.3f}, but it should be 4. Average the losses -ln p first, then take e to that.\")\nexcept (TypeError, NameError):\n    print(\"Not yet: replace the ... with np.exp of the mean loss.\")",
    "def perplexity(probs):\n    probs = np.asarray(probs, dtype=float)\n    return float(np.exp(np.mean(-np.log(probs))))")
NOTEBOOK += [
 ("md", "## 4. Temperature"),
 ("code", "def softmax_T(z, T=1.0):\n    z = np.asarray(z, dtype=float) / T\n    e = np.exp(z - z.max()); return e / e.sum()\n\nz = np.array([2.0, 1.0, 0.0])\nfor T in (1.0, 0.5, 2.0):\n    print(f\"T = {T}: {softmax_T(z, T).round(3)}\")\n\nfig, ax = plt.subplots(1, 3, figsize=(9, 2.4), sharey=True)\nzz = np.array([3.0, 2.2, 1.5, 1.0, 0.4, 0.0, -0.5, -1.0])\nfor a, T in zip(ax, (0.5, 1.0, 2.0)):\n    a.bar(range(8), softmax_T(zz, T), color=\"C0\"); a.set_title(f\"temperature {T}\"); a.set_xticks([])\nplt.tight_layout(); plt.show()"),
]
NOTEBOOK += your_turn(3, "top-p, the nucleus of the distribution",
    "Complete `top_p_filter(probs, p)`: sort the tokens from likeliest down, keep them until their probabilities add up to at least p, set the rest to 0 and rescale so the kept ones add to 1. For 0.5, 0.3, 0.15, 0.05 and p = 0.75, two are kept: 0.625 and 0.375.",
    "def top_p_filter(probs, p):\n    probs = np.asarray(probs, dtype=float)\n    order = np.argsort(-probs)                     # likeliest first\n    running = np.cumsum(probs[order])\n    k = ...                                        # how many to keep: the first whose running total reaches p, plus everything before it\n    out = np.zeros_like(probs); out[order[:k]] = probs[order[:k]]\n    return out / out.sum()\n\nprint(top_p_filter([0.5, 0.3, 0.15, 0.05], 0.75))",
    "try:\n    a = top_p_filter([0.5, 0.3, 0.15, 0.05], 0.75); b = top_p_filter([0.665, 0.245, 0.090], 0.9)\n    if np.allclose(a, [0.625, 0.375, 0, 0]) and np.allclose(b, [0.731, 0.269, 0], atol=1e-3):\n        print(\"Right: 0.625 and 0.375 kept; and the lesson's example gives 0.731 and 0.269.\")\n    else:\n        print(f\"Not yet: that gives {np.round(a, 3)}, but it should be [0.625 0.375 0 0]. Find the first position where running >= p and keep up to and including it.\")\nexcept (TypeError, NameError, IndexError):\n    print(\"Not yet: replace the ... with the count, for example int(np.searchsorted(running, p)) + 1.\")",
    "def top_p_filter(probs, p):\n    probs = np.asarray(probs, dtype=float)\n    order = np.argsort(-probs)\n    running = np.cumsum(probs[order])\n    k = int(np.searchsorted(running, p - 1e-12)) + 1\n    out = np.zeros_like(probs); out[order[:k]] = probs[order[:k]]\n    return out / out.sum()")
NOTEBOOK += [
 ("md", "## 5. The trained model, in plain NumPy\n\nThe same model as the lesson page: 4 blocks of width 128, 800,000 weights stored in 8 bits. In the browser lab the file is already beside this notebook; Colab downloads it once (about 700 KB). Writing 300 characters takes a few seconds here and longer in the browser, because this simple version re-reads the whole window for every new character."),
 ("code", "import os, json, urllib.request\nFILE = \"data/charlm-shakespeare-int8.npz\"\nif not os.path.exists(FILE):                       # Colab or a local copy without the data folder: fetch it once\n    os.makedirs(\"data\", exist_ok=True)\n    urllib.request.urlretrieve(\"https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/\" + FILE, FILE)\nZ = np.load(FILE)\ncfg = json.loads(str(Z[\"cfg\"])); CH = str(Z[\"chars\"]); STOI = {c: i for i, c in enumerate(CH)}\nW = {}\nfor k in Z.files:\n    if k.endswith(\".q\"): W[k[:-2]] = Z[k].astype(np.float32) * Z[k[:-2] + \".s\"][:, None]   # back from 8-bit: q x scale per row\n    elif k not in (\"cfg\", \"chars\", \"val\") and not k.endswith(\".s\"): W[k] = Z[k]\nprint(cfg, \"|\", sum(v.size for v in W.values()), \"weights |\", len(CH), \"characters\")\n\ndef rmsn(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w\ndef rope_t(x, hd):                                  # x: (heads, T, hd); turn pairs (0,1), (2,3), ...\n    T = x.shape[1]; inv = 10000.0 ** (-np.arange(0, hd, 2) / hd); a = np.arange(T)[:, None] * inv\n    c, s = np.cos(a), np.sin(a); x1, x2 = x[..., 0::2], x[..., 1::2]\n    out = np.empty_like(x); out[..., 0::2] = x1 * c - x2 * s; out[..., 1::2] = x1 * s + x2 * c; return out\ndef forward(ids, W=W):\n    \"\"\"Logits for every position of a list of character IDs (at most cfg['ctx'] of them).\"\"\"\n    d, h = cfg[\"d\"], cfg[\"h\"]; hd = d // h; T = len(ids)\n    x = W[\"emb.weight\"][ids]\n    mask = np.triu(np.full((T, T), -np.inf), 1)\n    for l in range(cfg[\"layers\"]):\n        P = f\"blocks.{l}.\"; a = rmsn(x, W[P + \"n1.w\"])\n        q, k, v = ((a @ W[P + n + \".weight\"].T).reshape(T, h, hd).transpose(1, 0, 2) for n in (\"q\", \"k\", \"v\"))\n        q, k = rope_t(q, hd), rope_t(k, hd)\n        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask\n        s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)\n        x = x + (s @ v).transpose(1, 0, 2).reshape(T, d) @ W[P + \"o.weight\"].T\n        b = rmsn(x, W[P + \"n2.w\"]); g = b @ W[P + \"gate.weight\"].T\n        x = x + ((g / (1 + np.exp(-g))) * (b @ W[P + \"up.weight\"].T)) @ W[P + \"down.weight\"].T\n    return rmsn(x, W[\"norm.w\"]) @ W[\"emb.weight\"].T\n\ndef nucleus(pr, p):\n    \"\"\"Keep the likeliest tokens until they add up to p, then rescale (the answer to Your turn 3).\"\"\"\n    o = np.argsort(-pr); keep = o[: np.searchsorted(np.cumsum(pr[o]), p - 1e-9) + 1]\n    q = np.zeros_like(pr); q[keep] = pr[keep]; return q / q.sum()\n\ndef write(start, n=300, T=0.8, p=0.95, seed=0):\n    rng = np.random.default_rng(seed); ids = [STOI[c] for c in start]\n    for _ in range(n):\n        lg = forward(ids[-cfg[\"ctx\"]:])[-1]\n        pr = softmax_T(lg, T) if T > 0 else np.eye(len(lg))[lg.argmax()]\n        pr = nucleus(pr, p)\n        ids.append(rng.choice(len(pr), p=pr))\n    return \"\".join(CH[i] for i in ids)\nprint(write(\"ROMEO:\", 300))"),
 ("md", "## 6. Edge corner: how few bits can the weights take?\n\nThe page's model stores 8 bits per weight. Here the same weights are squeezed to 4 and 3 bits, one scale per row, and scored on 5,120 characters the model never trained on. A higher loss means worse guesses. This slice of text is not the one the lesson scored, so compare the rows with each other rather than with the page’s numbers."),
 ("code", "import time\nval = bytes(Z[\"val\"]).decode()                     # 20,000 characters from the part of the text the model never trained on\nvid = [STOI[c] for c in val]\ndef val_loss(W, windows=40):\n    L = []\n    for w in range(windows):                         # non-overlapping windows of 128 characters\n        ids = vid[w * 128:(w + 1) * 128 + 1]\n        lg = forward(ids[:-1], W); lg = lg - lg.max(-1, keepdims=True)\n        lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))\n        L.append(-lp[np.arange(128), ids[1:]].mean())\n    return float(np.mean(L))\ndef requant(W, bits):\n    m = 2 ** (bits - 1) - 1; out = {}\n    for k, v in W.items():\n        if v.ndim == 2:\n            s = np.abs(v).max(1, keepdims=True) / m; s[s == 0] = 1\n            out[k] = np.clip(np.round(v / s), -m, m) * s\n        else: out[k] = v\n    return out\nfor bits in (8, 4, 3):\n    Wb = W if bits == 8 else requant(W, bits)\n    size = sum(v.size for v in W.values()) * bits / 8 / 1e6\n    print(f\"{bits}-bit weights: about {size:.2f} MB, loss on unseen text {val_loss(Wb):.3f}\")\nt = time.perf_counter(); forward(vid[:128]); dt = time.perf_counter() - t\nprint(f\"one full window of 128 characters through the model: {dt * 1000:.0f} ms in NumPy on this machine\")"),
 ("md", "## 7. Optional: train it yourself\n\nNeeds PyTorch, so in the browser lab this cell only says it skipped. In Colab or on your computer it downloads Tiny Shakespeare (1.1 MB, Shakespeare's plays, public domain) and trains the same model for 400 steps, a few minutes on a processor. The page's model trained for 5,000 steps."),
 ("code", "try:\n    import torch\nexcept ImportError:\n    torch = None\n    print(\"Skipped: PyTorch is not available here (the browser lab has no PyTorch). Open the notebook in Colab to run it.\")\nif torch is not None:\n    import math, time, urllib.request, torch.nn as nn, torch.nn.functional as F\n    URL = \"https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt\"\n    if not os.path.exists(\"data/input.txt\"): urllib.request.urlretrieve(URL, \"data/input.txt\")\n    text = open(\"data/input.txt\").read(); data = torch.tensor([STOI[c] for c in text])\n    tr, va = data[: int(0.9 * len(data))], data[int(0.9 * len(data)):]\n\n    class RMSNorm(nn.Module):\n        def __init__(s, d, eps=1e-5): super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps\n        def forward(s, x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps) * s.w\n\n    def rope_tables(n, hd, base=10000.0):\n        inv = base ** (-torch.arange(0, hd, 2).float() / hd)\n        ang = torch.arange(n).float()[:, None] * inv[None]\n        return ang.cos(), ang.sin()\n\n    def rope(x, cos, sin):                      # x: B,H,T,hd ; rotate pairs (2i, 2i+1)\n        x1, x2 = x[..., 0::2], x[..., 1::2]\n        c, s = cos[: x.shape[2]], sin[: x.shape[2]]\n        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)\n\n    class Block(nn.Module):\n        def __init__(s, d, h, ff):\n            super().__init__(); s.h = h\n            s.n1, s.n2 = RMSNorm(d), RMSNorm(d)\n            s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4))\n            s.gate, s.up = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)\n            s.down = nn.Linear(ff, d, bias=False)\n        def forward(s, x, cos, sin):\n            B, T, D = x.shape; hd = D // s.h\n            a = s.n1(x)\n            q = rope(s.q(a).view(B, T, s.h, hd).transpose(1, 2), cos, sin)\n            k = rope(s.k(a).view(B, T, s.h, hd).transpose(1, 2), cos, sin)\n            v = s.v(a).view(B, T, s.h, hd).transpose(1, 2)\n            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)\n            x = x + s.o(y.transpose(1, 2).reshape(B, T, D))\n            b = s.n2(x)\n            return x + s.down(F.silu(s.gate(b)) * s.up(b))\n\n    class CharLM(nn.Module):\n        def __init__(s, vocab, d=128, h=4, ff=344, layers=4, ctx=128):\n            super().__init__(); s.ctx = ctx\n            s.emb = nn.Embedding(vocab, d)\n            s.blocks = nn.ModuleList(Block(d, h, ff) for _ in range(layers))\n            s.norm = RMSNorm(d)\n            cos, sin = rope_tables(ctx, d // h); s.register_buffer(\"cos\", cos); s.register_buffer(\"sin\", sin)\n            for p in s.parameters():\n                if p.dim() == 2: nn.init.normal_(p, std=0.02)\n        def forward(s, idx):\n            x = s.emb(idx)\n            for b in s.blocks: x = b(x, s.cos, s.sin)\n            return s.norm(x) @ s.emb.weight.T       # tied: the output layer reuses the token table\n    torch.manual_seed(0); net = CharLM(len(CH), d=128, h=4, ff=344, layers=4, ctx=128)\n    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)\n    g = torch.Generator().manual_seed(1); t0 = time.time()\n    def batch(src, B=32, T=128, gen=g):\n        i = torch.randint(len(src) - T - 1, (B,), generator=gen)\n        return torch.stack([src[j:j + T] for j in i]), torch.stack([src[j + 1:j + T + 1] for j in i])\n    for step in range(1, 401):\n        for pg in opt.param_groups: pg[\"lr\"] = 3e-3 * min(1, step / 200)\n        x, y = batch(tr); loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())\n        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()\n        if step in (1, 100, 200, 400):\n            with torch.no_grad(): x, y = batch(va, gen=torch.Generator().manual_seed(123)); v = F.cross_entropy(net(x).flatten(0, 1), y.flatten()).item()\n            print(f\"step {step:>3}: loss on unseen text {v:.3f} | {time.time() - t0:.0f} s\")"),
 ("md", "## Try changing this\n\n- In section 1, run 10 merges instead of 5. Which new tokens appear, and how does `running` split now?\n- In section 5, write from \"KING RICHARD\" at temperature 0, then at 1.2. Which reads more like a play?\n- In section 6, try 2 bits. Does the model still write words?"),
]
F = "../lessons/32-llm/"
TERMS = [
 dict(id="language-model", name="Language model", also="LLM, large language model", defn="A model that gives a probability to every possible next token given the text so far. It writes by picking a token, appending it and asking again; a large one is a deep stack of transformer blocks trained on a vast amount of text.",
      phys="A phone keyboard suggesting “tomorrow” after “see you” is a tiny language model; a chat model is the same loop with billions of weights.", first=(F + "#why", "Lesson 32 · 1 What a model does"), rel=["token", "transformer-block", "temperature"]),
 dict(id="token", name="Token", also="subword", defn="One piece of text as a model sees it: a character, a whole word, or most often a subword such as “ing”. Each token has an ID and a row in the embedding table.",
      phys="With the lesson’s five BPE merges, “singing” is two tokens: sing + ing.", first=(F + "#tokens", "Lesson 32 · 2 Tokens"), rel=["bpe", "language-model"]),
 dict(id="bpe", name="Byte-pair encoding", also="BPE, byte-level BPE", defn="A way to build a subword vocabulary: start from single bytes or characters, repeatedly merge the most frequent neighbouring pair into a new token, and stop at the size wanted. New text is split by applying the merges in order.",
      phys="On sing, ring, rung, sung and sings the first merges are ng (36 times), ing (20) and ung (16). Qwen3’s tokenizer has 151,669 tokens built this way.", first=(F + "#tokens", "Lesson 32 · 2 Tokens"), rel=["token"]),
 dict(id="logit", name="Logit", also="raw score", defn="A model’s raw score for each possible output before softmax turns the scores into probabilities. Only differences between logits matter.",
      phys="Logits 2, 1 and 0 become probabilities 0.665, 0.245 and 0.090.", first=(F + "#sampling", "Lesson 32 · 5 Sampling"), rel=["softmax", "temperature"]),
 dict(id="temperature", name="Temperature", also="sampling temperature, T", defn="A number the logits are divided by before softmax when sampling. Below 1 it sharpens the probabilities towards the favourite, above 1 it flattens them, and near 0 it becomes greedy decoding.",
      phys="Logits 2, 1, 0 at T = 0.5 give the favourite 0.867; at T = 2 only 0.506.", first=(F + "#sampling", "Lesson 32 · 5 Sampling"), rel=["logit", "top-p", "softmax"]),
 dict(id="top-p", name="Top-p", also="nucleus sampling", defn="Sampling only from the likeliest tokens whose probabilities add up to at least p, after setting the rest to zero and rescaling. It cuts off the long tail of unlikely tokens.",
      phys="Probabilities 0.665, 0.245, 0.090 with p = 0.9: the first two are kept and become 0.731 and 0.269.", first=(F + "#sampling", "Lesson 32 · 5 Sampling"), rel=["temperature", "language-model"]),
]
