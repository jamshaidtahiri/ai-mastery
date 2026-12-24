"""Lesson 6 · Information: entropy, cross-entropy and KL divergence. Numbers recomputed in the notebook."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="surprise", toc="Surprise", h2="Rare news carries more information", body=f'''
  <p>“The sun rose this morning” tells you almost nothing: you expected it. “It snowed in Karachi” would be big news, because it almost never happens. The less likely an event, the more you learn when it happens.</p>
  <p>We measure that <a href="{G}surprise">surprise</a> in <a href="{G}bit">bits</a>. One bit is the surprise of one fair coin flip: one yes-or-no answer with a 50–50 chance. Guessing a number from 1 to 8 with yes/no questions (“is it more than 4?”) takes exactly 3 questions, so learning the number is 3 bits.</p>
  <div class="keybox"><div><h3>Surprise in bits</h3><p>Halve the chance and the surprise goes up by 1 bit. Certain events (chance 1) carry 0 bits.</p></div>
   <table class="ktab"><thead><tr><th>chance p</th><th>1</th><th>1/2</th><th>1/4</th><th>1/8</th><th>1/6</th></tr></thead><tbody><tr><th>surprise</th><td>0</td><td>1</td><td>2</td><td>3</td><td>2.585</td></tr></tbody></table></div>
  <div class="eq">surprise = −log₂ p</div>
  <p>log₂ p asks “2 to what power gives p?”. 2³ = 8, so log₂ 8 = 3 and log₂ (1/8) = −3; the minus sign makes the surprise positive. A die showing 6 has p = 1/6, between 1/4 and 1/8, so its surprise, 2.585 bits, sits between 2 and 3.</p>
  {quizbox("q1")}'''))

S.append(dict(id="why-log", toc="Why a log", h2="Why the logarithm: surprises add up", body='''
  <p>Flip two fair coins. The chance of heads-heads is 1/2 × 1/2 = 1/4, and the surprise should be one bit for each coin: 1 + 1 = 2 bits. The logarithm is exactly the tool that turns multiplying chances into adding surprises: −log₂(1/4) = −log₂(1/2) − log₂(1/2) = 1 + 1 = 2.</p>
  <p>That is the whole reason for the log. Independent events multiply their chances (Lesson 5); their information adds.</p>'''))

S.append(dict(id="entropy", toc="Entropy", h2="Entropy: the average surprise", body=f'''
  <p>Before a coin is flipped, how much surprise do you <i>expect</i>? Weight each outcome’s surprise by its chance and add: that is the <a href="{G}entropy">entropy</a> H, measured in bits.</p>
  <div class="eq">H = Σ p × (−log₂ p)</div>
  <ul class="work"><li>Fair coin: 0.5 × 1 + 0.5 × 1 = <b>1 bit</b>, the most uncertain a coin can be.</li><li>A coin that lands heads 90% of the time: 0.9 × 0.152 + 0.1 × 3.322 ≈ <b>0.469 bits</b>. Less uncertain, less to learn.</li><li>A fair die: six outcomes, each 2.585 bits, so <b>2.585 bits</b>.</li></ul>
  <div class="lab2">
   <svg id="ent" class="fig2" viewBox="0 0 380 240" role="img" aria-label="Entropy of a coin as its chance of heads changes"></svg>
   <div>
    <div class="ctl"><label for="ep">Chance of heads</label><input id="ep" type="range" min="0" max="1" step="0.01" value="0.9"><output id="epo">0.90</output></div>
    <div class="res" id="eres" aria-live="polite"></div>
    <p class="small">Entropy is highest at 0.5, when you have no idea what is coming, and zero when the coin always lands the same way.</p>
   </div>
  </div>'''))

S.append(dict(id="codes", toc="Shortest code", h2="Entropy is the shortest possible message", body=f'''
  <p>A weather station in a sunny town sends one report a day: sun half the time, cloud a quarter, rain a quarter. Its entropy is 0.5 × 1 + 0.25 × 2 + 0.25 × 2 = <b>1.5 bits</b>.</p>
  <div class="cols">
   <div><h3>A plain code: 2 bits a day</h3><p>sun = 00, cloud = 01, rain = 10. Every report costs 2 bits.</p></div>
   <div><h3>A smart code: 1.5 bits a day</h3><p>sun = 0, cloud = 10, rain = 11. Common news gets the short word. Average: 0.5 × 1 + 0.25 × 2 + 0.25 × 2 = 1.5 bits, exactly the entropy. No code that can be decoded uniquely does better.</p></div>
  </div>
  <p>Each word’s length is its surprise: sun has p = 1/2, so 1 bit; cloud and rain have p = 1/4, so 2 bits. This is how Morse code (short “E”, long “Q”) and ZIP files save space: the entropy of a source is the best average a code can reach.</p>'''))

STEP = stepper_html("cesteps", "Worked example: using another town’s code",
    "The station borrows a code built for a rainy town (sun 1/4, cloud 1/4, rain 1/2). What does that cost? Press Play, or use Back and Next.",
    "Step-through of cross-entropy for the weather code", "0 0 440 230")
S.append(dict(id="cross", toc="Cross-entropy", h2="Cross-entropy: the cost of believing the wrong chances", body=f'''
  <p>A code is a belief about the chances. Build it for the wrong chances and every report costs more. The average cost, when reports really come from p but your code was built for q, is the <a href="{G}cross-entropy">cross-entropy</a>:</p>
  {STEP}
  <h3 class="fh">Now the same thing as a formula</h3>
  <div class="eq">H(p, q) = Σ p × (−log₂ q)</div>
  <p>The true chances p weight the costs, but the costs −log₂ q come from your belief q. If q = p, cross-entropy equals the entropy; any other q costs more.</p>'''))

S.append(dict(id="loss", toc="As a loss", h2="Cross-entropy is how classifiers learn", body=f'''
  <p>A model looks at a photo and says: cat 0.7, dog 0.2, bird 0.1. The photo is a cat. The truth is p = (1, 0, 0): all the weight on “cat”. So the cross-entropy keeps just one term, the surprise of the right answer under the model’s belief:</p>
  <div class="eq">loss = −log q(correct answer)</div>
  <p>Machine-learning code uses the natural log, ln, and calls the unit <a href="{G}nat">nats</a>; it is the same idea with a different unit (1 nat ≈ 1.443 bits). Here: −ln 0.7 ≈ <b>0.357</b>. Move the slider to see how the loss treats confidence.</p>
  <div class="lab2">
   <svg id="cel" class="fig2" viewBox="0 0 380 240" role="img" aria-label="Loss as the model's probability for the correct answer changes"></svg>
   <div>
    <div class="ctl"><label for="cq">Chance given to the right answer</label><input id="cq" type="range" min="0.01" max="0.99" step="0.01" value="0.7"><output id="cqo">0.70</output></div>
    <div class="res" id="cres" aria-live="polite"></div>
   </div>
  </div>
  <p>0.99 on the right answer costs 0.010; 0.1 costs 2.303; 0.01 costs 4.6. Being sure and wrong is punished hardest, which pushes the model, through gradient descent (Lesson 4), to put its probability where the truth is.</p>
  {quizbox("q2")}'''))

S.append(dict(id="kl", toc="KL divergence", h2="KL divergence: the extra cost", body=f'''
  <p>The borrowed code cost 1.75 bits a day; the best possible was 1.5. The extra 0.25 bits is the <a href="{G}kl-divergence">KL divergence</a> of q from p:</p>
  <div class="eq">D(p ‖ q) = H(p, q) − H(p) = Σ p × log₂(p / q)</div>
  <ul class="work"><li>It is never negative, and it is 0 only when q = p.</li><li>It is <b>not</b> symmetric. With q = (0.8, 0.1, 0.1): D(p ‖ q) ≈ 0.322 bits but D(q ‖ p) ≈ 0.278 bits. So it is not a true distance; it measures how badly q stands in for p.</li></ul>
  <div class="note"><p><b>Where you will meet it:</b> knowledge distillation trains a small model to match a big one’s probabilities (Stage 12); DPO and RLHF keep a fine-tuned LLM close to its starting model with a KL term (Lesson 42); diffusion models (Lesson 38) are trained with KL terms.</p></div>
  {quizbox("q3")}'''))

S.append(dict(id="meaning", toc="Real world", h2="Where information theory works every day", body=f'''
  <div class="ex">
   <div><h3>Language model loss</h3><p>An LLM is trained to minimise cross-entropy on the next token. A loss of 2 nats per token means a <a href="{G}perplexity">perplexity</a> of e² ≈ 7.4: on average it is as unsure as choosing among about 7 equally likely tokens.</p></div>
   <div><h3>Compression</h3><p>ZIP, PNG and the codes in your phone’s radio squeeze data towards its entropy. Text that is random letters cannot be compressed; ordinary English can.</p></div>
   <div><h3>Decision trees</h3><p>A tree asks the question that removes the most entropy about the answer, called information gain (Lesson 10).</p></div>
   <div><h3>Twenty questions</h3><p>A good player asks questions that split the remaining options in half: each answer then gives a full bit.</p></div>
   <div><h3>Sensor alarms</h3><p>An alarm that fires every hour carries almost no information; operators learn to ignore it. A rare, reliable alarm carries a lot.</p></div>
  </div>'''))

S.append(dict(id="units", toc="Units", num=False, fold=True, h2="Bits and nats: the same idea in two units", body='''
  <p>log₂ counts in bits; the natural log ln (base e ≈ 2.718) counts in nats. They differ by a fixed factor: ln x = log₂ x × ln 2, so 1 bit = 0.693 nats and 1 nat = 1.443 bits. For the cat photo, −ln 0.7 = 0.357 nats = 0.515 bits.</p>
  <p>Libraries such as PyTorch report losses in nats because ln has the simplest derivative (d/dx ln x = 1/x), which makes the gradients of Lesson 4 neat. Perplexity is e to the loss in nats, or 2 to the loss in bits: the same number either way.</p>'''))

ROUTE = [("Surprise", "Sections 1–2 · bits, and why a logarithm", ["surprise", "why-log"]),
         ("Entropy", "Sections 3–4 · average surprise, shortest codes", ["entropy", "codes"]),
         ("Losses", "Sections 5–7 · cross-entropy, the classifier loss, KL", ["cross", "loss", "kl"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["An event has chance 1/4. Its surprise is…", ["4 bits", "2 bits", "0.25 bits", "1 bit"], 1, "−log₂(1/4) = 2: two halvings, two yes/no questions.",
   ["Surprise grows with the log, not the count: 2 to what power is 4? 2.", None, "That is the chance, not the surprise.", "1 bit is a chance of 1/2."]],
  ["Which carries more information?", ["The sun rose today", "It snowed in Karachi", "They carry the same", "Neither carries any"], 1, "The rarer event is more surprising, so it tells you more.",
   ["You expected that; it carries almost no surprise.", None, "Rare and common events differ in surprise.", "Any event with chance below 1 carries some information."]],
 ],
 "q2": [
  ["A model gives the correct class probability 0.99. Its cross-entropy loss (natural log) is about…", ["0.99", "0.01", "4.6", "1"], 1, "−ln 0.99 ≈ 0.010: confident and right costs almost nothing.",
   ["That is the probability, not the loss.", None, "4.6 is the loss for 0.01, confident and wrong.", "The loss shrinks towards 0 as the probability nears 1."]],
  ["Which costs the most loss?", ["Right answer at 0.6", "Right answer at 0.3", "Right answer at 0.05", "Right answer at 0.9"], 2, "−ln 0.05 ≈ 3.0: the less probability on the truth, the bigger the loss.",
   ["−ln 0.6 ≈ 0.51.", "−ln 0.3 ≈ 1.20.", None, "−ln 0.9 ≈ 0.11, the smallest here."]],
 ],
 "q3": [
  ["The best code costs 1.5 bits a day; a borrowed code costs 1.75. The KL divergence is…", ["1.75 bits", "0.25 bits", "3.25 bits", "1.17"], 1, "KL = cross-entropy − entropy = 1.75 − 1.5.",
   ["That is the cross-entropy itself.", None, "That adds them. KL is the extra cost.", "That divides them. KL is a difference."]],
  ["KL divergence D(p ‖ q) is zero when…", ["q equals p", "p is uniform", "q is uniform", "always"], 0, "No extra cost only when your belief matches the truth.",
   [None, "A uniform p can still be matched badly by q.", "A uniform q is a poor guess unless p is also uniform.", "It is positive whenever q differs from p."]],
 ],
 "final": [
  ["The surprise of a fair coin landing heads is…", ["0 bits", "1 bit", "2 bits", "0.5 bits"], 1, "p = 1/2, and −log₂(1/2) = 1.",
   ["Zero is for certain events.", None, "That is a chance of 1/4.", "0.5 is the chance, not the surprise."]],
  ["Why use a logarithm for surprise?", ["So independent surprises add up", "To make small numbers bigger", "Because computers store logs faster", "To make probabilities negative"], 0, "Chances of independent events multiply; logs turn that into adding their surprises.",
   [None, "The log makes small chances into modest numbers, but that is not the reason.", "It comes from the maths, not the hardware.", "The minus sign makes surprises positive."]],
  ["Which coin has the highest entropy?", ["Always heads", "Heads 90% of the time", "Heads 50% of the time", "Heads 99% of the time"], 2, "A fair coin is the most uncertain: 1 bit.",
   ["Always the same: 0 bits.", "0.9 heads gives about 0.47 bits.", None, "0.99 heads gives about 0.08 bits."]],
  ["Sun 1/2, cloud 1/4, rain 1/4. The shortest average code uses…", ["2 bits a day", "1.5 bits a day", "1 bit a day", "2.5 bits a day"], 1, "The entropy, 1.5 bits: sun = 0, cloud = 10, rain = 11.",
   ["That is the plain code, not the best.", None, "One bit cannot tell three outcomes apart on average.", "That is worse than even the plain 2-bit code."]],
  ["Cross-entropy H(p, q) compares…", ["true chances p with believed chances q", "two codes of exactly the same length", "the mean of a variable and its variance", "two gradients of the same loss"], 0, "Costs come from your belief q, weighted by how often things really happen, p.",
   [None, "It compares beliefs about chances, not code lengths.", "That is Lesson 5’s spread.", "No slopes here."]],
  ["The model says cat 0.7, dog 0.2, bird 0.1 and the photo is a cat. The loss is…", ["−ln 0.7 ≈ 0.357", "−ln 0.2 ≈ 1.609", "0.7", "−ln 0.1 ≈ 2.303"], 0, "Only the probability of the right answer counts.",
   [None, "That uses the dog probability, not the right answer.", "That is the probability, not the loss.", "That uses the bird probability."]],
  ["Is KL divergence symmetric, D(p ‖ q) = D(q ‖ p)?", ["Always", "Not in general", "Only for coins", "Only in nats"], 1, "With p = (0.5, 0.25, 0.25) and q = (0.8, 0.1, 0.1): 0.322 against 0.278 bits.",
   ["Try the example: the two directions differ.", None, "Coins can be asymmetric too.", "The unit does not change which is bigger."]],
  ["An LLM has a loss of 2 nats per token. Its perplexity is about…", ["2", "7.4", "4", "0.5"], 1, "e² ≈ 7.4: as unsure as choosing among about 7 equally likely tokens.",
   ["Perplexity is e to the loss, not the loss itself.", None, "That would be 2² in bits, but this loss is in nats.", "Perplexity is at least 1."]],
 ],
}

JS_STEP = r'''
const S=[
 ['The real weather','Reports really come with p: sun 1/2, cloud 1/4, rain 1/4.','p = (1/2, 1/4, 1/4)'],
 ['The borrowed code','Built for q = (1/4, 1/4, 1/2), it uses −log₂ q bits per word: sun 2, cloud 2, rain 1.','sun = 00 · cloud = 01 · rain = 1'],
 ['Sun days','Half the days cost 2 bits.','0.5 × 2 = <mark>1</mark>'],
 ['Cloud days','A quarter of the days cost 2 bits.','0.25 × 2 = <mark>0.5</mark>'],
 ['Rain days','A quarter of the days cost 1 bit.','0.25 × 1 = <mark>0.25</mark>'],
 ['Add them','That is the cross-entropy H(p, q).','1 + 0.5 + 0.25 = <mark>1.75 bits</mark> a day'],
 ['Compare','The right code costs 1.5. The extra 0.25 bits is the KL divergence (section 7).','1.75 − 1.5 = <mark>0.25 bits</mark>'],
];
const W=['sun','cloud','rain'],P=[0.5,0.25,0.25],Lq=[2,2,1],Lp=[1,2,2];
function draw(st){
 let h='';
 W.forEach((w,i)=>{const y=40+i*55,on=(st===2&&i===0)||(st===3&&i===1)||(st===4&&i===2);
  h+=`<text x="20" y="${y+22}" style="font:600 15px var(--f-body)">${w}</text><rect x="80" y="${y}" width="${P[i]*300}" height="30" rx="5" style="fill:${on?'var(--hot-soft)':'var(--acc-soft)'};stroke:var(--acc)"/><text x="${86}" y="${y+20}" class="mut" style="font-size:12px">${P[i]===0.5?'1/2':'1/4'} of days</text>`;
  if(st>=1){for(let b=0;b<Lq[i];b++)h+=`<rect x="${250+b*26}" y="${y+5}" width="22" height="20" rx="3" class="${on?'fhot':'fink'}"/>`;h+=`<text x="${310}" y="${y+20}" class="mut" style="font-size:12px">${Lq[i]} bit${Lq[i]>1?'s':''}</text>`}
  if(st>=6){for(let b=0;b<Lp[i];b++)h+=`<rect x="${360+b*16}" y="${y+8}" width="13" height="14" rx="2" class="facc"/>`}});
 h+=`<text x="250" y="25" class="mut" style="font-size:12px">borrowed code</text>`;if(st>=6)h+=`<text x="356" y="25" class="facc" style="font-size:12px">best code</text>`;
 h+=`<text x="20" y="215" style="font:600 14px var(--f-mono)">average: ${st>=5?'1.75':st>=4?'1 + 0.5 + 0.25':st>=3?'1 + 0.5 + …':st>=2?'1 + …':'?'} bits</text>`;
 return h;
}
AM.stepper('cesteps',{steps:S,draw});
'''

JS_ENT = r'''
const $=id=>document.getElementById(id),svg=$('ent'),f=AM.fmt;
const H=p=>(p<=0||p>=1)?0:-(p*Math.log2(p)+(1-p)*Math.log2(1-p));
const X=p=>40+p*320,Y=h=>210-h*180;
function upd(){
 const p=+$('ep').value;$('epo').textContent=p.toFixed(2);
 let c='';for(let x=0;x<=1.0001;x+=0.005)c+=(c?'L':'M')+X(x).toFixed(1)+' '+Y(H(x)).toFixed(1);
 let g='';[0,0.25,0.5,0.75,1].forEach(x=>g+=`<line x1="${X(x)}" y1="25" x2="${X(x)}" y2="210" class="gr"/><text x="${X(x)}" y="228" text-anchor="middle" class="mut" style="font-size:12px">${x}</text>`);
 [0,0.5,1].forEach(h=>g+=`<text x="34" y="${Y(h)+4}" text-anchor="end" class="mut" style="font-size:12px">${h}</text>`);
 g+=`<path d="${c}" fill="none" class="acc" stroke-width="3"/><circle cx="${X(p)}" cy="${Y(H(p))}" r="7" class="fhot"/><text x="372" y="18" text-anchor="end" class="mut" style="font-size:12px">entropy in bits · chance of heads across</text>`;
 svg.innerHTML=g;
 const sh=p>0?-Math.log2(p):Infinity,st=p<1?-Math.log2(1-p):Infinity;
 $('eres').innerHTML=`<div><span>Entropy</span><b class="big">${f(H(p),3)}</b><span class="num">bits</span></div><div><span>Surprise if heads</span><b class="num">${isFinite(sh)?f(sh,3):'∞'} bits</b></div><div><span>Surprise if tails</span><b class="num">${isFinite(st)?f(st,3):'∞'} bits</b></div>`;
}
AM.sliders(['ep'],upd);
'''

JS_CE = r'''
const $=id=>document.getElementById(id),svg=$('cel'),f=AM.fmt;
const X=q=>40+q*320,Y=l=>210-l*38;
function upd(){
 const q=+$('cq').value;$('cqo').textContent=q.toFixed(2);
 let c='';for(let x=0.01;x<=1.0001;x+=0.005)c+=(c?'L':'M')+X(x).toFixed(1)+' '+Y(-Math.log(x)).toFixed(1);
 let g='';[0,0.25,0.5,0.75,1].forEach(x=>g+=`<line x1="${X(x)}" y1="20" x2="${X(x)}" y2="210" class="gr"/><text x="${X(x)}" y="228" text-anchor="middle" class="mut" style="font-size:12px">${x}</text>`);
 [0,1,2,3,4].forEach(l=>g+=`<text x="34" y="${Y(l)+4}" text-anchor="end" class="mut" style="font-size:12px">${l}</text>`);
 g+=`<path d="${c}" fill="none" class="acc" stroke-width="3"/><circle cx="${X(q)}" cy="${Y(-Math.log(q))}" r="7" class="fhot"/><text x="372" y="18" text-anchor="end" class="mut" style="font-size:12px">loss −ln q · chance on the right answer across</text>`;
 svg.innerHTML=g;
 $('cres').innerHTML=`<div><span>Loss −ln q</span><b class="big">${f(-Math.log(q),3)}</b><span class="num">nats = ${f(-Math.log2(q),3)} bits</span></div><div><span>The model is</span><b class="num">${q>=0.9?'sure and right':q>=0.5?'leaning right':q>=0.2?'unsure':'sure of something else'}</b></div>`;
}
AM.sliders(['cq'],upd);
'''

LESSON = dict(
    num=6, slug="06-information", stage=1, stage_name="Math foundations", concept="info",
    title="Information: entropy, cross-entropy and KL divergence", short="Information",
    lede="Why does “it snowed in Karachi” tell you more than “the sun rose”? You will measure surprise in bits, find the shortest code for a weather report, and see why cross-entropy is the loss that trains classifiers and language models.",
    minutes=50, needs="needs Lesson 5",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_ENT, JS_CE],
    notebook="lesson-06-information.ipynb",
    nb_intro="Now type it yourself. The notebook computes surprise and entropy, builds the weather codes and checks their average length, compares cross-entropy and KL divergence both ways, and shows the classifier loss and perplexity.",
    keyterms=[("surprise", "surprise"), ("bit", "bit"), ("entropy", "entropy"), ("cross-entropy", "cross-entropy"), ("nat", "nat"), ("kl-divergence", "KL divergence"), ("perplexity", "perplexity")],
    prev=("Lesson 5 · Probability", "The chances this lesson turns into bits.", "../05-probability/"),
    next=("Lesson 7 · Linear regression", "Stage 2 begins: fitting a line by minimising error.", "../07-linear-regression/"),
    next_text="This finishes Stage 1. Next, Stage 2 opens with Lesson 7: linear regression, where matrices, gradients, gradient descent and a loss come together to fit a model to data.",
    read='<a href="../../sources/#src-itila">MacKay, Information Theory, Inference, and Learning Algorithms</a>, chapter 2 (probability, entropy and inference); chapter 8 is optional. Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Surprise, bits, entropy, shortest codes, cross-entropy, the classifier loss and KL divergence on one page. Prints on one sheet.",
    key_aria="cross-entropy equals entropy plus KL divergence",
    key=[(None, "H(p,q)", "Cross-entropy", "cost with your belief q"), ("=", "H(p)", "Entropy", "the best possible cost"), ("+", "D(p‖q)", "KL divergence", "the extra cost of being wrong")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#surprise">Surprise</a> −log₂ p measures how much an event tells you. <a href="../../../glossary/#entropy">Entropy</a> is the average surprise, and the shortest average code. <a href="../../../glossary/#cross-entropy">Cross-entropy</a> is the average surprise when you believe the wrong chances; it is the loss that trains classifiers and LLMs.</p>'),
     dict(h="Formulas", body='<table><tr><td>Surprise</td><td class="eq">−log₂ p bits</td></tr><tr><td>Entropy</td><td class="eq">H(p) = Σ p (−log₂ p)</td></tr><tr><td>Cross-entropy</td><td class="eq">H(p,q) = Σ p (−log₂ q)</td></tr><tr><td>KL</td><td class="eq">D(p‖q) = Σ p log₂(p/q) ≥ 0</td></tr><tr><td>Classifier loss</td><td class="eq">−ln q(correct)</td></tr><tr><td>Perplexity</td><td class="eq">e^(loss in nats)</td></tr></table>'),
     dict(h="Numbers", body='<table><tr><td>Fair coin</td><td>1 bit</td></tr><tr><td>Coin 90/10</td><td>0.469 bits</td></tr><tr><td>Die</td><td>2.585 bits</td></tr><tr><td>Weather ½ ¼ ¼</td><td>1.5 bits; code 0, 10, 11</td></tr><tr><td>Borrowed code</td><td>1.75 bits; KL 0.25</td></tr><tr><td>Cat at 0.7</td><td class="eq">−ln 0.7 = 0.357 nats</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>Rare news is big news; certain news is 0 bits.</li><li>Entropy is how unpredictable a source is, and the best compression possible.</li><li>Cross-entropy punishes being sure and wrong hardest.</li><li>KL is not a distance: D(p‖q) ≠ D(q‖p).</li></ul>'),
     dict(h="Units", body='<ul><li>log₂: bits. ln: nats. 1 nat ≈ 1.443 bits.</li><li>PyTorch losses are in nats.</li><li>Perplexity 7.4 ≈ choosing among about 7 tokens.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>p = np.array([0.5, 0.25, 0.25]); q = np.array([0.25, 0.25, 0.5])\nH  = -(p * np.log2(p)).sum()        # 1.5\nCE = -(p * np.log2(q)).sum()        # 1.75\nKL = (p * np.log2(p / q)).sum()     # 0.25\n-np.log(0.7)                         # 0.357, the classifier loss</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: surprise, why a log, entropy, "
          "the shortest code, cross-entropy, the classifier loss and KL divergence. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Surprise in bits"),
 ("code", "def surprise(p):\n    return 0.0 - np.log2(p)          # 0.0 - avoids printing -0.000\n\nfor p, what in [(1, \"certain\"), (1/2, \"coin heads\"), (1/4, \"two heads\"), (1/8, \"number 1-8\"), (1/6, \"a die shows 6\")]:\n    print(f\"{what:<14} p = {p:.3f}  surprise = {surprise(p):.3f} bits\")"),
 ("md", "## 2. Why a logarithm: independent surprises add"),
 ("code", "print(\"two coins:\", surprise(1/2 * 1/2), \"=\", surprise(1/2) + surprise(1/2))"),
 ("md", "## 3. Entropy: the average surprise"),
 ("code", "def entropy(p):\n    p = np.asarray(p, dtype=float)\n    p = p[p > 0]                      # 0 x log 0 counts as 0\n    return float(-(p * np.log2(p)).sum())\n\nprint(\"fair coin:\", entropy([0.5, 0.5]))\nprint(\"coin 90/10:\", round(entropy([0.9, 0.1]), 3))\nprint(\"coin 99/1:\", round(entropy([0.99, 0.01]), 3))\nprint(\"fair die:\", round(entropy([1/6] * 6), 3))\n\nps = np.linspace(0.001, 0.999, 300)\nplt.figure(figsize=(4.5, 3)); plt.plot(ps, [entropy([x, 1 - x]) for x in ps], lw=3)\nplt.xlabel(\"chance of heads\"); plt.ylabel(\"entropy (bits)\"); plt.grid(alpha=.3); plt.show()"),
 ("md", "## 4. The shortest code for the weather"),
 ("code", "p = {\"sun\": 0.5, \"cloud\": 0.25, \"rain\": 0.25}\nplain = {\"sun\": \"00\", \"cloud\": \"01\", \"rain\": \"10\"}\nsmart = {\"sun\": \"0\", \"cloud\": \"10\", \"rain\": \"11\"}\nfor name, code in [(\"plain\", plain), (\"smart\", smart)]:\n    print(name, \"code:\", sum(p[w] * len(code[w]) for w in p), \"bits a day\")\nprint(\"entropy:\", entropy(list(p.values())))\n\n# send 10,000 days and count the bits\nrng = np.random.default_rng(0)\ndays = rng.choice(list(p), size=10_000, p=list(p.values()))\nmessage = \"\".join(smart[d] for d in days)\nprint(\"10,000 days with the smart code:\", len(message), \"bits =\", len(message) / 10_000, \"per day\")"),
 ("md", "## 5. Cross-entropy and 7. KL divergence"),
 ("code", "def cross_entropy(p, q):\n    p, q = np.asarray(p, float), np.asarray(q, float)\n    return float(-(p * np.log2(q)).sum())\n\ndef kl(p, q):\n    p, q = np.asarray(p, float), np.asarray(q, float)\n    m = p > 0\n    return float((p[m] * np.log2(p[m] / q[m])).sum())\n\np = [0.5, 0.25, 0.25]; q = [0.25, 0.25, 0.5]; q2 = [0.8, 0.1, 0.1]\nprint(\"H(p) =\", entropy(p), \"| H(p, q) =\", cross_entropy(p, q), \"| KL =\", kl(p, q))\nprint(\"not symmetric: D(p||q2) =\", round(kl(p, q2), 3), \" D(q2||p) =\", round(kl(q2, p), 3))"),
 ("md", "## 6. The classifier loss\n\nCross-entropy with the true answer as (1, 0, 0) keeps only −ln of the probability on the right answer. Natural log: nats."),
 ("code", "for q_right in [0.99, 0.9, 0.7, 0.5, 0.1, 0.01]:\n    print(f\"probability on the right answer {q_right:<5} -> loss {-np.log(q_right):.3f} nats ({-np.log2(q_right):.3f} bits)\")\n\nprobs = np.array([0.7, 0.2, 0.1])      # cat, dog, bird\ntruth = np.array([1, 0, 0])            # it is a cat\nprint(\"full cross-entropy:\", round(float(-(truth * np.log(probs)).sum()), 3))\nprint(\"perplexity for a loss of 2 nats:\", round(np.exp(2), 2))"),
 ("md", "## Try changing this\n\n- In section 3, find the coin whose entropy is exactly 0.5 bits (try values near 0.11).\n- In section 4, design a code for a rainy town (sun 1/4, cloud 1/4, rain 1/2) and check its average.\n- In section 6, give the model `[0.4, 0.4, 0.2]`. Is the loss bigger or smaller than with `[0.7, 0.2, 0.1]`?"),
]

F = "../lessons/06-information/"
TERMS = [
 dict(id="surprise", name="Surprise", also="information content, self-information", defn="How much you learn when an event of chance p happens: −log₂ p bits. Halving the chance adds one bit; a certain event carries 0 bits.",
      phys="“It snowed in Karachi” carries far more information than “the sun rose”.", first=(F + "#surprise", "Lesson 6 · 1 Surprise"), rel=["bit", "entropy"]),
 dict(id="bit", name="Bit", also="binary digit, shannon", defn="The unit of information with log₂: the surprise of one fair yes/no outcome.",
      phys="One well-chosen yes/no question; one 0 or 1 in a message.", first=(F + "#surprise", "Lesson 6 · 1 Surprise"), rel=["surprise", "nat"]),
 dict(id="entropy", name="Entropy", also="H(p), Shannon entropy", defn="The average surprise of a source: Σ p × (−log₂ p). It is also the shortest average length any decodable code can reach.",
      phys="How unpredictable a source is: a fair coin 1 bit, a 90/10 coin 0.47 bits, a fair die 2.585 bits. The limit of compression.", first=(F + "#entropy", "Lesson 6 · 3 Entropy"), rel=["surprise", "cross-entropy"]),
 dict(id="cross-entropy", name="Cross-entropy", also="H(p, q), log loss", defn="The average surprise when outcomes follow p but you believe q: Σ p × (−log q). With a one-hot truth it is −log q(correct answer).",
      phys="The loss that trains classifiers and language models: it punishes putting little probability on the right answer, and being sure and wrong hardest.", first=(F + "#cross", "Lesson 6 · 5 Cross-entropy"), rel=["entropy", "kl-divergence"]),
 dict(id="nat", name="Nat", also="natural unit of information", defn="The unit of information with the natural log ln. 1 nat ≈ 1.443 bits.",
      phys="The unit PyTorch losses are reported in.", first=(F + "#loss", "Lesson 6 · 6 As a loss"), rel=["bit"]),
 dict(id="kl-divergence", name="KL divergence", also="Kullback–Leibler divergence, relative entropy, D(p ‖ q)", defn="The extra cost of using q instead of the true p: H(p, q) − H(p) = Σ p log(p/q). Never negative, zero only if q = p, and not symmetric.",
      phys="How badly one set of chances stands in for another: used to keep a fine-tuned model close to its original and to distil a big model into a small one.", first=(F + "#kl", "Lesson 6 · 7 KL divergence"), rel=["cross-entropy", "entropy"]),
 dict(id="perplexity", name="Perplexity", also="PPL", defn="e to the cross-entropy loss in nats (or 2 to the loss in bits): the number of equally likely choices the model is as unsure as.",
      phys="An LLM with a loss of 2 nats per token is about as unsure as choosing among 7 tokens.", first=(F + "#meaning", "Lesson 6 · 8 Real world"), rel=["cross-entropy"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l06_yt.py"))
