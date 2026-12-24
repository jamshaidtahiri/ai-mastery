"""Lesson 38 · Diffusion and image generation.
Facts checked at source on 24 Dec 2026 (Ho, Jain and Abbeel, arXiv 2006.11239, "Denoising Diffusion Probabilistic Models"):
T = 1000; betas linear from 1e-4 to 0.02; q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I); Algorithm 1 trains on
|| eps - eps_theta(sqrt(abar) x0 + sqrt(1 - abar) eps, t) ||^2; Algorithm 2 samples with x_{t-1} = (x_t - (1 - alpha_t)/sqrt(1 - abar_t) eps_theta)/sqrt(alpha_t) + sigma_t z;
sigma_t^2 = beta_t and beta-tilde gave similar results; predicting x0 "led to worse sample quality early in our experiments"; CIFAR-10 IS 9.46,
FID 3.17; a U-Net with group norm, self-attention at 16 x 16 and the Transformer's sinusoidal step embedding.
Latent diffusion (Rombach and others, arXiv 2112.10752): diffusion in the latent space of a pretrained autoencoder; cross-attention for conditioning.
Experiment (course machine, /home/user/s6/l38): scikit-learn digits, 80/20 split; MLP denoiser (189,568 weights) told the step and the digit."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, your_turn

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l38_results.json")))
NB = lambda f: open(os.path.join(HERE, "l38_nb", f + ".py")).read().rstrip("\n")
K = R["keep"]
P38 = "../../papers/ddpm/"

S = []
S.append(dict(id="why", toc="Making from noise", h2="Making a picture by removing noise", body=f'''
  <p>Lesson 37 turned pictures into words. This lesson runs the other way: make a new picture. The idea behind almost every open image generator today is surprisingly plain. Take real pictures and spoil them with noise, a little at a time, until nothing is left but static. Then train a network to undo one small step of spoiling. To make a new picture, start from pure static and undo, step after step, until a picture appears.</p>
  <p>Think of a drop of ink spreading in a glass of water. Spreading is easy and happens by itself; un-spreading never does. A <a href="{G}diffusion-model">diffusion model</a> learns to run that film backwards, one frame at a time. Each frame is a small, easy guess. A thousand small guesses add up to something no single guess could make.</p>
  <p>It is also how a restorer cleans a badly faded photograph. They do not repaint it in one go. They remove a little grime, look again, remove a little more, and at each stage their knowledge of what faces usually look like tells them which marks are dirt and which are the picture.</p>
'''))

S.append(dict(id="forward", toc="Adding noise", h2="Spoiling a picture, step by step", body=f'''
  <p>The spoiling is called the <a href="{G}forward-process">forward process</a>. At each of T = 1,000 steps a little noise is mixed in. The 2020 paper that made the method work, Denoising Diffusion Probabilistic Models (DDPM), used a <a href="{G}noise-schedule">noise schedule</a> that starts very gently (β = 0.0001 at step 1) and grows to β = 0.02 at step 1,000.</p>
  <p>The useful fact is that you never have to do the steps one by one. After t steps, a picture x₀ has become</p>
  <p class="eq">x<sub>t</sub> = √ᾱ<sub>t</sub> · x₀ + √(1 − ᾱ<sub>t</sub>) · ε</p>
  <p>where ε is fresh random noise and ᾱ<sub>t</sub> is the product of all the (1 − β) up to step t. The two weights are the share of picture left and the share of noise added. Worked out for the paper’s schedule:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>step t</th><th>1</th><th>50</th><th>100</th><th>250</th><th>500</th><th>750</th><th>1,000</th></tr></thead><tbody>
   <tr><td>picture kept, √ᾱ</td>{"".join(f'<td class="num">{K[t][0]:.3f}</td>' for t in ("1","50","100","250","500","750","1000"))}</tr>
   <tr><td>noise added, √(1 − ᾱ)</td>{"".join(f'<td class="num">{K[t][1]:.3f}</td>' for t in ("1","50","100","250","500","750","1000"))}</tr>
  </tbody></table></div>
  <p>Check one column yourself: at step 250, 0.724² + 0.690² = 0.524 + 0.476 = 1. The two squares always add to 1, so the picture fades while the noise grows and the overall size of the numbers stays the same. By step 1,000 less than 1% of the picture is left: it is static.</p>
'''))

STEPS = stepper_html("ddsteps", "Worked example: a 3 appears from static",
    "The course’s model making a 3, shown at seven of its 1,000 steps. Press Play, or use Back and Next.",
    "Step-through of diffusion sampling: pure noise at step 999, then 750, 500, 250, 100, 50, and a clean 3 at step 0", viewbox="0 0 420 300")

S.append(dict(id="reverse", toc="Removing noise", h2="Learning to remove noise", body=f'''
  <p>The network is a <a href="{G}denoiser">denoiser</a>. It is shown a spoiled picture x<sub>t</sub> and told the step t, and asked one question: what noise was added? Training is the paper’s Algorithm 1, four lines long:</p>
  <ol>
   <li>take a real picture x₀ and pick a step t at random from 1 to 1,000;</li>
   <li>draw noise ε and make x<sub>t</sub> with the formula above, in one jump;</li>
   <li>ask the network for its guess of ε;</li>
   <li>nudge its weights to shrink the squared difference between guess and truth (Lesson 7’s mean squared error).</li>
  </ol>
  <p>Making a picture is Algorithm 2. Start with pure noise at step 1,000. At each step, subtract a scaled share of the guessed noise, then add back a little fresh noise, and move to the step before. The fresh noise sounds odd, but it keeps the process from settling on one bland average picture. At step 0 you have a new picture.</p>
  {STEPS}
  <p>A useful window into the model: at any step, its noise guess also gives a guess of the finished picture, by solving the formula for x₀. Early on that guess is a blurry “some digit”; by step 250 it is already clearly a 3. The lab below shows it live.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="ours", toc="Our model", h2="Our experiment: making handwritten digits", body=f'''
  <p>We trained a small diffusion model on the 8 × 8 handwritten digits from scikit-learn (Lesson 24), using the paper’s T = 1,000 and its schedule. The denoiser is a small fully connected network, {R["weights"]:,} weights, told three things: the noisy digit, the step (as sines and cosines, like Lesson 31’s positions) and which digit to make. Training took {R["train_seconds"]} seconds on two processor cores of the course machine.</p>
  <p>Is what it makes any good? We asked two questions.</p>
  <ul>
   <li><b>Does it look like the digit asked for?</b> A separate digit reader, trained on real digits and right on about 98% of real test digits, read 500 generated digits (50 of each): it agreed with about 97% of them, in two runs with two different readers. The weakest were 9s and 1s.</li>
   <li><b>Is it new, or a copy?</b> For each generated digit we found the closest training digit. The median distance was {R["nn_gen"]:.2f}; for real test digits, which the model never saw, it is {R["nn_test"]:.2f}. Not one generated digit was a near-copy, which we define as closer than 1.0 to some training digit (straight-line distance over the 64 pixels, each from −1 to 1); no real test digit comes that close either. The model has learned what digits look like, not memorised the training set.</li>
  </ul>
  <p>One weakness shows up when you measure: digits of the same kind vary less among themselves than real ones do (an average spread of {R["nb"]["eps"]["spread"]:.2f} against {R["nb"]["real"]["spread"]:.2f}). The model plays safe. The <a href="{P38}">paper walk-through</a> tests the paper’s choice of predicting the noise against predicting the clean digit directly, and finds a trade-off between variety and copying.</p>
'''))

S.append(dict(id="lab", toc="Making lab", h2="Try it: watch a digit appear", body='''
  <p>The trained model runs in your browser. On the left, spoil a real digit by hand; on the right, make a new one from static and watch both the noisy picture and the model’s running guess of the finished digit.</p>
  <h3>Spoil a real digit</h3>
  <div class="btns" id="fpick" role="group" aria-label="Real test digits"></div>
  <div class="ctl"><label for="ft">Step t</label><input type="range" id="ft" min="0" max="1000" step="10" value="250"><output id="fto" class="num">250</output></div>
  <div style="display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start">
   <svg id="fgrid" viewBox="0 0 200 200" width="200" height="200" role="img" aria-label="The real digit after t noising steps"></svg>
   <div class="res" id="fres" aria-live="polite" style="flex:1;min-width:220px"></div>
  </div>
  <h3>Make a new digit</h3>
  <div class="btns" id="rpick" role="group" aria-label="Digit to make"></div>
  <p class="btns"><button type="button" class="am-btn" id="ragain">Same digit, new static</button></p>
  <div style="display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start">
   <figure style="margin:0"><svg id="rgrid" viewBox="0 0 200 200" width="200" height="200" role="img" aria-label="The picture at the current step"></svg><figcaption style="font-size:13px;color:var(--mute);margin-top:4px">the picture at step <span id="rstep" class="num">1000</span></figcaption></figure>
   <figure style="margin:0"><svg id="rguess" viewBox="0 0 200 200" width="200" height="200" role="img" aria-label="The model's guess of the finished digit"></svg><figcaption style="font-size:13px;color:var(--mute);margin-top:4px">the model’s guess of the finished digit</figcaption></figure>
  </div>
  <div class="res" id="rres" aria-live="polite"></div>
  <ol class="try">
   <li>Spoil a digit to step 250, then 500. At which step can you no longer tell what it was?</li>
   <li>Make a 3 and watch the right-hand guess. At about which step does it settle on a shape?</li>
   <li>Press “Same digit, new static” a few times. No two results are the same: why not?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the cost of a thousand steps", body=f'''
  <ul>
   <li><b>Measured, size:</b> {R["weights"]:,} weights, {R["weights"] * 4 / 1e6:.2f} MB as 32-bit numbers.</li>
   <li><b>Measured, time:</b> one digit takes 1,000 calls of the network. Each call does about 188,000 multiply-adds (the four weight matrices; the 832 biases and the label table add no multiplications), so a digit costs about 188 million. The lab’s plain JavaScript makes one in about {R["js_ms"]} ms in Node.js 22 on the course machine; NumPy in the notebook takes about the same for one digit, and makes ten at once in about half a second, because they share each step. A small board will be slower: time it there.</li>
   <li><b>Steps × network:</b> the cost is the number of steps times the cost of one network call. A classifier answers in one call; a diffusion model needs a thousand. Methods that sample in far fewer steps exist; this lesson does not test them.</li>
   <li><b>Make the picture smaller:</b> latent diffusion (Rombach and others, 2021) runs the steps on a small compressed version of the picture made by a pretrained autoencoder, then decodes it once at the end. Every step gets cheaper. It is how the open image generators of today fit on ordinary hardware.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where diffusion is used", body='''
  <ul>
   <li><b>Images from text:</b> open image generators are latent diffusion models, steered by a text encoder through cross-attention (Lesson 31’s cross-attention).</li>
   <li><b>Repair and fill:</b> the same denoiser can fill in a missing part of a photo, or clean a noisy scan, because removing noise is exactly what it learned.</li>
   <li><b>Training data:</b> making extra pictures of rare cases, such as damaged parts, to train an inspection model. Check that the made pictures are new, as section 4 did, and never test on them.</li>
   <li><b>Beyond pictures:</b> the same recipe makes sound, motion paths for robots and molecule shapes.</li>
  </ul>
  <p>A word of care: generated pictures can be mistaken for real ones. Label them as made, and do not use them where a real photograph is expected as evidence.</p>
'''))

S.append(dict(id="further", toc="Guess of the end", num=False, fold=True, h2="The model’s guess of the finished picture", body='''
  <p>The forward formula x<sub>t</sub> = √ᾱ<sub>t</sub> x₀ + √(1 − ᾱ<sub>t</sub>) ε can be turned around: if you knew the noise, x₀ = (x<sub>t</sub> − √(1 − ᾱ<sub>t</sub>) ε) ÷ √ᾱ<sub>t</sub>. Put the model’s guess of the noise in, and you get its guess of the finished picture at any step.</p>
  <p>At step 600 the course’s model, given a test digit that is mostly static, guesses a digit within about 0.38 per pixel on a scale from −1 to 1. The notebook’s second exercise computes this. Some later methods use this guess directly to take bigger steps.</p>
'''))

ROUTE = [("The idea", "Sections 1–3 · making from noise, adding noise, removing it", ["why", "forward", "reverse"]),
         ("The evidence", "Sections 4–5 · our digit maker and the lab", ["ours", "lab"]),
         ("Use it and prove it", "Sections 6–7, the quiz, then the notebook", ["edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["During training, what does the denoiser try to predict?", ["The step number t", "The noise that was added", "Which digit the picture shows", "The next pixel in reading order"], 1, "Algorithm 1: the target is ε, the noise mixed into x₀ to make x_t.",
   ["The step is given to it.", None, "That is a classifier’s job.", "That is an autoregressive model."]],
  ["Why is fresh noise added at each sampling step?", ["To make sampling slower", "To keep pictures varied instead of one bland average", "To undo the mistakes the previous step made, exactly and completely", "Because the network needs it as an input"], 1, "Without it every run from the same start drifts toward a safe average.",
   ["Speed is not the reason.", None, "Nothing can undo them exactly.", "The network’s input is x_t and t."]],
 ],
 "final": [
  ["With the paper’s schedule, how much of the picture is left at step 500?", ["About half", "About 28%", "About 6%", "None at all"], 1, "√ᾱ at step 500 is 0.280.",
   ["The schedule is not linear in the picture kept.", None, "That is step 750.", "A trace remains until the very end."]],
  ["Why can training jump straight to any step t?", ["Because the network is very fast", "Because x_t has a closed form from x₀ and one draw of noise", "Because only step 1,000 is trained", "Because the noise added is the same every time, so it can be stored"], 1, "x_t = √ᾱ x₀ + √(1 − ᾱ) ε, so no loop over earlier steps is needed.",
   ["Speed does not remove the need for the loop.", None, "Every step from 1 to 1,000 is trained.", "Fresh noise is drawn every time."]],
  ["At step 250, √ᾱ = 0.724 and √(1 − ᾱ) = 0.690. What do their squares add to?", ["1.414", "1", "0.5", "It depends on the picture"], 1, "0.524 + 0.476 = 1, at every step of every schedule of this kind.",
   ["That adds the numbers, not their squares.", None, "That is one of the squares, roughly.", "The schedule does not depend on the picture."]],
  ["How many network calls does it take to make one digit with our model?", ["1", "1,000", "64", "10,000"], 1, "One call for each of the T = 1,000 steps.",
   ["That is a classifier.", None, "That is the pixels.", "That is ten times too many."]],
  ["How did we check that the model does not just copy training digits?", ["By looking at the training loss", "By the distance from each made digit to its nearest training digit", "By reading the made digits with a classifier", "By counting the weights in the model"], 1, f"Made digits sat a median {R['nn_gen']:.2f} from the nearest training digit, and none was a near-copy.",
   ["A low loss can come with copying.", None, "That checks the kind of digit, not whether it is new.", "Weights say nothing about copying."]],
  ["What does latent diffusion change?", ["It removes the noise in one step", "It runs the steps on a small compressed version of the picture", "It needs no training at all, because it reuses a trained classifier instead", "It makes the pictures in black and white only"], 1, "A pretrained autoencoder squeezes the picture; every step works on the small version.",
   ["It still takes many steps.", None, "It trains a denoiser like DDPM.", "Colour is no problem for it."]],
  ["The model’s guess of the finished digit at step 600 is already a clear 3. What does that tell you?", ["Sampling could stop at step 600 with no loss", "The rough shape is decided early; later steps add detail", "The model has copied a training 3 exactly", "The noise has run out at step 600"], 1, "Big structure first, fine detail last, as you saw in the lab.",
   ["The guess is still blurry there.", None, "None of its digits was a near-copy.", "Noise is added until the last step."]],
  ["You want to make extra pictures of cracked propellers to train an inspection model. What must you avoid?", ["Making more than ten pictures", "Testing the inspection model on the made pictures", "Telling the model which kind to make", "Using a noise schedule at all"], 1, "Test only on real pictures; made pictures can carry the generator’s blind spots.",
   ["Quantity is not the risk.", None, "That is how our model was told the digit.", "A schedule is part of every diffusion model."]],
 ],
}

SN = json.dumps({t: R["snaps"][t] for t in ("999", "750", "500", "250", "100", "50", "0")})
STEPSJS = r'''
const DS=[['Step 999: static','Pure random noise. The model is told: make a 3.','x₉₉₉ ≈ noise'],
 ['Step 750','Each step removes a little of the guessed noise. Little has changed yet.','x₇₅₀'],
 ['Step 500','A faint brighter region appears where the strokes will be.','x₅₀₀'],
 ['Step 250','The rough shape of a 3 is there.','x₂₅₀'],
 ['Step 100','The strokes sharpen; the background darkens.','x₁₀₀'],
 ['Step 50','Fine detail. Small steps now, because the schedule is gentle here.','x₅₀'],
 ['Step 0: a new 3','The finished digit. No training digit is this exact 3.','x₀']];
const DSN=@@SN@@,DK=['999','750','500','250','100','50','0'];
function drawDd(st){const v=DSN[DK[st]],c=30,x0=90,y0=20;let h='';
 for(let i=0;i<64;i++){const r=Math.floor(i/8),q=i%8,b=Math.max(-1,Math.min(1,v[i]));h+=`<rect x="${x0+q*c}" y="${y0+r*c}" width="${c-1}" height="${c-1}" style="fill:var(--ink);opacity:${(0.06+0.9*(b+1)/2).toFixed(3)}"/>`}
 h+=`<text x="210" y="${y0+262}" text-anchor="middle" style="font:600 13px var(--f-body);fill:var(--mute)">step ${DK[st]}</text>`;return h}
AM.stepper('ddsteps',{steps:DS,draw:drawDd});
'''.replace("@@SN@@", SN)

LABJS = r'''
const $=id=>document.getElementById(id);
@@DDPM@@
let M=null,REAL=null,fi=0,rc=3,seed=1,running=0;
function grid(id,v){const c=25;let h='';for(let i=0;i<64;i++){const r=Math.floor(i/8),q=i%8,b=Math.max(-1,Math.min(1,v[i]));h+=`<rect x="${q*c}" y="${r*c}" width="${c-1}" height="${c-1}" style="fill:var(--ink);opacity:${(0.06+0.9*(b+1)/2).toFixed(3)}"/>`}$(id).innerHTML=h}
let fnoise=null;
function fwd(){if(!REAL)return;const t=+$('ft').value;$('fto').textContent=t;const x0=REAL[fi];
 if(!fnoise){const r=DDPM.rng(7+fi);fnoise=Array.from({length:64},()=>DDPM.randn(r))}
 const ab=t===0?1:DDPM.abar[t-1],a=Math.sqrt(ab),b=Math.sqrt(1-ab);grid('fgrid',x0.map((v,i)=>a*v+b*fnoise[i]));
 $('fres').innerHTML=`<div><span>Picture kept, √ᾱ</span><b class="num">${a.toFixed(3)}</b></div><div><span>Noise added, √(1 − ᾱ)</span><b class="num">${b.toFixed(3)}</b></div><div><span>Squares add to</span><b class="num">${(a*a+b*b).toFixed(3)}</b></div>`}
function make(){if(!M)return;const my=++running,rng=DDPM.rng(seed*1000+rc);let x=new Float32Array(64).map(()=>DDPM.randn(rng)),t=999;const t0=performance.now();
 $('rres').textContent=(rc===8?'Making an ':'Making a ')+rc+'…';
 function chunk(){if(my!==running)return;for(let k=0;k<25&&t>=0;k++,t--){const e=DDPM.eps(M,x,t,rc),kk=DDPM.beta[t]/Math.sqrt(1-DDPM.abar[t]),ia=1/Math.sqrt(DDPM.alpha[t]),sb=Math.sqrt(DDPM.beta[t]);
   const g=x.map((v,i)=>(v-Math.sqrt(1-DDPM.abar[t])*e[i])/Math.sqrt(DDPM.abar[t]));
   for(let i=0;i<64;i++){x[i]=(x[i]-kk*e[i])*ia;if(t>0)x[i]+=sb*DDPM.randn(rng)}
   if(k===24||t===0){grid('rgrid',x);grid('rguess',g);$('rstep').textContent=Math.max(t,0)}}
  if(t>=0)requestAnimationFrame(chunk);else $('rres').innerHTML=`<div><span>Made</span><b class="num">${rc===8?'an':'a'} ${rc}</b></div><div><span>Network calls</span><b class="num">1,000</b></div><div><span>Time in your browser</span><b class="num">${Math.round(performance.now()-t0)} ms, with drawing</b></div>`}
 chunk()}
$('ft').oninput=fwd;$('ragain').onclick=()=>{seed++;make()};
for(let d=0;d<10;d++){const b=document.createElement('button');b.type='button';b.textContent=(d===8?'Make an ':'Make a ')+d;b.setAttribute('aria-pressed',d===rc);b.onclick=()=>{rc=d;seed=1;$('rpick').querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));make()};$('rpick').appendChild(b)}
Promise.all([DDPM.load('ddpm-digits.bin'),fetch('diffusion-digits.json').then(r=>{if(!r.ok)throw new Error('status '+r.status);return r.json()})]).then(([m,d])=>{M=m;REAL=d.digits;
 REAL.forEach((v,i)=>{const b=document.createElement('button');b.type='button';b.textContent='Real '+i;b.setAttribute('aria-pressed',i===0);b.onclick=()=>{fi=i;fnoise=null;$('fpick').querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));fwd()};$('fpick').appendChild(b)});
 fwd();make()}).catch(e=>{$('rres').textContent='The model could not be loaded ('+(e&&e.message||e)+'). Reload the page to try again.'});
'''
LABJS = LABJS.replace("@@DDPM@@", open(os.path.join(HERE, "l38_ddpm.js")).read())

LESSON = dict(
    num=38, slug="38-diffusion", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="diffusion",
    title="Diffusion and image generation", short="Diffusion",
    lede="Make new pictures by learning to remove noise. You will spoil digits step by step with the paper’s formula, train a small diffusion model that draws handwritten digits, check that it makes new ones rather than copies, and watch a digit appear from static in your browser.",
    minutes=45, needs="needs Lessons 7, 24 and 31",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-38-diffusion.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. The trained model sits in <code>data/</code>; Colab fetches it once. The paper walk-through has its own notebook, which trains the model with PyTorch.",
    nb_intro="Now build it yourself. The notebook spoils digits with the closed form, runs the course’s denoiser and the paper’s sampling loop in plain NumPy, turns a noise guess into a guess of the finished digit, reads the made digits with a classifier, and checks for copies.",
    keyterms=[("diffusion-model", "diffusion model"), ("forward-process", "forward process"), ("noise-schedule", "noise schedule"), ("denoiser", "denoiser")],
    prev=("Lesson 37 · Vision-language models", "Pictures and pages into words.", "../37-vision-language-ocr/"),
    next=("Lesson 39 · Markov decision processes", "Stage 7: learning to act.", "../39-mdp/"),
    next_text="That closes Stage 6. Next, Stage 7: reinforcement learning, starting with Lesson 39, where a model learns not from examples but from the results of its own actions.",
    read=f'The paper: Ho, Jain and Abbeel, <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a> (2020): section 2 (the forward process), section 3.2 and Algorithms 1 and 2; the <a href="{P38}">paper walk-through</a> reads it with you. Then Rombach and others, <a href="https://arxiv.org/abs/2112.10752">High-Resolution Image Synthesis with Latent Diffusion Models</a> (2021), sections 3 and 4.',
)

CHEAT = dict(
    lede="Spoil with noise in one jump, learn to guess the noise, then remove it a step at a time. Prints on one sheet.",
    key_aria="x t equals square root of alpha bar times x zero plus square root of one minus alpha bar times noise; the loss is the squared error between the noise and its guess",
    key=[(None, "x<sub>t</sub> = √ᾱ<sub>t</sub> x₀ + √(1 − ᾱ<sub>t</sub>) ε", "Spoil", "t = 250: 0.724, 0.690"), ("train", "loss = ‖ε − ε̂(x<sub>t</sub>, t)‖²", "Learn", "guess the noise")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#diffusion-model">diffusion model</a> learns to undo the <a href="../../../glossary/#forward-process">forward process</a>: its <a href="../../../glossary/#denoiser">denoiser</a> guesses the noise at any step of the <a href="../../../glossary/#noise-schedule">noise schedule</a>, and sampling removes it step by step from pure static.</p>'),
     dict(h="The paper’s numbers", body='<table><tr><td>steps T</td><td class="eq">1,000</td></tr><tr><td>β at step 1</td><td class="eq">0.0001</td></tr><tr><td>β at step 1,000</td><td class="eq">0.02</td></tr><tr><td>picture left at 500</td><td class="eq">28%</td></tr></table>'),
     dict(h="Making a picture", body='<ol><li>start from pure noise</li><li>guess the noise</li><li>remove a share of it</li><li>add a little fresh noise</li><li>repeat down to step 0</li></ol>'),
     dict(h="Checks and costs", body='<ul><li>Read made pictures with a classifier.</li><li>Measure distance to the nearest training picture.</li><li>Cost = steps × one network call.</li><li>Latent diffusion: work on a small version.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>t = randint(1, 1000); eps = randn_like(x0)                  # Algorithm 1\nxt = sqrt(abar[t]) * x0 + sqrt(1 - abar[t]) * eps\nloss = ((model(xt, t) - eps) ** 2).mean()\nfor t in reversed(range(1000)):                             # Algorithm 2\n    x = (x - beta[t] / sqrt(1 - abar[t]) * model(x, t)) / sqrt(alpha[t]) + sqrt(beta[t]) * randn_like(x)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain NumPy and scikit-learn, so all of it runs in the browser lab. "
          "It uses the course’s trained denoiser from <code>data/</code>.")

NOTEBOOK = [
 ("md", "## 0. Setup: the digits, the trained denoiser and the paper's schedule"),
 ("code", NB("c1")),
 ("md", "## 1. Spoiling a digit\n\nThe closed form puts a digit at any step in one jump."),
 ("code", NB("c2")),
]
NOTEBOOK += your_turn(1, "the closed form",
    "Write the formula that takes a clean digit straight to step t.",
    NB("yt1"), NB("yt1c"), NB("yt1a"))
NOTEBOOK += [
 ("md", "## 2. The denoiser and the paper's sampling loop\n\nThe trained network in NumPy, and Algorithm 2: ten digits made from static, and one of them at six steps on the way."),
 ("code", NB("c3")),
]
NOTEBOOK += your_turn(2, "the model's guess of the finished digit",
    "Turn the closed form around: from a noisy digit and a guess of its noise, the guess of the clean digit.",
    NB("yt2"), NB("yt2c"), NB("yt2a"))
NOTEBOOK += [
 ("md", "## 3. Are the made digits any good?\n\nA small classifier trained on real digits reads 100 made ones."),
 ("code", NB("c4")),
]
NOTEBOOK += your_turn(3, "new, or a copy?",
    "Complete `nearest_distance`, then compare made digits with real digits the model never saw.",
    NB("yt3"), NB("yt3c"), NB("yt3a"))
NOTEBOOK += [
 ("md", "## 4. Edge corner: steps times network"),
 ("code", NB("c5")),
 ("md", "## Try changing this\n\n- In `sample`, leave out the fresh noise (the line that adds `np.sqrt(beta[t]) * rng.normal(...)`). Do the ten digits still differ from run to run?\n- Ask for the same digit 20 times and show them side by side. How much do they vary?\n- In section 1, try a schedule that ends at β = 0.05 instead of 0.02. How quickly does the digit vanish now?"),
]

F = "../lessons/38-diffusion/"
TERMS = [
 dict(id="diffusion-model", name="Diffusion model", also="denoising diffusion model, DDPM", defn="A generator trained to undo a gradual noising of its training data; it makes new samples by starting from pure noise and removing a little of it at each of many steps.",
      phys="The course’s diffusion model draws handwritten digits in 1,000 steps; a separate reader agrees with about 97% of what it draws, and none is a copy of a training digit.", first=(F + "#why", "Lesson 38 · 1 Making a picture by removing noise"), rel=["forward-process", "denoiser", "noise-schedule"]),
 dict(id="forward-process", name="Forward process", also="noising process, diffusion process", defn="The fixed process that mixes a little noise into the data at each step until only noise is left; it has a closed form, so any step can be reached in one jump.",
      phys="After 500 of the paper’s 1,000 steps, 28% of a picture is left, mixed with noise.", first=(F + "#forward", "Lesson 38 · 2 Spoiling a picture"), rel=["diffusion-model", "noise-schedule"]),
 dict(id="noise-schedule", name="Noise schedule", also="beta schedule, variance schedule", defn="The list of how much noise is added at each step of a diffusion model’s forward process.",
      phys="DDPM’s schedule grows evenly from 0.0001 at the first step to 0.02 at step 1,000.", first=(F + "#forward", "Lesson 38 · 2 Spoiling a picture"), rel=["forward-process"]),
 dict(id="denoiser", name="Denoiser", also="noise predictor, epsilon network", defn="The network in a diffusion model that is given a noisy sample and its step and predicts the noise in it.",
      phys=f"The course’s denoiser has {R['weights']:,} weights and is also told which digit to make.", first=(F + "#reverse", "Lesson 38 · 3 Learning to remove noise"), rel=["diffusion-model"]),
]
