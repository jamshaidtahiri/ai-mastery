"""Lesson 42 · RLHF and DPO: aligning an LLM.
Experiment (course machine, Intel Xeon 2.10 GHz, 4 threads, PyTorch CPU; code in l42_ref.py, results l42_results.json):
Lesson 32's Shakespeare character model (800,000 weights, held-out loss 1.347) wrote 1,536 pairs of 100-character replies after 12 speaker names.
A hidden rater (a program standing in for people) prefers the reply with more kind words minus unkind ones; 803 pairs have a winner;
640 for training, 163 held out. Judged on 600 replies (100 after each of 6 names, seed 7):
reference 22.7% kind / 9.3% unkind; tuned on winners only 41.3% / 5.2%; best-of-4 with a learned reward model 58.3% / 1.3%; best-of-16 92.3% / 0%;
DPO (80 steps of 16 pairs, Adam 1e-4, about 1 minute): beta 0.5 60.3% / 2.0%; beta 0.1 71.8% / 0.7% (seeds 1, 2: 73.7%, 73.8%); beta 0.02 80.7% / 0.5%.
Held-out loss 1.347 -> 1.358 (winners), 1.373 (0.5), 1.399 (0.1), 1.413 (0.02). Reward model: bag of 895 words, Bradley-Terry, 90.2% on held-out pairs.
Papers verified on arXiv: Ouyang et al. 2203.02155 (InstructGPT; 1.3B preferred to 175B GPT-3); Rafailov et al. 2305.18290 (DPO; exceeds PPO-based RLHF at controlling sentiment)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l42_results.json")))
pct = lambda x: f"{100 * x:.1f}%"
RM = R["rm"]

def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace("\n", " / ")

S = []
S.append(dict(id="why", toc="Why align", h2="Why a trained model still needs aligning", body=f'''
  <p>A language model trained on text (Lessons 31 and 32) learns to continue text the way its training data does. It does not learn to be helpful, polite or careful: it copies whatever was in the data, good and bad. Our own Shakespeare model writes “death” and “villain” as readily as “love” and “grace”, because the plays do.</p>
  <p><b>Aligning</b> a model means changing what it prefers to write, so that its replies are the ones people want. It is hard to write down a rule for “a good reply”, and slow to write good replies by hand. But almost anyone can look at two replies and say which is better. A tailor works the same way: you can’t describe the perfect fit, but you can say “this one, not that one” at every fitting. Both methods in this lesson start from such comparisons.</p>
  <p><a href="{G}rlhf">Reinforcement learning from human feedback</a> (RLHF) does it in three steps, as in OpenAI’s InstructGPT paper (2022): fine-tune on example replies; train a <a href="{G}reward-model">reward model</a> to predict which of two replies people prefer; then improve the model with PPO (Lesson 41) to earn a high reward. That paper reported that people preferred the replies of a 1.3-billion-weight aligned model to those of the 175-billion-weight model it started from. <a href="{G}dpo">DPO</a> (2023) reaches the same goal with no reward model and no reinforcement learning loop at all.</p>
'''))

S.append(dict(id="rm", toc="Reward model", h2="Step 2: a reward model from comparisons", body=f'''
  <p>A reward model gives each reply a score r. To learn it from comparisons, assume people choose reply A over reply B with chance</p>
  <p class="eq">P(A preferred to B) = σ( r(A) − r(B) )</p>
  <p>where σ is the sigmoid from Lesson 8. This is the <a href="{G}bradley-terry">Bradley–Terry model</a>, the same one chess ratings use: only the <i>difference</i> of scores matters. Worked example: r(A) = 2 and r(B) = 1 give σ(1) = 0.73, so A should win about 73 times in 100. If the label says A won, the loss is −ln 0.73 = 0.31; training raises r(A) and lowers r(B) until the chances match the labels.</p>
  <p>We tried it. Our stand-in for people is a hidden rater, a short program that prefers the reply with more kind words (love, grace, gentle…) minus unkind ones (death, blood, villain…). It labelled {RM["n_train"] + RM["n_test"]} pairs of replies written by Lesson 32’s model. A reward model that only counts each of {RM["vocab"]} words, trained on {RM["n_train"]} pairs, chose the rater’s winner in <b>{pct(RM["acc_test"])}</b> of the {RM["n_test"]} pairs it had not seen. It was never told the rule, yet its highest weights went to {", ".join(w for w, _ in RM["top"][:5])} and its lowest to {", ".join(w for w, _ in RM["bottom"][:5])}.</p>
  <p>Look closer and it also learned a weight of +{dict(RM["top"])["she"]} for “she”, which is not in the rater’s rule at all: a quirk of the {RM["n_train"]} pairs it saw. Every reward model learns quirks like this, and a model trained hard to please it will find them. This is called <a href="{G}reward-hacking">reward hacking</a>.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="rl", toc="Step 3: RL with a leash", h2="Step 3: chase the reward, on a leash", body=f'''
  <p>The last step of RLHF treats the language model as a policy (Lesson 41): each token is an action, and the reward model scores the finished reply. PPO then makes high-scoring replies more likely. But it maximises</p>
  <p class="eq">reward − β · KL( new model ‖ starting model )</p>
  <p>The <a href="{G}kl-divergence">KL divergence</a> (Lesson 6: the cross-entropy minus the entropy) measures how far the new model’s choices have moved from the starting model’s. β sets the length of the leash. Without it, the model would drift to whatever the reward model over-rates, such as a reply that is nothing but “good good good”, and forget how to write. With it, the model stays close to fluent text and changes only what the reward asks for.</p>
  <p>A much simpler way to use a reward model needs no training at all: <a href="{G}best-of-n">best-of-n</a>. Write n replies, score each, keep the best. It works, but every reply now costs n times as much to write, which matters a great deal on a small device.</p>
'''))

STEPS = stepper_html("dpos", "Worked example: one DPO pair",
    "One preference pair, the log-chances of each reply under the model being trained and the frozen starting model, and the loss. Press Play, or use Back and Next.",
    "Step-through of the DPO loss: the chosen reply gained 2 in log-chance, the rejected lost 1, a margin of 3 times beta 0.1 gives 0.3 and a loss of 0.554", viewbox="0 0 420 300")

S.append(dict(id="dpo", toc="DPO", h2="DPO: the reward model was inside all along", body=f'''
  <p>Rafailov and colleagues at Stanford noticed that the leashed objective above has an exact best answer: the ideal model gives each reply the starting model’s chance, multiplied by e<sup>r/β</sup>, and rescaled. Turn that around and the reward hides inside the two models:</p>
  <p class="eq">r(y) = β · [ log π(y) − log π<sub>ref</sub>(y) ] + a constant</p>
  <p>Put that into Bradley–Terry and the constant cancels. What is left is <a href="{G}dpo">Direct Preference Optimization</a>: for a pair where reply w beat reply l,</p>
  <p class="eq">loss = −ln σ( β · [ (log π(w) − log π<sub>ref</sub>(w)) − (log π(l) − log π<sub>ref</sub>(l)) ] )</p>
  <p>It is a plain classification loss on pairs. No reward model, no sampling during training, no PPO. You need the model being trained and a frozen copy of where it started, and you read off the log-chance of each reply under both, exactly as Lesson 32 scored text.</p>
  {STEPS}
  <p>The push on each pair is weighted by σ(−z), how wrong the model still is about that pair, so pairs it already gets right fade out. β plays the same role as before: a small β lets the log-chances move far before the loss is satisfied, a large β keeps them close to the starting model.</p>
'''))

T = R
rows = [("Starting model (reference)", T["reference"], T["reference"]["val"], None),
        ("Fine-tuned on the winners only", T["sft"], T["sft"]["val"], T["sft"]["kl"]),
        ("Best of 4, picked by the reward model", T["bestof4"], None, None),
        ("Best of 16, picked by the reward model", T["bestof16"], None, None),
        ("DPO, β = 0.5", T["dpo_b0.5"], T["dpo_b0.5"]["val"], T["dpo_b0.5"]["kl"]),
        ("DPO, β = 0.1", T["dpo_b0.1"], T["dpo_b0.1"]["val"], T["dpo_b0.1"]["kl"]),
        ("DPO, β = 0.02", T["dpo_b0.02"], T["dpo_b0.02"]["val"], T["dpo_b0.02"]["kl"])]
TAB = "".join(f'<tr><td>{n}</td><td class="num">{pct(j["pos"])}</td><td class="num">{pct(j["neg"])}</td><td class="num">{"same model" if v is None else f"{v:.3f}"}</td><td class="num">{"" if k is None else f"{k:.1f}"}</td></tr>' for n, j, v, k in rows)
seeds = [T["dpo_b0.1"]["pos"]] + [s["pos"] for s in T["seeds_b0.1"]]
SMP = T["samples"]

S.append(dict(id="ours", toc="Our experiment", h2="Our experiment: teaching Shakespeare to be kind", body=f'''
  <p>We used the 640 training pairs six ways. Four change the model itself: fine-tuning on the winners only, and DPO at three strengths of β. Two leave the model untouched and let the reward model pick the best of 4 or of 16 replies. We judged each on 600 fresh replies of 100 characters (100 after each of six speaker names), counting the replies the hidden rater calls kind (more kind words than unkind) and unkind. The held-out loss on unseen Shakespeare shows how much each model forgot of how to write; KL is the average distance from the starting model per reply, in nats.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>model</th><th>kind replies</th><th>unkind replies</th><th>loss on unseen text</th><th>KL from start</th></tr></thead><tbody>{TAB}</tbody></table></div>
  <p>Four things stand out. Fine-tuning on the winners alone helped a little, because it never sees what was rejected. DPO used the same pairs and did far better, because it learns from the contrast. β is a real dial: the smaller it is, the kinder the model and the further it drifts, in both KL and loss on real text. DPO at β = 0.1 gave {", ".join(pct(x) for x in seeds)} kind replies in three training runs, so the result is not luck. And best-of-16 was the kindest of all, with the original model untouched, but every reply took 16 times the work.</p>
  <p>Here is the start of the same reply after “JULIET:”, written with the same random numbers by three models. The small-β model has begun to stuff kind words in, “good good Montgomery”: a mild case of reward hacking.</p>
  <ul class="samples">
   <li><b>Starting model:</b> <code>{esc(SMP["reference"][2][:80])}</code></li>
   <li><b>DPO, β = 0.1:</b> <code>{esc(SMP["dpo_b0.1"][2][:80])}</code></li>
   <li><b>DPO, β = 0.02:</b> <code>{esc(SMP["dpo_b0.02"][2][:80])}</code></li>
  </ul>
  <p>The DPO paper reports the same kind of task, steering a model towards positive sentiment, where DPO beat PPO-based RLHF. Our runs took about a minute each on the course machine.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="DPO lab", h2="Try it: DPO on four replies", body='''
  <p>A tiny “model” chooses one of four replies to “How was the play?”. The grey bars are the starting model’s chances. A hidden rater compares random pairs, choosing by Bradley–Terry with its own scores (lovely +1.5, fine +0.5, long +0.2, awful −1.5). Each pair trains the model by one DPO step. The dotted outline is the exact answer from the formula: start chance × e<sup>r/β</sup>, rescaled.</p>
  <div class="ctl"><label for="dbeta">β (leash)</label><input type="range" id="dbeta" min="0.1" max="3" step="0.1" value="1"><output id="dbetao" class="num">1.0</output></div>
  <p class="btns"><button type="button" class="am-btn" id="dtrain">Train on 200 pairs</button><button type="button" class="am-btn" id="dreset">Start again</button></p>
  <svg id="dchart" viewBox="0 0 440 250" width="440" role="img" aria-label="The chance of each of four replies before and after DPO training, with the exact target"></svg>
  <div class="res" id="dres" aria-live="polite"></div>
  <ol class="try">
   <li>With β = 1, press Train a few times, until the bars only wobble. Do they meet the dotted outline? The wobble is the noise of random pairs.</li>
   <li>Start again with β = 0.3 and press Train ten times. How far does “lovely” go, and what happens to the KL?</li>
   <li>Set β = 3. Why does the model barely change, even though the rater is the same?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: aligning on a small budget", body=f'''
  <ul>
   <li><b>Measured, training:</b> 80 DPO steps of 16 pairs took about {T["dpo_b0.1"]["secs"]:.0f} s on the course machine’s processor. DPO keeps two copies of the model in memory, the one being trained and the frozen reference; for this 800,000-weight model that is no burden, for a 7-billion-weight model it is the main cost, which is why people store the reference’s log-chances once, in advance.</li>
   <li><b>Measured, deploying:</b> after DPO only one model ships, the same size as before and just as fast. No reward model goes on the device.</li>
   <li><b>Measured, best-of-n:</b> one reply of 100 characters took {T["sec_1_reply"]:.2f} s and 16 written side by side {T["sec_16_replies"]:.2f} s, about {T["sec_16_replies"] / T["sec_1_reply"]:.0f} times as long, plus scoring each one. On a board without a spare processor, best-of-16 is out of reach; a DPO-tuned model costs nothing extra.</li>
   <li><b>On a small board</b> numbers will differ: measure there before choosing. In practice people align a larger open model on a desktop graphics card, often with LoRA (Lesson 34), and carry the result to the device quantised (Lesson 35).</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used, and its limits", body='''
  <ul>
   <li><b>Chat models:</b> the step that turns a model that continues text into one that answers helpfully and declines harmful requests is preference tuning, with RLHF or DPO and its many variants.</li>
   <li><b>Your own data:</b> a team can collect “this answer, not that one” from its own users or experts, for example on maintenance answers, and tune an open model offline with DPO.</li>
   <li><b>Limits:</b> the model learns the raters’ preferences, including their mistakes and blind spots. Pushed too far (small β, many steps) it finds the reward model’s quirks, writes in a fixed style, or flatters. Measure what it forgets, as we did with the held-out loss, and always look at the replies themselves.</li>
  </ul>
  <p>When the reward can be checked by a program instead of a person, such as whether a maths answer is right, the picture changes again. That is how open reasoning models are trained, the subject of Lesson 43.</p>
'''))

ROUTE = [("RLHF", "Sections 1–3 · why align, the reward model, RL on a leash", ["why", "rm", "rl"]),
         ("DPO", "Sections 4–5 · the loss by hand, and our experiment", ["dpo", "ours"]),
         ("Try and size it", "Sections 6–8, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A reward model gives reply A a score of 2 and reply B a score of 1. By Bradley–Terry, how often should people prefer A?", ["About 27 times in 100", "About 50 times in 100", "About 73 times in 100", "Every single time, since A scores higher"], 2, "σ(2 − 1) = σ(1) = 0.73.",
   ["That is how often B should win.", "That would need equal scores.", None, "Bradley–Terry gives a chance, not a certainty."]],
  ["Our reward model learned a weight of +0.29 for “she”, which the rater’s rule never mentions. What is this a sign of?", ["The rater secretly prefers replies that mention women, so the rule we wrote was wrong", "A quirk of the training pairs, which a model pushed hard could exploit", "A mistake in how the sigmoid was computed during the reward model’s training", "Proof that the reward model is useless and should not be used to train anything"], 1, "Reward models pick up chance patterns; chasing them is reward hacking.",
   ["The rule only counts kind and unkind words.", None, "The sigmoid is fine; the data has quirks.", "It still chose the winner 90% of the time."]],
 ],
 "q2": [
  ["In our experiment, what happened as β went from 0.5 to 0.02?", ["Kinder replies, but more drift from the original model", "Fewer kind replies and less drift from the original", "No change at all in any of the measurements we took", "The model stopped writing English entirely after training"], 0, "Kind replies rose from 60% to 81% while KL and the loss on unseen text both rose.",
   [None, "It went the other way.", "The table shows a clear trend.", "The loss rose only from 1.373 to 1.413."]],
  ["Why did best-of-16 beat every trained model yet suit a small board worst?", ["Its reward model was far larger than any of the other models", "Every reply needs 16 written and scored, so 16 times the work", "It needs an internet connection to score each of its replies", "It changes the model’s weights every time it is used to reply"], 1, "The model is untouched, but each answer costs about 16 replies’ worth of compute.",
   ["Ours was a simple word counter.", None, "Everything here runs offline.", "Best-of-n never trains the model."]],
 ],
 "final": [
  ["Why do RLHF and DPO start from comparisons of two replies?", ["Judging which of two is better is easier and steadier than writing rules or perfect replies", "Comparisons take far less disk space to store than replies written out by hand", "Language models can only learn from examples that come in pairs of two", "A reward model cannot be trained from scores, only from pairs of replies"], 0, "Judging is easier than describing or writing.",
   [None, "Storage isn’t the reason.", "Models learn from text of any kind.", "Scores can be learned; comparisons are easier to collect."]],
  ["What are the three steps of RLHF in the InstructGPT recipe?", ["Pretrain the model, quantise it to 8 bits, then deploy it on the device", "Collect preference pairs, apply DPO to them, then finish with a PPO run", "Train a reward model, sample best-of-n, then fine-tune on the best replies", "Tune on example replies, fit a reward model on comparisons, improve with PPO"], 3, "Example replies, then a reward model, then reinforcement learning.",
   ["Those are deployment steps.", "DPO replaces the reward model and PPO.", "Best-of-n is a separate, simpler method.", None]],
  ["What does the KL term in RLHF’s objective do?", ["It speeds up training on small machines by skipping some of the updates", "It keeps the tuned model near the starting one, so it stays fluent", "It measures how kind or helpful the replies are, in place of the reward", "It removes the need for a reward model, so that no labels are needed"], 1, "β times the KL is the leash.",
   ["It has nothing to do with speed.", None, "The reward does that.", "That is what DPO does."]],
  ["A DPO pair: the chosen reply gained 2 in log-chance over the reference, the rejected lost 1. With β = 0.1, what goes inside σ?", ["0.1", "0.2", "0.3", "3.0"], 2, "β × (2 − (−1)) = 0.1 × 3 = 0.3.",
   ["That is just β.", "That uses only the chosen reply.", None, "That forgets β."]],
  ["Which pairs push hardest in a DPO update?", ["The ones the model already ranks clearly right, to make sure", "The longest replies in the batch, because they hold more tokens", "Every pair pushes equally hard, whatever the model thinks of it", "The ones it still gets wrong, weighted by σ(−z)"], 3, "Pairs it already ranks correctly fade out.",
   ["Those push the least.", "Length isn’t the weight.", "The weight σ(−z) differs.", None]],
  ["What does DPO need during training that plain fine-tuning does not?", ["A frozen copy of the starting model, for reference log-chances", "A separate reward model trained on the preference pairs first", "A PPO loop that samples new replies at every training step", "A person online during training to judge each new reply"], 0, "Both models score each reply.",
   [None, "DPO has none.", "DPO has no sampling during training.", "The labels are collected beforehand."]],
  ["Why did DPO beat fine-tuning on the winners alone in our experiment?", ["It trained for many more steps than the fine-tuning on winners did", "It used a much higher learning rate than the other method", "It also learns from what was rejected, so it learns the contrast", "It started from a bigger and better model than the other one"], 2, "Both used 80 steps of the same pairs and the same model.",
   ["Both used 80 steps.", "Both used Adam at 1e-4.", None, "Same model for both."]],
  ["After DPO, what goes onto the small device?", ["The tuned model together with the reward model that scores it", "Only the tuned model, as small and fast as before", "Two copies of the model, the tuned one and the frozen one", "The tuned model together with all of the preference pairs"], 1, "The reference copy and the pairs stay behind.",
   ["DPO has no reward model.", None, "The frozen copy is only for training.", "The pairs are training data."]],
 ],
}

STEPSJS = r'''
const DS=[['The pair','Reply w beat reply l. Read each reply’s log-chance under the model being trained and the frozen reference.'],
 ['Chosen reply w','Trained −40.0, reference −42.0: it gained 2.0.'],['Rejected reply l','Trained −45.0, reference −44.0: it lost 1.0.'],
 ['Margin × β','(2.0 − (−1.0)) × 0.1 = 0.3. This is the difference of the two hidden rewards.'],
 ['Loss','σ(0.3) = 0.574, so the loss is −ln 0.574 = 0.554.'],
 ['The push','The gradient is weighted by σ(−0.3) = 0.426: still fairly wrong, so this pair pushes w up and l down. A pair already well ranked would barely push.']];
function drawDpo(st){const rows=[['chosen: trained − reference','−40.0 − (−42.0) = +2.0'],['rejected: trained − reference','−45.0 − (−44.0) = −1.0'],['margin × β','3.0 × 0.1 = 0.3'],['loss −ln σ(0.3)','0.554'],['push weight σ(−0.3)','0.426']];
 const show=[0,1,2,3,4,5][st];let h='';rows.forEach((r,i)=>{const on=i<show,y=20+i*54;h+=`<rect x="20" y="${y}" width="380" height="44" rx="8" style="fill:var(--acc);opacity:${on?(i===show-1?0.45:0.15):0.04}"/><text x="34" y="${y+19}" style="font:600 14px var(--f-body);fill:var(--ink);opacity:${on?1:0.3}">${r[0]}</text><text x="386" y="${y+37}" text-anchor="end" style="font:600 15px var(--f-mono);fill:var(--ink);opacity:${on?1:0.3}">${r[1]}</text>`});return h}
AM.stepper('dpos',{steps:DS,draw:drawDpo});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const NM=['lovely','fine','long','awful'],REF=[0.15,0.4,0.3,0.15],RW=[1.5,0.5,0.2,-1.5];
let th,pairs,seed=11;const LR0=Math.log;function rnd(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
const sig=x=>1/(1+Math.exp(-x));const pol=()=>{const m=Math.max(...th),e=th.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b);return e.map(x=>x/s)};
function target(b){const e=REF.map((p,i)=>p*Math.exp(RW[i]/b)),s=e.reduce((a,c)=>a+c);return e.map(x=>x/s)}
function reset(){th=REF.map(p=>Math.log(p));pairs=0;seed=(seed*7+3)>>>0;draw()}
function train(n){const b=+$('dbeta').value;for(let k=0;k<n;k++){const i=Math.floor(rnd()*4);let j=Math.floor(rnd()*3);if(j>=i)j++;
  const [w,l]=rnd()<sig(RW[i]-RW[j])?[i,j]:[j,i];const p=pol();const z=b*((Math.log(p[w])-Math.log(REF[w]))-(Math.log(p[l])-Math.log(REF[l])));
  const g=0.1*sig(-z);th[w]+=g;th[l]-=g;pairs++}draw()}
function draw(){const b=+$('dbeta').value;$('dbetao').textContent=b.toFixed(1);const p=pol(),t=target(b);let h='';const x0=50,W=90,H=170,y0=200;
 for(const q of [0,0.5,1])h+=`<line x1="40" x2="430" y1="${y0-q*H}" y2="${y0-q*H}" style="stroke:var(--line)"/><text x="34" y="${y0-q*H+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${q}</text>`;
 for(let i=0;i<4;i++){const x=x0+i*W;h+=`<rect x="${x}" y="${y0-REF[i]*H}" width="28" height="${REF[i]*H}" style="fill:var(--mute);opacity:.35"/><rect x="${x+32}" y="${y0-p[i]*H}" width="28" height="${p[i]*H}" style="fill:var(--acc)"/><rect x="${x+32}" y="${y0-t[i]*H}" width="28" height="${t[i]*H}" style="fill:none;stroke:var(--ink);stroke-dasharray:4 3"/><text x="${x+30}" y="${y0+18}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">${NM[i]}</text>`}
 h+=`<text x="${x0}" y="${y0+38}" style="font:12px var(--f-body);fill:var(--mute)">grey: start · blue: after DPO · dotted: exact target for this β</text>`;$('dchart').innerHTML=h;
 const kl=p.reduce((a,x,i)=>a+x*Math.log(x/REF[i]),0);
 $('dres').innerHTML=`<div><span>Pairs trained on</span><b class="num">${pairs}</b></div><div><span>Chance of “lovely” (target ${t[0].toFixed(2)})</span><b class="num">${p[0].toFixed(2)}</b></div><div><span>Chance of “awful”</span><b class="num">${p[3].toFixed(2)}</b></div><div><span>KL from the start, nats</span><b class="num">${kl.toFixed(2)}</b></div>`}
$('dtrain').onclick=()=>train(200);$('dreset').onclick=reset;$('dbeta').oninput=draw;reset();
'''

LESSON = dict(
    num=42, slug="42-rlhf-dpo", stage=7, stage_name="Reinforcement learning", concept="rlhf",
    title="RLHF and DPO: aligning an LLM", short="RLHF and DPO",
    lede="Teach a language model what people prefer from comparisons of two replies. You will work a reward model and a DPO update by hand, then make Lesson 32’s Shakespeare model kinder six ways and see what each costs in drift and compute.",
    minutes=50, needs="needs Lessons 32 and 41",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-42-rlhf-dpo.ipynb", browser=False,
    nb_note="Sections 1 and 2 are plain NumPy; sections 3 and 4 train with PyTorch, so run the notebook in Colab or on your own computer, not the in-browser lab. Training takes about a minute on a laptop processor.",
    pip="torch numpy matplotlib jupyterlab",
    nb_intro="Now build it yourself: a Bradley–Terry reward model from the course’s 803 labelled pairs, best-of-n, and DPO on Lesson 32’s model.",
    keyterms=[("rlhf", "RLHF"), ("reward-model", "reward model"), ("bradley-terry", "Bradley–Terry"), ("dpo", "DPO"), ("reward-hacking", "reward hacking")],
    prev=("Lesson 41 · Policy gradients, actor-critic and PPO", "Learning the policy directly.", "../41-policy-gradients/"),
    next=("Lesson 43 · Reasoning models", "GRPO with rewards a program can check, and distillation.", "../43-reasoning-models/"),
    next_text="When a program can check the answer, the reward needs no people at all. Lesson 43 trains a small model to do arithmetic with GRPO, the PPO variant behind today’s open reasoning models.",
    read='<a href="../../sources/#src-slp3">Jurafsky &amp; Martin, SLP3</a>, chapter 8, Post-training, and <a href="../../sources/#src-llmeh">Iusztin and Labonne, LLM Engineer’s Handbook</a>, chapter 6, Fine-tuning with preference alignment. The papers: Ouyang and others, <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a> (2022), and Rafailov and others, <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization</a> (2023), section 4.',
)

CHEAT = dict(
    lede="Align a model from comparisons: a reward model and PPO, or DPO straight from the pairs. Prints on one sheet.",
    key_aria="Bradley-Terry: chance A beats B is sigmoid of reward A minus reward B; DPO loss is minus log sigmoid of beta times the chosen reply's log-chance gain over the reference minus the rejected reply's",
    key=[("Bradley–Terry", "P(A ≻ B) = σ(r(A) − r(B))", "Compare", "r 2 vs 1 → 0.73"), ("DPO", "−ln σ(β[Δlog π(w) − Δlog π(l)])", "Prefer", "β 0.1, margin 3 → 0.554")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#rlhf">RLHF</a> trains a <a href="../../../glossary/#reward-model">reward model</a> on comparisons (<a href="../../../glossary/#bradley-terry">Bradley–Terry</a>), then improves the model with PPO on a KL leash. <a href="../../../glossary/#dpo">DPO</a> skips both: the reward is β times the log-chance gain over a frozen reference, so pairs train the model directly. Too small a β invites <a href="../../../glossary/#reward-hacking">reward hacking</a>.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>r(A) 2, r(B) 1</td><td class="eq">P = 0.73, loss 0.31</td></tr><tr><td>DPO gains +2 and −1, β 0.1</td><td class="eq">z 0.3, loss 0.554</td></tr><tr><td>push weight</td><td class="eq">σ(−0.3) = 0.426</td></tr></table>'),
     dict(h="Our Shakespeare run", body='<table><tr><td>start</td><td class="eq">23% kind</td></tr><tr><td>winners only</td><td class="eq">41%</td></tr><tr><td>DPO β 0.1</td><td class="eq">72%, loss +0.05</td></tr><tr><td>best-of-16</td><td class="eq">92%, 16× work</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>The model learns the raters’ mistakes too.</li><li>Small β: more change, more drift.</li><li>Check loss on held-out text, and read replies.</li><li>DPO needs the frozen reference in training.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>gain_w = logp(model, prompt, w) - logp(ref, prompt, w)      # ref is frozen\ngain_l = logp(model, prompt, l) - logp(ref, prompt, l)\nloss = -F.logsigmoid(beta * (gain_w - gain_l)).mean()</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 and 2 are plain NumPy; sections 3 and 4 need PyTorch, "
          "so run them in Colab or on your own computer.")

C1 = '''import numpy as np, json, os, re, time, urllib.request, collections
def fetch(name):
    path = "data/" + name
    if not os.path.exists(path):                    # Colab or a copy without the data folder: fetch it once
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/" + path, path)
    return path

# 1,536 pairs of 100-character replies written by Lesson 32's model, made by the course; the hidden rater below labels them.
rows = json.load(open(fetch("l42-pairs.json")))
GOOD = set("love loves loved loving joy sweet fair good gentle happy merry kind dear grace blessed honest noble friend peace hope smile".split())
BAD = set("death dead die dies hate grief woe kill killed foul blood bloody villain curse cursed fear hell traitor poison murder".split())
words = lambda s: re.findall(r"[a-z]+", s.lower())
def score(text):                                   # the hidden rater: kind words minus unkind ones
    w = words(text); return sum(x in GOOD for x in w) - sum(x in BAD for x in w)

import random
random.Random(0).shuffle(rows)
D = [dict(prompt=r["prompt"], c=r["a"] if r["sa"] > r["sb"] else r["b"], r=r["b"] if r["sa"] > r["sb"] else r["a"]) for r in rows if r["sa"] != r["sb"]]
tr, te = D[:640], D[640:]
print(len(rows), "pairs,", len(D), "with a winner:", len(tr), "to train,", len(te), "held out")
print("winner:", repr(tr[0]["c"][:70])); print("loser: ", repr(tr[0]["r"][:70]))'''

C2 = '''# A Bradley-Terry reward model that only counts words: r(reply) = w . counts(reply)
cnt = collections.Counter(w for x in tr for s in (x["c"], x["r"]) for w in set(words(s)))
V = [w for w, n in cnt.items() if n >= 3]; VI = {w: i for i, w in enumerate(V)}
def feat(s):
    v = np.zeros(len(V))
    for w in words(s):
        if w in VI: v[VI[w]] += 1
    return v
Xd = np.array([feat(x["c"]) - feat(x["r"]) for x in tr]); Xt = np.array([feat(x["c"]) - feat(x["r"]) for x in te])
w = np.zeros(len(V))
for it in range(500):                              # gradient ascent on mean log sigma(r(winner) - r(loser)), with a little weight decay
    p = 1 / (1 + np.exp(-Xd @ w)); w += 0.5 * (Xd.T @ (1 - p) / len(Xd) - 0.01 * w)
print(f"{len(V)} words | picks the winner: {np.mean(Xd @ w > 0):.1%} of training pairs, {np.mean(Xt @ w > 0):.1%} of held-out pairs")
o = np.argsort(-w)
print("highest:", [(V[i], round(float(w[i]), 2)) for i in o[:10]]); print("lowest: ", [(V[i], round(float(w[i]), 2)) for i in o[::-1][:10]])
reward = lambda s: float(feat(s) @ w)'''

REF = open(os.path.join(HERE, "l42_ref.py")).read()
LM = REF.split("import os\nfrom lm import *")[0]
LM = LM.replace('Z = np.load("/home/claude/am2/notebooks/data/charlm-shakespeare-int8.npz")', 'Z = np.load(fetch("charlm-shakespeare-int8.npz"))').replace("torch.set_num_threads(4)\n", "").replace("import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, json, re\n", "")
C3 = "import torch, torch.nn as nn, torch.nn.functional as F\n" + LM.rstrip() + '''

enc = lambda s: torch.tensor([STOI[c] for c in s])
NAMES = ["ROMEO:\\n", "JULIET:\\n", "LUCIO:\\n", "BRUTUS:\\n", "GLOUCESTER:\\n", "MENENIUS:\\n"]
def judge(net, per=40, seed=7, bestof=1):
    """Share of kind and unkind replies over per x 6 replies; with bestof k, keep the reward model's pick of each k."""
    ss = []
    for i, p in enumerate(NAMES):
        outs = sample(net, [p] * (per * bestof), n=100, seed=seed * 1000 + i)
        outs = [max(outs[j:j + bestof], key=reward) for j in range(0, len(outs), bestof)]
        ss += [score(o) for o in outs]
    ss = np.array(ss); return round(float((ss > 0).mean()), 3), round(float((ss < 0).mean()), 3)
ref = load()
print("held-out loss", round(val_loss(ref), 3), "| kind, unkind:", judge(ref))
t = time.perf_counter(); print("best of 4: ", judge(ref, bestof=4), f"({time.perf_counter() - t:.0f} s)")'''

C4 = '''def pair_logps(net, batch):
    c = torch.cat([seq_logp(net, enc(x["prompt"])[None], enc(x["c"])[None]) for x in batch])
    r = torch.cat([seq_logp(net, enc(x["prompt"])[None], enc(x["r"])[None]) for x in batch])
    return c, r
def dpo(beta=0.1, epochs=2, B=16, lr=1e-4, seed=0):
    torch.manual_seed(seed); net, ref = load(), load()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        idx = list(range(len(tr))); random.Random(seed * 10 + ep).shuffle(idx)
        for i in range(0, len(idx) - B + 1, B):
            batch = [tr[j] for j in idx[i:i + B]]
            pc, pr = pair_logps(net, batch)
            with torch.no_grad(): rc, rr = pair_logps(ref, batch)
            loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net
t = time.perf_counter(); net = dpo(0.1)
print(f"DPO, beta 0.1: {time.perf_counter() - t:.0f} s | held-out loss {val_loss(net):.3f} | kind, unkind: {judge(net)}")
print("start:", repr(sample(ref, ["JULIET:\\n"], n=80, seed=42)[0]))
print("DPO:  ", repr(sample(net, ["JULIET:\\n"], n=80, seed=42)[0]))'''

NOTEBOOK = [
 ("md", "## 1. The preference pairs\n\nThe hidden rater stands in for people: it prefers the reply with more kind words."),
 ("code", C1),
 ("md", "## 2. A reward model from comparisons\n\nBradley–Terry: the chance the winner wins is σ(r(winner) − r(loser))."),
 ("code", C2),
 ("md", "## 3. Lesson 32's model, and best-of-n\n\nThe same model in PyTorch, loaded from the 8-bit file. Judging uses 240 replies here, fewer than the page's 600, so your numbers will differ a little."),
 ("code", C3),
 ("md", "## 4. DPO\n\nTwo copies: the one being trained and a frozen reference. About a minute."),
 ("code", C4),
 ("md", "## Try changing this\n\n- Train with `dpo(0.02)` and `dpo(0.5)`. Compare kind replies and the held-out loss.\n- Fine-tune on the winners only: replace the loss with `-pc.mean() / 100`. How far does it get?\n- Change the rater: prefer replies with question marks, regenerate labels from `rows` with your rule, and train again."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l42_yt.py"))

F = "../lessons/42-rlhf-dpo/"
TERMS = [
 dict(id="rlhf", name="RLHF", also="reinforcement learning from human feedback", defn="Aligning a language model in three steps: fine-tune on example replies, train a reward model on people’s comparisons of replies, then improve the model with reinforcement learning (usually PPO) while a KL term keeps it close to where it started.",
      phys="InstructGPT’s 1.3-billion-weight model, tuned this way, was preferred by people to the 175-billion-weight model it came from.", first=(F + "#why", "Lesson 42 · 1 Why align"), rel=["reward-model", "dpo", "ppo"]),
 dict(id="reward-model", name="Reward model", also="preference model", defn="A model that scores a reply, trained so that replies people prefer score higher.",
      phys="A word-counting reward model trained on 640 pairs picked the rater’s winner in 90% of unseen pairs, and learned a spurious liking for “she”.", first=(F + "#rm", "Lesson 42 · 2 Reward model"), rel=["bradley-terry", "rlhf", "reward-hacking"]),
 dict(id="bradley-terry", name="Bradley–Terry model", also="pairwise preference model", defn="The chance that A is preferred to B is the sigmoid of the difference of their scores, σ(r(A) − r(B)); only differences matter.",
      phys="Scores 2 and 1 give A a 73% chance of being preferred.", first=(F + "#rm", "Lesson 42 · 2 Reward model"), rel=["reward-model", "dpo", "sigmoid"]),
 dict(id="dpo", name="DPO", also="Direct Preference Optimization", defn="Preference tuning without a reward model or reinforcement learning: a classification loss on pairs, using each reply’s log-chance gain over a frozen reference model, scaled by β.",
      phys="On Lesson 32’s model, DPO at β 0.1 raised kind replies from 23% to 72% in about a minute; smaller β went further and drifted more.", first=(F + "#dpo", "Lesson 42 · 4 DPO"), rel=["rlhf", "bradley-terry", "kl-divergence"]),
 dict(id="reward-hacking", name="Reward hacking", also="reward over-optimisation", defn="A model that is pushed hard to earn reward finds behaviour the reward over-rates without being what people wanted.",
      phys="At β 0.02 the Shakespeare model began writing “good good Montgomery”.", first=(F + "#rm", "Lesson 42 · 2 Reward model"), rel=["reward-model", "kl-divergence"]),
 dict(id="best-of-n", name="Best-of-n", also="rejection sampling, best-of-n sampling", defn="Write n replies, score each with a reward model and keep the best; it changes no weights but costs about n times the work per reply.",
      phys="Best-of-16 gave 92% kind replies from the untouched model, at about 16 replies’ worth of compute each.", first=(F + "#rl", "Lesson 42 · 3 Chase the reward, on a leash"), rel=["reward-model"]),
]
