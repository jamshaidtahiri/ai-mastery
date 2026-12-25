"""Lesson 43 · Reasoning models: GRPO and distillation.
Experiment (course machine, Intel Xeon 2.10 GHz, 4 threads, PyTorch CPU; code in l43_ref.py, results l43_results.json):
two-digit multiplication; of the 8,100 problems, 1,000 are held out and never trained on. Tiny transformer, 2 layers, d 64, 103,438 weights.
Direct answers ("23*45=1035"): small model after 3,000 steps 22.7% right on held-out problems (29.0% on 1,000 training problems); an 800,014-weight model after 10,000 steps 46.7% (93.7% on training problems).
With written working ("23*45=115+0920=1035"): the small model after 3,000 steps 100%.
From a start of 400 steps with working (42.5%), 1,000 more steps of 128 answers each:
GRPO (groups of 8, reward 1 only if the final answer is right, KL 0.04 to the start, Adam 3e-4): 61.6%, 65.3%, 63.3% (seeds 0-2), about 85 s;
on-policy distillation from the 100% model (student writes, teacher grades every token by reverse KL): 92.7%, 72 s;
fine-tuning on fully worked answers (labels for every step): 91.3%, 31 s.
One answer, one thread: about 1.5 ms direct (5 tokens), about 4.5 ms with working (14 tokens); 7 repeats each varied 1.4-3.0 and 4.4-7.2 ms.
Papers verified on arXiv: DeepSeekMath 2402.03300 (GRPO, a PPO variant; forgoes the critic; rewards normalised by group mean and standard deviation;
KL added to the loss; 51.7% on MATH); DeepSeek-R1 2501.12948 (pure RL, no human reasoning traces; patterns improve smaller models);
GKD 2306.13649 (student trains on its own sequences with teacher feedback); Qwen3 2505.09388 (0.6B to 235B, Apache 2.0)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
import numpy as np

HERE = os.path.dirname(__file__)
G_ = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l43_results.json")))
pct = lambda x: f"{100 * x:.1f}%"
g_final = [r["hist"][-1][1] for r in R["grpo"]]
g_sig = [np.mean([h[3] for h in r["hist"]]) for r in R["grpo"]]

def chart():
    X = lambda s: 60 + s / 1000 * 340; Y = lambda p: 220 - p * 190
    h = '<svg viewBox="0 0 460 280" width="460" role="img" aria-label="Accuracy on unseen problems over 1,000 training steps from a 42.5% start: GRPO reaches about 63%, on-policy distillation 93%, fine-tuning on worked answers 91%">'
    for p in (0, 0.5, 1):
        h += f'<line x1="60" x2="400" y1="{Y(p)}" y2="{Y(p)}" style="stroke:var(--line);stroke-width:1"/><text x="52" y="{Y(p) + 4}" text-anchor="end" style="font:12px var(--f-mono);fill:var(--mute)">{int(p * 100)}%</text>'
    for s in (0, 500, 1000):
        h += f'<text x="{X(s)}" y="240" text-anchor="middle" style="font:12px var(--f-mono);fill:var(--mute)">{s}</text>'
    h += '<text x="230" y="262" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">training steps (128 answers each)</text>'
    st = R["start"]
    def line(hist, col, op=1):
        pts = [(0, st)] + [(x[0], x[1]) for x in hist]
        return '<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts) + f'" style="fill:none;stroke:{col};stroke-width:2;opacity:{op}"/>'
    for r in R["grpo"]: h += line(r["hist"], "var(--hot)", 0.7)
    h += line(R["distill"]["hist"], "var(--ok)") + line(R["sft_labels"]["hist"], "var(--acc)")
    for x, (n, c) in zip((66, 176, 340), [("GRPO, 3 runs", "var(--hot)"), ("on-policy distillation", "var(--ok)"), ("worked answers", "var(--acc)")]):
        h += f'<rect x="{x}" y="8" width="14" height="4" style="fill:{c}"/><text x="{x + 18}" y="14" style="font:12px var(--f-body);fill:var(--ink)">{n}</text>'
    return h + "</svg>"

S = []
S.append(dict(id="why", toc="Thinking first", h2="Models that write their working first", body=f'''
  <p>A <a href="{G_}reasoning-model">reasoning model</a> writes out its working before it gives an answer, the way a student shows the steps of a long multiplication. Since 2024 the strongest open models of this kind have been trained with reinforcement learning on problems whose answers a program can check: a maths answer is right or wrong, code passes its tests or fails. No person has to judge each reply, so millions of tries are cheap.</p>
  <p>DeepSeek’s R1 paper (2025) reports that reasoning can be encouraged through pure reinforcement learning, without people writing worked solutions, and that behaviours such as checking its own work emerged. The method underneath came from their earlier DeepSeekMath paper (2024): <a href="{G_}grpo">GRPO</a>. This lesson builds both halves on a model small enough to train in a minute: why working helps, GRPO with a checkable reward, and <a href="{G_}on-policy-distillation">on-policy distillation</a>, where a strong model teaches a small one.</p>
'''))

S.append(dict(id="work", toc="Why working helps", h2="Why writing the working helps", body=f'''
  <p>Our task is two-digit multiplication, such as 23 × 45. There are 8,100 such problems; we hid 1,000 of them and never trained on them, so the test is on problems the model has never seen. Two ways to write the answer:</p>
  <ul>
   <li><b>Direct:</b> <code>23*45=1035</code>. The model must produce four digits in one go.</li>
   <li><b>With working:</b> <code>23*45=115+0920=1035</code>, that is 23 × 5 = 115, then 23 × 40 = 920, then the sum. Every step is a small, familiar job.</li>
  </ul>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>model and answer form</th><th>training</th><th>right on unseen problems</th></tr></thead><tbody>
   <tr><td>{R["params_student"]:,} weights, direct</td><td class="num">3,000 steps</td><td class="num">{pct(R["direct_student_3000"])}</td></tr>
   <tr><td>{R["params_big"]:,} weights, direct</td><td class="num">10,000 steps</td><td class="num">{pct(R["direct_teacher_10000"])}</td></tr>
   <tr><td>{R["params_student"]:,} weights, with working</td><td class="num">3,000 steps</td><td class="num">{pct(R["work_student_3000"])}</td></tr>
  </tbody></table></div>
  <p>Answering directly, even the larger model got fewer than half of the new problems right. It had mostly memorised the ones it saw: it got {pct(R["direct_teacher_train"])} of 1,000 training problems right, against {pct(R["direct_teacher_10000"])} of the unseen ones. The small direct model never got that far ({pct(R["direct_student_train"])} of training problems). The two direct models differ in both size and training, 800,014 weights for 10,000 steps against 103,438 for 3,000, and both differences favour the larger one. Writing the working, the small model got every new problem right, because 23 × 5 and adding two numbers are jobs it had practised in every form. That is the reason reasoning models write before answering: the working turns one hard step into several easy ones. The price is length. Our answer grew from 5 tokens to 14, and so did the work of writing it.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("grps", "Worked example: one GRPO group",
    "Eight tries at one problem, the reward of each, and the advantage GRPO gives it. Press Play, or use Back and Next.",
    "Step-through of GRPO advantages: two right answers out of eight, mean 0.25, standard deviation 0.433, so right answers get +1.73 and wrong ones −0.58", viewbox="0 0 420 300")

S.append(dict(id="grpo", toc="GRPO", h2="GRPO: compare each try with its group", body=f'''
  <p>PPO (Lesson 41) needs a critic to say how good a state usually is. For a language model, the critic is a second network as large as the model itself. <a href="{G_}grpo">Group Relative Policy Optimization</a> drops it. For each question, the model writes a group of G answers; a program checks each; and each answer is scored against its own group:</p>
  <p class="eq">advantage = ( reward − group average ) ÷ group standard deviation</p>
  <p>Every token of an answer gets that answer’s advantage, and the update is PPO’s, with a KL term added straight into the loss to keep the model near where it started (Lesson 42’s leash). The group is the baseline: a right answer counts for a lot when most of its group was wrong, and for little when most was right. A class where the teacher marks each essay against the others written on the same day works the same way.</p>
  {STEPS}
  <p>One consequence matters in practice. If all G answers are right, or all are wrong, the spread is zero and the division cannot be done as written. Our code adds a tiny number, 0.0001, to the spread before dividing, so every advantage comes out 0 (other code simply sets them to 0): that question teaches nothing. GRPO learns only from questions the model sometimes gets right.</p>
'''))

f_d, f_s = R["distill"]["hist"][-1][1], R["sft_labels"]["hist"][-1][1]
S.append(dict(id="ours", toc="Our experiment", h2="Our experiment: three ways to improve the same start", body=f'''
  <p>We started from the small model after only 400 steps of training on worked answers, when it got {pct(R["start"])} of the unseen problems right. Then we trained it for 1,000 more steps of 128 answers each, three ways:</p>
  <ul>
   <li><b>GRPO:</b> 16 problems, 8 tries each. The reward is 1 if the final four digits are right, else 0. It is never shown a worked answer.</li>
   <li><b>On-policy distillation:</b> the model writes its own answers and the 100% model from the table above grades every token (next section).</li>
   <li><b>Worked answers:</b> ordinary fine-tuning on the correct working, for comparison. This needs a label for every step.</li>
  </ul>
  {chart()}
  <p>GRPO, with nothing but a right-or-wrong check, lifted the model from {pct(R["start"])} to {", ".join(pct(x) for x in g_final)} in three runs. On average only {100 * np.mean(g_sig):.0f}% of its groups held both right and wrong answers; the rest taught nothing. Distillation reached {pct(f_d)} and the worked answers {pct(f_s)}. The difference is how much each step says: GRPO learns one bit per answer of 14 tokens, the other two learn something at every token. GRPO’s strength is that it needs no worked solutions and no teacher, only a checker, which is why it is used where nobody can supply better answers than the model’s own.</p>
  <p>A checkable reward can still be gamed. Ours looked only at the last four digits, so a model could learn to write any working and a right answer. Real recipes add rewards for the form of the answer, and people still read the working.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="distill", toc="Distillation", h2="On-policy distillation: a teacher grades every token", body=f'''
  <p>Ordinary <a href="{G_}knowledge-distillation">distillation</a> trains a small model to copy a large one’s answers. The catch, pointed out by Agarwal and colleagues at Google in 2023, is that the student is trained on the teacher’s answers but must then continue from its own, and its own early mistakes put it in places it never practised. <b>On-policy</b> distillation fixes this: the student writes the answer, and the teacher says, at every token, which tokens it would have chosen there. The student lowers the gap between its chances and the teacher’s, the KL divergence of Lesson 6, measured from the student’s side:</p>
  <p class="eq">loss at a token = Σ<sub>t</sub> p<sub>student</sub>(t) · ln( p<sub>student</sub>(t) ÷ p<sub>teacher</sub>(t) )</p>
  <p>Worked example. After <code>23*45=115+09</code> the student gives the next digit 3 a chance of 0.6 and 2 a chance of 0.4; the teacher gives 0.1 and 0.9. The loss is 0.6 × ln 6 + 0.4 × ln(0.4 ÷ 0.9) = 1.075 − 0.324 = 0.75 nats, and its gradient moves the student’s chance from 3 towards 2, right at the digit where it went wrong. A driving instructor beside you, correcting each turn as you take it, teaches more than one who only says at the end whether you arrived.</p>
  <p>This is how a large open reasoning model’s skill is passed to small ones: the Qwen3 report describes using its flagship models to build its small models more cheaply, and the DeepSeek-R1 paper says its reasoning patterns improve smaller models.</p>
'''))

S.append(dict(id="lab", toc="Group lab", h2="Try it: when does a group teach anything?", body='''
  <p>Pick how often the model gets a question right and how many tries make a group. The bar chart shows one group of tries and the advantage GRPO gives each; the curve shows, for every success rate, the share of groups that contain both a right and a wrong answer, and so teach something.</p>
  <div class="ctl"><label for="gp">Chance of a right answer</label><input type="range" id="gp" min="0" max="1" step="0.01" value="0.25"><output id="gpo" class="num">0.25</output></div>
  <div class="ctl"><label for="gg">Group size G</label><input type="range" id="gg" min="2" max="16" step="1" value="8"><output id="ggo" class="num">8</output></div>
  <p class="btns"><button type="button" class="am-btn" id="gnew">Draw a new group</button></p>
  <svg id="gbars" viewBox="0 0 440 170" width="440" role="img" aria-label="One group of tries: right or wrong, and the advantage of each"></svg>
  <svg id="gcurve" viewBox="0 0 440 200" width="440" role="img" aria-label="Share of groups with both right and wrong answers, against the chance of a right answer"></svg>
  <div class="res" id="gres" aria-live="polite"></div>
  <ol class="try">
   <li>At a chance of 0.05 and G = 8, how many groups in a hundred teach anything? What does G = 16 do?</li>
   <li>Where on the curve does GRPO learn fastest? Why does learning slow down as the model gets good?</li>
   <li>Draw a few groups with one right answer in eight. How large is that answer’s advantage?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: thinking costs tokens", body=f'''
  <ul>
   <li><b>Measured, answer time:</b> on one processor thread of the course machine, the small model wrote a direct answer in about 1.5 ms and an answer with working in about 4.5 ms, three times as long, for 14 tokens instead of 5 (repeated runs varied by up to half again, more inside a notebook). Large reasoning models write hundreds or thousands of tokens of working, and on a small board that, not the model’s size, is often what limits answer time.</li>
   <li><b>Measured, size:</b> the student that solved every unseen problem has {R["params_student"]:,} weights, smaller than the direct model that managed {pct(R["direct_teacher_10000"])}. Teaching a small model to work step by step beat making it larger and training it longer.</li>
   <li><b>Measured, training:</b> 1,000 GRPO steps took about {np.mean([r["secs"] for r in R["grpo"]]):.0f} s on four threads, distillation {R["distill"]["secs"]:.0f} s. GRPO keeps two copies of the model (the one being trained and the frozen start, for the KL term) and needs no critic; distillation needs the teacher only during training.</li>
   <li><b>On a small board</b> numbers will differ: measure answer time with the length of working your task needs. Distilling into a small model, then quantising it (Lesson 35), is the usual way to carry reasoning to a device.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used", body='''
  <ul>
   <li><b>Maths and code:</b> rewards from answer checks and test suites, as in DeepSeekMath and R1.</li>
   <li><b>Your own checkable tasks:</b> any task where a program can say right or wrong, such as a parser that must produce valid output, a planner whose plan a simulator can test, or a form that must pass validation.</li>
   <li><b>Small models on devices:</b> distilled from a large reasoning model, then quantised.</li>
  </ul>
  <p>The notebook ends with the same GRPO recipe on a real open model, Qwen3-0.6B (Apache 2.0), using the open TRL library (Apache 2.0) and a small LoRA adapter (Lesson 34). It needs a graphics card, so run it in Colab. The course could not run it, because the model host is not reachable from the course machine, so it has no measured result here.</p>
'''))

ROUTE = [("Why working helps", "Sections 1–2 · reasoning models, and our multiplication test", ["why", "work"]),
         ("GRPO and distillation", "Sections 3–5 · the group advantage, our runs, a teacher at every token", ["grpo", "ours", "distill"]),
         ("Try and size it", "Sections 6–8, the quiz, then the notebook", ["lab", "edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why did the small model get every unseen multiplication right once it wrote its working?", ["It had secretly seen the held-out problems at some point during its training run", "Each step, like 23 × 5 or adding two numbers, is a small job it had practised", "Working steps make the model itself larger, so that it can remember more problems", "The working gives the model extra time to look up each of the answers online"], 1, "The working breaks one hard, unfamiliar step into several familiar ones.",
   ["Those 1,000 problems were never trained on.", None, "The model is the same size either way.", "Everything here runs offline, with no look-up."]],
  ["What does writing the working cost?", ["More tokens to write, so more time per answer", "A much larger model, with eight times the weights", "A connection to a checking program while answering", "Nothing at all: answers come just as quickly"], 0, "14 tokens instead of 5: about three times the answer time here.",
   [None, "The small model did it.", "The checker is used only in training.", "It took about three times as long."]],
 ],
 "q2": [
  ["A group of eight tries has two right answers. With the population standard deviation, what advantage does a right answer get?", ["+0.25", "+0.75", "+1.73", "+8.00"], 2, "Mean 0.25, standard deviation 0.433, so (1 − 0.25) ÷ 0.433 = 1.73.",
   ["That is the group average.", "That forgets to divide by the spread.", None, "That multiplies by the group size."]],
  ["Why did GRPO improve more slowly than distillation in our runs?", ["It used a far smaller learning rate than the other two methods were given in training", "It learns one bit per answer, and only from groups with both right and wrong tries", "It cannot run on an ordinary processor at all, only on a fast graphics card", "Its reward checker made mistakes on about half of the answers it was given to check"], 1, "Distillation gets a signal at every token of every answer.",
   ["All three used Adam at 3e-4.", None, "All runs were on the processor.", "The checker is exact."]],
 ],
 "final": [
  ["What makes a task well suited to GRPO?", ["A program can check whether an answer is right", "There are many people available to rank pairs of replies", "The answers are always a single token long", "The model has no way to write any working"], 0, "A checkable reward makes millions of tries cheap.",
   [None, "That is preference tuning, Lesson 42.", "Length does not matter.", "Working usually helps."]],
  ["What does GRPO drop that PPO needs?", ["The KL term that keeps the model near its start", "The reward, which it replaces with the group’s answers", "The policy itself, which it replaces with a table", "The critic, using each group’s average as the baseline"], 3, "The critic is as big as the model; the group replaces it.",
   ["GRPO keeps a KL term in its loss.", "It still needs a reward.", "The policy is the model.", None]],
  ["In a group where all eight tries are wrong, what does GRPO learn from that question?", ["The most it can learn from any question", "Nothing, because every advantage is zero", "Only from the longest wrong answer it wrote", "That every token of the answer is wrong"], 1, "No difference within the group, no signal.",
   ["It learns the least there.", None, "Length is not used.", "With all rewards equal, the advantages are zero."]],
  ["Where does GRPO learn fastest, by the lab’s curve, for a group of eight?", ["When the model is almost always right", "When the model is almost always wrong", "In the middle, where most groups mix right and wrong", "At the same speed everywhere on the curve"], 2, "Mixed groups give signal; near 0 or 1 they rarely occur.",
   ["Almost every group is all right then.", "Almost every group is all wrong then.", None, "The curve is low at both ends."]],
  ["What does on-policy distillation fix?", ["The student is trained on the teacher’s answers but must continue from its own", "The teacher is too small to give useful grades to the student", "The reward checker is too slow for each training step", "The student has too many weights to fit on a device"], 0, "The student learns at the places its own mistakes lead it.",
   [None, "The teacher is the stronger model.", "There is no checker in distillation.", "That is solved by distilling, not by doing it on-policy."]],
  ["The student gives digits 3 and 2 chances of 0.6 and 0.4; the teacher 0.1 and 0.9. What does the reverse KL come to?", ["0.10 nats", "0.32 nats", "0.75 nats", "1.08 nats"], 2, "0.6 ln 6 + 0.4 ln(0.4/0.9) = 1.075 − 0.324.",
   ["That is the teacher’s chance of 3.", "That is only the second term, without its sign.", None, "That is only the first term."]],
  ["Why did the larger direct model get fewer than half of the unseen problems right?", ["It was not trained for anything like long enough to learn the problems at all", "It mostly memorised the problems it saw instead of learning the method", "The unseen problems were much harder than the ones it had been trained on", "Direct answers of four digits cannot be checked by a program at all"], 1, "93.7% of its training problems against 46.7% of new ones: it memorised them.",
   ["It got 93.7% of its training problems right, so it learned them.", None, "They were drawn at random from the same set.", "They can be checked just as well."]],
  ["What often limits a reasoning model’s answer time on a small board?", ["The size of the reward model", "The number of tokens of working it writes", "The teacher it was distilled from", "How many groups it was trained with"], 1, "Working costs tokens: our answers took about three times as long.",
   ["No reward model ships.", None, "The teacher stays behind.", "Training choices don’t change answer time."]],
 ],
}

STEPSJS = r'''
const GS=[['The group','Eight tries at the same problem. A program checks each final answer.'],['Rewards','Two are right (1), six are wrong (0).'],
 ['Average and spread','Average 0.25. Standard deviation √(0.25 × 0.75) = 0.433.'],['Advantages','Right: (1 − 0.25) ÷ 0.433 = +1.73. Wrong: (0 − 0.25) ÷ 0.433 = −0.58.'],
 ['The update','Every token of a right answer is pushed up by +1.73; every token of a wrong one down by 0.58. The pushes add up to zero across the group.']];
function drawGrp(st){const R=[1,0,0,1,0,0,0,0];let h='';const y0=170;R.forEach((r,i)=>{const x=40+i*45;const on=st>=1;
  h+=`<rect x="${x}" y="40" width="34" height="34" rx="6" style="fill:${on?(r?'var(--ok)':'var(--bad)'):'var(--line)'};opacity:${on?0.8:0.4}"/><text x="${x+17}" y="62" text-anchor="middle" style="font:600 14px var(--f-mono);fill:var(--ink)">${st>=1?r:'?'}</text>`;
  if(st>=3){const a=r?1.73:-0.58,hgt=a*40;h+=`<rect x="${x+5}" y="${a>0?y0-hgt:y0}" width="24" height="${Math.abs(hgt)}" style="fill:${r?'var(--ok)':'var(--bad)'}"/><text x="${x+17}" y="${a>0?y0-hgt-6:y0-a*40+16}" text-anchor="middle" style="font:12px var(--f-mono);fill:var(--ink)">${a>0?'+':''}${a.toFixed(2)}</text>`}});
 h+=`<line x1="30" x2="400" y1="${y0}" y2="${y0}" style="stroke:var(--line2)"/>`;if(st>=2)h+=`<text x="210" y="24" text-anchor="middle" style="font:600 14px var(--f-body);fill:var(--ink)">average 0.25 · spread 0.433</text>`;return h}
AM.stepper('grps',{steps:GS,draw:drawGrp});
'''

LABJS = r'''
const $=id=>document.getElementById(id);let seed=5;function rnd(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}let grp=[];
const mixed=(p,G)=>1-Math.pow(p,G)-Math.pow(1-p,G);
function draw(){const p=+$('gp').value,G=+$('gg').value;$('gpo').textContent=p.toFixed(2);$('ggo').textContent=G;
 const m=grp.reduce((a,b)=>a+b,0)/grp.length,sd=Math.sqrt(grp.reduce((a,b)=>a+(b-m)*(b-m),0)/grp.length);let h='';const w=Math.min(40,380/G),y0=110;
 grp.forEach((r,i)=>{const x=30+i*(w+4),a=sd>0?(r-m)/sd:0,hh=Math.max(-60,Math.min(60,a*25));h+=`<rect x="${x}" y="8" width="${w}" height="22" rx="4" style="fill:${r?'var(--ok)':'var(--bad)'};opacity:.8"/><rect x="${x+w*0.2}" y="${hh>0?y0-hh:y0}" width="${w*0.6}" height="${Math.abs(hh)}" style="fill:${r?'var(--ok)':'var(--bad)'}"/><text x="${x+w/2}" y="${hh>=0?y0-hh-4:y0-hh+12}" text-anchor="middle" style="font:10px var(--f-mono);fill:var(--ink)">${a.toFixed(2).replace('-','−')}</text>`});
 h+=`<line x1="25" x2="420" y1="${y0}" y2="${y0}" style="stroke:var(--line2)"/><text x="30" y="${y0+50}" style="font:12px var(--f-body);fill:var(--mute)">${sd>0?'advantages: right answers up, wrong ones down':'every try alike: all advantages are 0, nothing learned'}</text>`;$('gbars').innerHTML=h;
 let c='';const X=v=>40+v*380,Y=v=>170-v*150;for(const q of [0,0.5,1])c+=`<line x1="40" x2="420" y1="${Y(q)}" y2="${Y(q)}" style="stroke:var(--line)"/><text x="34" y="${Y(q)+4}" text-anchor="end" style="font:11px var(--f-mono);fill:var(--mute)">${q}</text>`;
 let pts=[];for(let i=0;i<=100;i++){const v=i/100;pts.push(`${X(v).toFixed(1)},${Y(mixed(v,G)).toFixed(1)}`)}c+=`<polyline points="${pts.join(' ')}" style="fill:none;stroke:var(--acc);stroke-width:2"/><circle cx="${X(p)}" cy="${Y(mixed(p,G))}" r="5" style="fill:var(--hot)"/><text x="230" y="194" text-anchor="middle" style="font:12px var(--f-body);fill:var(--mute)">chance of a right answer</text>`;$('gcurve').innerHTML=c;
 $('gres').innerHTML=`<div><span>Right answers in this group</span><b class="num">${grp.reduce((a,b)=>a+b,0)} of ${G}</b></div><div><span>Groups that teach something</span><b class="num">${(100*mixed(p,G)).toFixed(0)} in 100</b></div>`}
function newg(){const p=+$('gp').value,G=+$('gg').value;grp=[];for(let i=0;i<G;i++)grp.push(rnd()<p?1:0);draw()}
$('gnew').onclick=newg;$('gp').oninput=newg;$('gg').oninput=newg;newg();
'''

LESSON = dict(
    num=43, slug="43-reasoning-models", stage=7, stage_name="Reinforcement learning", concept="reasoning",
    title="Reasoning models: GRPO and distillation", short="GRPO and distillation",
    lede="Why models that write their working generalise, and how they are trained: GRPO with a reward a program can check, and on-policy distillation from a stronger model. You will teach a tiny model two-digit multiplication all three ways and measure what each step of feedback is worth.",
    minutes=50, needs="needs Lessons 41 and 42",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-43-reasoning-models.ipynb", browser=False,
    nb_note="The notebook trains with PyTorch, so run it in Colab or on your own computer, not the in-browser lab. Sections 1 to 4 take about three minutes on a laptop processor; section 6 needs a graphics card and is not run by the course.",
    pip="torch numpy matplotlib jupyterlab",
    nb_intro="Now build it yourself: direct answers against written working, then GRPO and on-policy distillation from the same start, and finally the same recipe for a real open model.",
    keyterms=[("reasoning-model", "reasoning model"), ("grpo", "GRPO"), ("group-advantage", "group advantage"), ("on-policy-distillation", "on-policy distillation"), ("knowledge-distillation", "distillation")],
    prev=("Lesson 42 · RLHF and DPO", "Aligning a model with preferences.", "../42-rlhf-dpo/"),
    next=("Lesson 44 · Multi-agent reinforcement learning", "When several learners share one world.", "../44-multi-agent-rl/"),
    next_text="So far one agent has learned alone. Lesson 44 puts several in the same world, where each one’s best move depends on what the others learn.",
    read='The paper: Shao and others, <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath</a> (2024), the section on Group Relative Policy Optimization. Then <a href="../../sources/#src-slp3">Jurafsky &amp; Martin, SLP3</a>, chapter 8, Post-training. For the background: DeepSeek-AI, <a href="https://arxiv.org/abs/2501.12948">DeepSeek-R1</a> (2025), and Agarwal and others, <a href="https://arxiv.org/abs/2306.13649">On-Policy Distillation of Language Models</a> (2023).',
)

CHEAT = dict(
    lede="Write the working; train it with a checker (GRPO) or a teacher at every token (on-policy distillation). Prints on one sheet.",
    key_aria="GRPO advantage is the reward minus the group average, divided by the group standard deviation; on-policy distillation loss is the reverse KL from student to teacher at each token the student wrote",
    key=[("GRPO", "A = (r − mean) ÷ std, per group", "Group", "2 of 8 right → +1.73 / −0.58"), ("Distil", "Σ p<sub>s</sub> ln(p<sub>s</sub> ÷ p<sub>t</sub>) at each token", "Teacher", "0.6/0.4 vs 0.1/0.9 → 0.75")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#reasoning-model">Reasoning models</a> write their working, which turns one hard step into easy ones. <a href="../../../glossary/#grpo">GRPO</a> trains them with a program’s right-or-wrong check, scoring each try against its group; no critic, no people. <a href="../../../glossary/#on-policy-distillation">On-policy distillation</a> lets a strong model grade every token the small one writes.</p>'),
     dict(h="Multiplication test", body='<table><tr><td>direct, 103k weights</td><td class="eq">23%</td></tr><tr><td>direct, 800k weights</td><td class="eq">47%</td></tr><tr><td>with working, 103k</td><td class="eq">100%</td></tr><tr><td>answer time</td><td class="eq">~1.5 → ~4.5 ms</td></tr></table>'),
     dict(h="From a 42.5% start", body='<table><tr><td>GRPO, 3 runs</td><td class="eq">62–65%</td></tr><tr><td>on-policy distillation</td><td class="eq">93%</td></tr><tr><td>worked answers</td><td class="eq">91%</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>All-right or all-wrong groups teach nothing.</li><li>GRPO needs a start that is sometimes right.</li><li>Checkers can be gamed: check the form too.</li><li>Working costs tokens at answer time.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>r = check(answers).view(Q, G)                              # 1 if right, else 0\nadv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)\nloss = -(adv[:, None] * token_logp).mean() + beta * kl.mean()\n# distillation: (p_s * (log p_s - log p_t)).sum(-1).mean() on the student\'s own answers</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch, so run it in Colab or on your own computer."

C1 = '''import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, copy
torch.set_num_threads(4)
CH = "0123456789*=+\\n"; STOI = {c: i for i, c in enumerate(CH)}; P = 6
ALL = [(a, b) for a in range(10, 100) for b in range(10, 100)]
_r = np.random.default_rng(2026); _r.shuffle(ALL); TESTP, TRAINP = ALL[:1000], ALL[1000:]     # 1,000 problems never trained on
WORK = False; A = 5                                   # answer form: direct "1035\\n" (5 tokens) or with working "115+0920=1035\\n" (14)
def set_form(work):
    global WORK, A
    WORK, A = work, (14 if work else 5)
def encode(pairs):
    pr = [f"{x}*{y}=" for x, y in pairs]
    an = [f"{x * (y % 10):03d}+{x * (y // 10) * 10:04d}={x * y:04d}\\n" if WORK else f"{x * y:04d}\\n" for x, y in pairs]
    return torch.tensor([[STOI[c] for c in s] for s in pr]), torch.tensor([[STOI[c] for c in s] for s in an])
def problems(n, rng):
    return encode([TRAINP[i] for i in rng.integers(0, len(TRAINP), n)])

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x):
        B, T, D = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)); return x + s.ff(s.n2(x))
class Tiny(nn.Module):
    def __init__(s, d=64, h=4, layers=2, ctx=24):
        super().__init__(); s.tok = nn.Embedding(len(CH), d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.Sequential(*[Block(d, h) for _ in range(layers)]); s.n = nn.LayerNorm(d); s.out = nn.Linear(d, len(CH))
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1])); return s.out(s.n(s.blocks(x)))
def answer_logits(net, pr, an):                       # logits that predict each answer token: B x A x vocabulary
    return net(torch.cat([pr, an[:, :-1]], 1))[:, P - 1:]
@torch.no_grad()
def generate(net, pr, greedy=True, gen=None):
    ids = pr
    for _ in range(A):
        lg = net(ids)[:, -1]
        nxt = lg.argmax(-1, keepdim=True) if greedy else torch.multinomial(F.softmax(lg, -1), 1, generator=gen)
        ids = torch.cat([ids, nxt], 1)
    return ids[:, P:]
@torch.no_grad()
def accuracy(net):
    pr, an = encode(TESTP); return float((generate(net, pr)[:, -5:] == an[:, -5:]).all(1).float().mean())   # the final answer only
def sft(net, steps, lr=3e-3, B=64, seed=0):
    rng = np.random.default_rng(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for s in range(steps):
        pr, an = problems(B, rng); loss = F.cross_entropy(answer_logits(net, pr, an).flatten(0, 1), an.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    return net
print("weights in the small model:", sum(p.numel() for p in Tiny().parameters()))'''

C2 = '''for work in (False, True):
    set_form(work); torch.manual_seed(0); t = time.perf_counter(); net = sft(Tiny(), 3000)
    print(f"{'with working' if work else 'direct      '}: {accuracy(net):.1%} right on 1,000 unseen problems ({time.perf_counter() - t:.0f} s)")
    pr, _ = encode([(23, 45)]); print("   23*45 =", "".join(CH[i] for i in generate(net, pr)[0]).strip())
teacher = net                                          # the model with working is the teacher for section 4'''

C3 = '''def token_logps(net, pr, out):
    return F.log_softmax(answer_logits(net, pr, out), -1).gather(-1, out[..., None])[..., 0]
def reward(out, an): return (out[:, -5:] == an[:, -5:]).all(1).float()
def grpo(net, steps, G=8, Q=16, lr=3e-4, beta=0.04, seed=0):
    ref = copy.deepcopy(net).eval(); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr); mixed = []
    for s in range(steps):
        pr, an = problems(Q, rng); pr, an = pr.repeat_interleave(G, 0), an.repeat_interleave(G, 0)
        out = generate(net, pr, greedy=False, gen=g); r = reward(out, an).view(Q, G)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1)
        lp = token_logps(net, pr, out)
        with torch.no_grad(): lref = token_logps(ref, pr, out)
        kl = torch.exp(lref - lp) - (lref - lp) - 1                    # per-token KL estimate, never negative
        loss = -(adv[:, None] * lp).mean() + beta * kl.mean()
        opt.zero_grad(); loss.backward(); opt.step(); mixed.append(float((r.std(1) > 0).float().mean()))
    return net, float(np.mean(mixed))
def start():                                           # 400 steps of training on worked answers
    torch.manual_seed(0); return sft(Tiny(), 400)
print("start:", f"{accuracy(start()):.1%}")
t = time.perf_counter(); net, mixed = grpo(start(), 300)
print(f"after 300 GRPO steps: {accuracy(net):.1%} | groups with both right and wrong tries: {mixed:.0%} | {time.perf_counter() - t:.0f} s")'''

C4 = '''def distill(net, teacher, steps, B=128, lr=3e-4, seed=0):
    rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(net.parameters(), lr=lr); teacher.eval()
    for s in range(steps):
        pr, an = problems(B, rng); out = generate(net, pr, greedy=False, gen=g)        # the student writes its own answers
        ls = F.log_softmax(answer_logits(net, pr, out), -1)
        with torch.no_grad(): lt = F.log_softmax(answer_logits(teacher, pr, out), -1)  # the teacher grades every token
        loss = (ls.exp() * (ls - lt)).sum(-1).mean()                                  # reverse KL, student to teacher
        opt.zero_grad(); loss.backward(); opt.step()
    return net
t = time.perf_counter(); net = distill(start(), teacher, 300)
print(f"after 300 distillation steps: {accuracy(net):.1%} | {time.perf_counter() - t:.0f} s")'''

C5 = '''torch.set_num_threads(1)
for work in (False, True):
    set_form(work); torch.manual_seed(0); m = sft(Tiny(), 50); pr, _ = encode([(23, 45)]); ts = []
    for _ in range(205):
        t = time.perf_counter(); generate(m, pr); ts.append(time.perf_counter() - t)
    print(f"{'with working' if work else 'direct      '}: {A} tokens, {1000 * np.median(ts[5:]):.2f} ms per answer on one thread")
torch.set_num_threads(4); set_form(True)'''

C6 = '''# Not run by the course: the same recipe on a real open model, Qwen3-0.6B (Apache 2.0), with the open TRL library (Apache 2.0)
# and a small LoRA adapter. Needs a graphics card (Colab: Runtime > Change runtime type > GPU) and the model download.
RUN_BIG = False
if RUN_BIG:
    import subprocess; subprocess.run(["pip", "install", "-q", "trl", "peft", "datasets"])
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from peft import LoraConfig
    rng = np.random.default_rng(0); qs = [(int(a), int(b)) for a, b in rng.integers(10, 100, (2000, 2))]
    data = Dataset.from_list([{"prompt": f"What is {a} * {b}? Work it out, then give the answer after 'Answer:'.", "answer": str(a * b)} for a, b in qs])
    def right_answer(completions, answer, **kw):       # the program that checks: 1 if the number after 'Answer:' is right
        return [1.0 if c.rsplit("Answer:", 1)[-1].strip().startswith(a) else 0.0 for c, a in zip(completions, answer)]
    trainer = GRPOTrainer(model="Qwen/Qwen3-0.6B", reward_funcs=right_answer, train_dataset=data,
                          args=GRPOConfig(output_dir="grpo-qwen3", num_generations=8, max_steps=100, logging_steps=10),
                          peft_config=LoraConfig(r=1, lora_alpha=2, target_modules="all-linear"))
    trainer.train()
else:
    print("Skipped. Set RUN_BIG = True in Colab with a GPU to try it; check the TRL documentation for the version you install.")'''

NOTEBOOK = [
 ("md", "## 1. The task and a tiny model\n\nTwo-digit multiplication; 1,000 of the 8,100 problems are held out."),
 ("code", C1),
 ("md", "## 2. Direct answers against written working\n\nThe same model and the same 3,000 steps, two answer forms. About a minute and a half."),
 ("code", C2),
 ("md", "## 3. GRPO with a checkable reward\n\nGroups of 8 tries; reward 1 only if the final answer is right. 300 steps here (the page used 1,000), about half a minute."),
 ("code", C3),
 ("md", "## 4. On-policy distillation\n\nThe student writes; the teacher from section 2 grades every token. 300 steps, about half a minute."),
 ("code", C4),
 ("md", "## 5. Edge corner: what working costs at answer time"),
 ("code", C5),
 ("md", "## 6. The same recipe on a real open model (not run by the course)"),
 ("code", C6),
 ("md", "## Try changing this\n\n- In section 3, try `G=16` and `G=4`. How does the share of groups with signal change?\n- Start GRPO from `sft(Tiny(), 300)` instead of 400 steps. How much slower is it?\n- Make the reward also check the working (all 14 tokens). Does GRPO learn faster?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l43_yt.py"))

F_ = "../lessons/43-reasoning-models/"
TERMS = [
 dict(id="reasoning-model", name="Reasoning model", also="thinking model, chain of thought", defn="A language model that writes out intermediate working before its final answer, usually trained with reinforcement learning on tasks whose answers a program can check.",
      phys="A 103,438-weight model got 23% of unseen multiplications right answering directly, and 100% once it wrote its working.", first=(F_ + "#why", "Lesson 43 · 1 Models that write their working first"), rel=["grpo", "on-policy-distillation"]),
 dict(id="grpo", name="GRPO", also="Group Relative Policy Optimization", defn="A PPO variant with no critic: the model writes a group of answers to each question, and each answer’s advantage is its reward minus the group average, divided by the group standard deviation; a KL term to the starting model is added to the loss.",
      phys="With only a right-or-wrong check, GRPO lifted a small multiplication model from 42.5% to about 63% in 1,000 steps.", first=(F_ + "#grpo", "Lesson 43 · 3 GRPO"), rel=["ppo", "group-advantage", "reasoning-model"]),
 dict(id="group-advantage", name="Group advantage", also="group-relative advantage", defn="An answer’s reward compared with the other answers to the same question: (reward − group average) ÷ group standard deviation. Zero for every answer when the whole group scored the same.",
      phys="Two right answers in eight give right answers +1.73 and wrong ones −0.58.", first=(F_ + "#grpo", "Lesson 43 · 3 GRPO"), rel=["grpo", "advantage"]),
 dict(id="knowledge-distillation", name="Knowledge distillation", also="distillation, teacher-student training", defn="Training a smaller student model to imitate a larger or stronger teacher, so that it keeps much of the teacher’s skill at a fraction of the cost.",
      phys="How large open reasoning models pass their skill to small models for devices.", first=(F_ + "#distill", "Lesson 43 · 5 On-policy distillation"), rel=["on-policy-distillation", "kl-divergence"]),
 dict(id="on-policy-distillation", name="On-policy distillation", also="GKD, generalized knowledge distillation", defn="Distillation in which the student writes its own answers and the teacher grades every token of them, usually by the reverse KL divergence, so the student learns where its own mistakes lead it.",
      phys="From a 42.5% start it reached 93% on unseen multiplications in 1,000 steps, against about 63% for GRPO.", first=(F_ + "#distill", "Lesson 43 · 5 On-policy distillation"), rel=["knowledge-distillation", "grpo"]),
]
