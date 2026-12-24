"""Lesson 34 · Fine-tuning with LoRA and QLoRA.
Facts checked at source on 24 Dec 2026:
- LoRA, Hu et al. 2021, arXiv 2106.09685: freezes the pretrained weights and injects trainable rank-decomposition matrices;
  for GPT-3 175B about 10,000 times fewer trainable parameters and about 3 times less GPU memory than full fine-tuning with Adam;
  "a very low rank (r ... one or two) suffices"; mostly applied to W_q and W_v; A random Gaussian, B zero, so BA is zero at the start;
  update scaled by alpha/r with alpha a constant; merged W = W0 + BA gives no extra inference latency.
- QLoRA, Dettmers et al. 2023, arXiv 2305.14314: backpropagates through a frozen 4-bit model into LoRA adapters;
  65B model on a single 48GB GPU; preserves full 16-bit fine-tuning task performance; 4-bit NormalFloat, double quantization, paged optimizers.
- Hugging Face PEFT (github.com/huggingface/peft): Apache-2.0 licence.
- llama.cpp server README: --lora FNAME, --lora-scaled FNAME:SCALE.
- Qwen3-0.6B config.json: hidden 1024, intermediate 3072, 16 heads, 8 key-value heads, head_dim 128, 28 layers, vocab 151,936, tied embeddings.
- Raschka, LLMs-from-scratch repo: Ch 6 Finetuning for Text Classification, Ch 7 Finetuning to Follow Instructions,
  Appendix E Parameter-efficient Finetuning with LoRA.
Experiment (course machine, /home/user/s6/l34/lora.py): Lesson 32's model (step 2,500) adapted to the course's own drone-maintenance
dialogue (drone_data.py, made up by the script). 300 steps, batch 32 x 128 characters, AdamW, same seeds. Results in l34_results.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, your_turn

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l34_results.json")))
NB = lambda f: open(os.path.join(HERE, "l34_nb", f + ".py")).read().rstrip("\n")
f3 = lambda v: f"{v:.2f}"
n_ = lambda v: f"{v:,}"
act = lambda k: f"{R[k]['actions'][0]} of 64"

ROWS = [("full fine-tuning", "full"), ("LoRA, rank 1", "r1"), ("LoRA, rank 2", "r2"), ("LoRA, rank 4", "r4"), ("LoRA, rank 8", "r8"),
        ("LoRA, rank 16", "r16"), ("LoRA, rank 8, only q and v", "qv8"), ("QLoRA: rank 8 on a 4-bit base", "q4r8")]
TABLE = "".join(f'<tr><td>{lab}</td><td class="num">{n_(R[k]["trainable"])}</td><td class="num">{f3(R[k]["after_drone"])}</td>'
                f'<td class="num">{act(k)}</td><td class="num">{f3(R[k]["after_shake"])}</td></tr>' for lab, k in ROWS)

S = []
S.append(dict(id="why", toc="Why adapters", h2="Teaching a trained model something new", body=f'''
  <p>Lesson 32’s model knows Shakespeare. Suppose you want it to answer like a drone mechanic instead. The obvious way is <b>full fine-tuning</b>: keep training every weight on the new text. It works, but every weight changes, so you need room for all of them, their gradients and the optimiser’s memory, and at the end you have a whole new copy of the model for one job.</p>
  <p>For Qwen3-0.6B that is about 596 million weights, counted from its configuration. AdamW keeps two running averages for every weight it trains; with a gradient each, in 32-bit numbers, that is about 7.2 GB before counting the model itself.</p>
  <p><a href="{G}lora">LoRA</a>, low-rank adaptation, does something smaller. It freezes the model and trains a tiny add-on, an <b>adapter</b>, that nudges each weight matrix. For Qwen3-0.6B a rank-8 adapter on every matrix is about 5 million numbers, under 1% of the model, and its training memory shrinks in proportion.</p>
  <p>Think of a flight controller. You do not rewrite its firmware for each pilot; you load a small tuning profile on top. The firmware is the frozen model, the profile is the adapter, and you can keep one profile per pilot and swap them in seconds.</p>
'''))

S.append(dict(id="lowrank", toc="Low rank", h2="Low rank: a big table from a few numbers", body=f'''
  <p>A weight matrix is a table of numbers (Lesson 2). The change fine-tuning makes is another table of the same size. LoRA’s bet is that a useful change can be written as a column of numbers times a row of numbers, or a few such pairs, which needs far fewer numbers than the full table.</p>
  <h3>Worked example: 12 numbers from 7</h3>
  <p>Multiply a column of 3 by a row of 4. Every row of the answer is the row, stretched by one number of the column:</p>
  <div class="eq">[1, 2, 3]ᵀ × [1, 0, 2, 1] = [[1, 0, 2, 1], [2, 0, 4, 2], [3, 0, 6, 3]]</div>
  <p>The 3 × 4 table holds 12 numbers, but you only stored 3 + 4 = 7. A table built from one column and one row has <a href="{G}matrix-rank">rank</a> 1: all its rows point the same way. Built from r columns and r rows, it has rank at most r.</p>
  <p>Now the size that matters. A change to a 128 × 128 matrix at rank 4 is a 128 × 4 table B times a 4 × 128 table A: 4 × (128 + 128) = 1,024 numbers instead of 16,384, sixteen times fewer. The bigger the matrix, the bigger the saving, because the full table grows with the square of its size while the adapter grows in a straight line.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("lorasteps", "Worked example: one LoRA layer, start to finish",
    "One 128 × 128 weight of the lesson’s model with a rank-4 adapter. Press Play, or use Back and Next.",
    "Step-through of a LoRA layer: frozen weight W0, the adapter's A squeezes the input to 4 numbers, B spreads them back, scaled and added; only A and B train; merged for use")

S.append(dict(id="lora", toc="How LoRA works", h2="How LoRA works", body=f'''
  <p>Each adapted matrix gets two small trainable tables beside it. For an input x the layer computes</p>
  <div class="eq">y = W₀x + (α / r) · B(Ax)</div>
  <ul>
   <li><b>W₀</b> is the original weight, frozen: it is used, never changed.</li>
   <li><b>A</b> (r × in) squeezes the input down to r numbers, <b>B</b> (out × r) spreads them back up. Their product BA is the low-rank change.</li>
   <li><b>B starts at zero,</b> so on the first step BA is zero and the adapted model is exactly the original. Training starts from what the model already knows.</li>
   <li><b>α / r</b> is a fixed scale. The LoRA paper keeps α constant when it changes r; this lesson sets α = 2r, so the scale is 2 at every rank, a common practice.</li>
   <li>For use, you can <b>merge</b>: W = W₀ + (α / r)BA is one ordinary matrix, so the adapted model runs exactly as fast as the original. Or keep the adapter apart and switch it on and off.</li>
  </ul>
  {STEPS}
'''))

S.append(dict(id="ours", toc="The experiment", h2="Our experiment: Shakespeare learns to talk drones", body=f'''
  <p>The course wrote its own practice text, so there is no licence question: short dialogues in the play layout the model already knows, made up by a small script. A pilot asks about a part, the mechanic gives its state and what to do:</p>
  <pre><code>PILOT:
Is the rear right prop safe to fly?

MECHANIC:
The rear right prop is bent; swap it for a new one.</code></pre>
  <p>There are 16 parts and 16 states, and each state has one right action, such as “is swollen” → “take it out of service at once”. 60,000 characters train it; 20,000 more, never trained on, test it. Each run below started from Lesson 32’s model and trained 300 steps on the same batches.</p>
  <ul>
   <li><b>Drone loss</b> is the cross-entropy on the unseen drone text (Lesson 32): lower is better. The untouched model scores {f3(R["base"]["drone"])}.</li>
   <li><b>Right action</b>: given a part and its state, does the model finish with the right action? The untouched model gets 0 of 64.</li>
   <li><b>Shakespeare loss</b> checks what it still knows about the plays. It started at {f3(R["base"]["shake"])}.</li>
  </ul>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>method</th><th>numbers trained</th><th>drone loss</th><th>right action</th><th>Shakespeare loss</th></tr></thead><tbody>{TABLE}</tbody></table></div>
  <p class="small">Course machine, 300 steps each, the same random seed. One run per row, so small differences are noise.</p>
  <ul>
   <li><b>Rank 2 is enough.</b> Training 19,520 numbers, 2.4% of the model, got all 64 actions right, like full fine-tuning with 800,000. Rank 1 already got {R["r1"]["actions"][0]}.</li>
   <li><b>More rank helps the loss a little and then stops:</b> rank 16 ({f3(R["r16"]["after_drone"])}) is nearly full fine-tuning ({f3(R["full"]["after_drone"])}).</li>
   <li><b>Where you put it matters:</b> rank 8 on only q and v, the paper’s usual choice, trained 16,384 numbers but learned less ({act("qv8")}) than rank 2 on every matrix.</li>
   <li><b>Every method forgot Shakespeare.</b> The loss on the plays rose from {f3(R["base"]["shake"])} to between {f3(min(R[k]["after_shake"] for k in dict(ROWS).values()))} and {f3(max(R[k]["after_shake"] for k in dict(ROWS).values()))}. Section 6 is about that.</li>
  </ul>
  <p>The page’s lab uses the rank-4 adapter: 39,040 numbers, about 5% of the model, in a 158 KB file. It learned the rules, but it is not careful: asked about one part, it named that same part in only {R["partcopy"][0]} of {R["partcopy"][1]} answers, often switching to another. A tiny model trained for 300 steps learns the form and the facts before it learns to listen.</p>
'''))

S.append(dict(id="lab", toc="Adapter lab", h2="Try it: turn the adapter up and down", body='''
  <p>Lesson 32’s model and the rank-4 adapter (about 5% of the model’s size), both in your browser. The strength multiplies the adapter’s change: 0 is the original model, 1 is the trained adapter. Changing it re-merges every adapted matrix, W = W₀ + strength · (α / r) · BA, then the model writes greedily.</p>
  <div class="btns" id="lprompt" role="group" aria-label="Prompt"><button data-p="0" aria-pressed="true">Drone question</button><button data-p="1" aria-pressed="false">Another part</button><button data-p="2" aria-pressed="false">Shakespeare: ROMEO</button></div>
  <div class="btns" id="lstr" role="group" aria-label="Adapter strength"><button data-s="0" aria-pressed="false">0</button><button data-s="0.25" aria-pressed="false">0.25</button><button data-s="0.5" aria-pressed="false">0.5</button><button data-s="0.75" aria-pressed="false">0.75</button><button data-s="1" aria-pressed="true">1</button></div>
  <p class="btns"><button type="button" class="am-btn pri" id="lgo" disabled>Loading the model…</button></p>
  <pre id="lout" style="white-space:pre-wrap;min-height:7em;font:13px/1.5 var(--f-mono)"></pre>
  <div class="res" id="lres" aria-live="polite"></div>
  <ol class="try">
   <li>Write the drone question at strength 0, then at 1. Same model file, one small add-on.</li>
   <li>Try 0.5 and 0.75: the drone words arrive before the rules do.</li>
   <li>Pick ROMEO at strength 1. The model has forgotten how to be Shakespeare; at 0 it remembers everything.</li>
  </ol>
'''))

S.append(dict(id="forget", toc="Forgetting", h2="Forgetting, and two ways to avoid it", body=f'''
  <p>Training only on drone talk taught every version that drone talk is all there is. That is <a href="{G}catastrophic-forgetting">catastrophic forgetting</a>: learning a new job overwrites the old one. LoRA does not stop it by itself here: the adapted model forgot as much as the fully fine-tuned one.</p>
  <p>But LoRA gives you a way out that full fine-tuning does not: the original weights are still there. Switch the adapter off and you have the original model back exactly, Shakespeare loss {f3(R["base"]["shake"])}. One base model can carry many adapters, one per job, each loaded only when needed.</p>
  <p>The second way works for both: <b>mix some old text back in.</b> We repeated two runs with a quarter of each batch taken from the plays:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>method</th><th>drone loss</th><th>right action</th><th>Shakespeare loss</th></tr></thead><tbody>
   <tr><td>LoRA rank 4, drone text only</td><td class="num">{f3(R["r4"]["after_drone"])}</td><td class="num">{act("r4")}</td><td class="num">{f3(R["r4"]["after_shake"])}</td></tr>
   <tr><td>LoRA rank 4, a quarter Shakespeare</td><td class="num">{f3(R["r4mix"]["after_drone"])}</td><td class="num">{act("r4mix")}</td><td class="num">{f3(R["r4mix"]["after_shake"])}</td></tr>
   <tr><td>full fine-tuning, a quarter Shakespeare</td><td class="num">{f3(R["fullmix"]["after_drone"])}</td><td class="num">{act("fullmix")}</td><td class="num">{f3(R["fullmix"]["after_shake"])}</td></tr>
  </tbody></table></div>
  <p>With the old text mixed in, both still learned all 64 actions and kept nearly all of Shakespeare. Real fine-tuning recipes do the same with general instructions and chat data, so a model trained for one job does not lose its manners everywhere else.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="qlora", toc="QLoRA", h2="QLoRA: the same adapter on a 4-bit base", body=f'''
  <p>With LoRA the frozen base still takes most of the memory. <a href="{G}qlora">QLoRA</a> stores that frozen base in 4 bits per weight (Lesson 28’s <a href="{G}quantisation">quantisation</a>) and trains a LoRA adapter on top in full precision. The gradients flow through the 4-bit weights into the adapter; the base is never updated, so its rounding never builds up.</p>
  <h3>Worked example: one group of four in 4 bits</h3>
  <p>4 bits give 16 whole numbers, −8 to 7. Take the weights 0.7, −0.35, 0.1, 0 sharing one scale: the largest size, 0.7, divided by 7, so the scale is 0.1. Divide each by 0.1 and round: 7, −3.5 → −4, 1, 0. Multiply back: 0.7, −0.4, 0.1, 0. Only −0.35 moved, by half a step. Real schemes give each group of weights its own scale; ours uses groups of 32.</p>
  <ul>
   <li><b>Our base in 4 bits</b> barely changed: drone loss {f3(R["base"]["q4_drone"])} against {f3(R["base"]["drone"])}, Shakespeare {f3(R["base"]["q4_shake"])} against {f3(R["base"]["shake"])}.</li>
   <li><b>QLoRA learned as well as LoRA:</b> rank 8 on the 4-bit base reached drone loss {f3(R["q4r8"]["after_drone"])}, against {f3(R["r8"]["after_drone"])} on the full-precision base, and all 64 actions.</li>
  </ul>
  <p>The QLoRA paper adds three refinements that our simple version leaves out: a 4-bit number format shaped for weights that follow a bell curve (4-bit NormalFloat), quantising the scales themselves (double quantisation), and paging optimiser memory out when it runs short. With them it fine-tuned a 65-billion-weight model on a single 48 GB GPU while keeping the task results of 16-bit fine-tuning.</p>
'''))

S.append(dict(id="papers", toc="From the papers", h2="What the two papers found", body='''
  <ul>
   <li><b>LoRA (Hu and others, 2021):</b> on GPT-3 with 175 billion weights, LoRA cut the trainable weights about 10,000 times and the GPU memory about 3 times against full fine-tuning with Adam, and matched or beat it on quality. A rank of one or two was enough there. Most of its experiments adapted only the attention’s query and value matrices, and merging means no extra time at run time.</li>
   <li><b>QLoRA (Dettmers and others, 2023):</b> back-propagate through a frozen 4-bit model into LoRA adapters; a 65-billion model on one 48 GB GPU, with 16-bit fine-tuning’s task results.</li>
  </ul>
  <p>Our small run agrees on low rank, and adds a caution the abstracts do not dwell on: on a narrow task, an adapter can still erase old skills, so test what the model should still do, not only the new job.</p>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: one base, many adapters", body=f'''
  <ul>
   <li><b>Files:</b> the lab’s rank-4 adapter is 158 KB in 32-bit numbers; the model it adapts is 828 KB in 8-bit. A board can keep one base and a folder of adapters, one per job or per user.</li>
   <li><b>Switching:</b> in the lab’s JavaScript on the course machine (Node.js 22), merging all 28 adapted matrices took about 2 ms after the first time, and preparing BA once when the adapter loads took 8 to 34 ms over five runs.</li>
   <li><b>No merging at all:</b> llama.cpp can apply LoRA adapters while it runs, with <code>--lora</code> for an adapter file or <code>--lora-scaled</code> with a strength, like the lab’s.</li>
   <li><b>Training time:</b> on this tiny model every method took about the same time per step, {min(R[k]["sec_per_step"] for k in ("full","r1","r2","r4","r8","r16","qv8","q4r8")):.2f} to {max(R[k]["sec_per_step"] for k in ("r1","r2","r4","r8","r16","qv8","q4r8")):.2f} s on the course machine’s four CPU cores, because the frozen model still runs forwards and backwards. LoRA saves memory and storage first; time savings come on big models, where the optimiser and gradients for every weight are the bottleneck.</li>
   <li><b>Memory, counted:</b> gradients plus AdamW’s two averages need 12 bytes per trained number in 32-bit. Full fine-tuning of Qwen3-0.6B: about 7.2 GB of that; rank-8 LoRA: about 61 MB. A small board can serve an adapter; training one at this size is still a job for a desktop GPU.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where adapters are used", body='''
  <div class="cards">
   <div class="card"><h3>One model, many jobs</h3><p>A company keeps one base model and an adapter each for support replies, report summaries and code review, loading the one a request needs.</p></div>
   <div class="card"><h3>Your own data, offline</h3><p>Maintenance logs or manuals that may not leave the building train an adapter on a local machine; the base model and the data never go online.</p></div>
   <div class="card"><h3>Style and format</h3><p>An adapter teaches a model a house style or a fixed report layout more firmly than a prompt can, and Lesson 33’s grammar still checks the result.</p></div>
   <div class="card"><h3>Images too</h3><p>The same trick adapts image generators to one style or subject; Lesson 38 meets the diffusion models it is used on.</p></div>
  </div>
'''))

S.append(dict(id="further", toc="Low rank, really?", num=False, fold=True, h2="Is the change really low rank?", body=f'''
  <p>We looked at what full fine-tuning actually changed. For each matrix we split the change into its directions, largest first (the singular value decomposition), and asked how much of the change the top few directions hold. The top 4 held only 14% to 50% depending on the matrix, so full fine-tuning’s change is not low rank: it moved weights in many directions at once.</p>
  <p>Yet rank 2 did the task as well. So most of what full fine-tuning changed was not needed for the task; much of it is the optimiser wandering. LoRA forbids that wandering, which is also why it can be a little worse on hard tasks that really need many directions.</p>
'''))

ROUTE = [("The idea", "Sections 1–3 · why adapters, low rank, how LoRA works", ["why", "lowrank", "lora"]),
         ("The evidence", "Sections 4–6 · our experiment, the lab, forgetting", ["ours", "lab", "forget"]),
         ("Smaller still", "Sections 7–8 · QLoRA and the papers", ["qlora", "papers"]),
         ("Use it and prove it", "Sections 9–10, the quiz, then the notebook", ["edge", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A column of 5 numbers times a row of 6. How many numbers do you store, and what is the rank?", ["30 numbers, rank 5", "11 numbers, rank 1", "11 numbers, rank 6", "30 numbers, rank 1"], 1, "You keep the column and the row, 5 + 6 = 11 numbers, and every row of the result points the same way: rank 1.",
   ["30 is the size of the table you build, not what you store.", None, "One column and one row give rank 1.", "You never store all 30."]],
  ["A rank-4 adapter on a 256 × 256 matrix holds how many numbers?", ["65,536", "2,048", "1,024", "4,096"], 1, "4 × (256 + 256) = 2,048, against 65,536 for the whole table.",
   ["That is the whole matrix.", None, "That is 4 × 256, only one of the two tables.", "That is 16 × 256."]],
 ],
 "q2": [
  ["After drone-only training, how do you get the original Shakespeare model back with LoRA?", ["Retrain on Shakespeare for a while", "Switch the adapter off", "Raise the temperature to 2", "Train a second adapter on Shakespeare"], 1, "The base weights were never changed, so removing the adapter gives the original exactly.",
   ["No training is needed: the base is untouched.", None, "Temperature does not undo training.", "Possible, but switching off is exact and free."]],
  ["What kept the old skill while learning the new one, in our runs?", ["Using a larger rank", "Mixing old text into each batch", "Training for fewer steps", "Using a 4-bit base"], 1, "With a quarter of each batch from the plays, Shakespeare loss stayed near where it started and all 64 actions were still learned.",
   ["Rank 16 forgot as much as rank 4.", None, "Even 300 steps was enough to forget.", "QLoRA forgot just as much."]],
 ],
 "final": [
  ["What does LoRA train?", ["Every weight, more slowly", "Two small tables beside each frozen weight", "Only the first and last layers of the model", "The tokenizer"], 1, "Each adapted matrix gets A and B; the original weights stay frozen.",
   ["That is full fine-tuning.", None, "LoRA usually touches every block.", "The tokenizer stays the same."]],
  ["Why does B start at zero?", ["To save memory during training", "So the first step is exactly the original model", "Because zero rounds well to 4 bits", "So the adapter can never grow large"], 1, "BA is then zero, so training begins from what the model already knows.",
   ["Zeros take the same memory.", None, "Quantisation is unrelated.", "B grows during training."]],
  ["In our runs, which was the smallest rank that got all 64 actions right?", ["Rank 1", "Rank 2", "Rank 8", "Only full fine-tuning did"], 1, f"Rank 2, with 19,520 numbers, matched full fine-tuning; rank 1 got {R['r1']['actions'][0]}.",
   [f"Close: rank 1 got {R['r1']['actions'][0]} of 64.", None, "Rank 8 did too, but rank 2 already had.", "Every rank from 2 up did as well."]],
  ["After merging W = W₀ + (α / r)BA, how fast is the adapted model?", ["Slower by the size of the adapter", "As fast as the original", "Faster than the original", "It depends on the rank r chosen during training"], 1, "The merged matrix has the same shape as W₀, so the work per token is the same.",
   ["Merging removes the adapter’s extra step.", None, "It does the same work, no less.", "After merging the rank no longer matters."]],
  ["What does QLoRA store in 4 bits?", ["The adapter", "The frozen base model", "The training text", "Only the gradients, to save memory while training"], 1, "The base is frozen in 4 bits; the adapter trains in full precision on top.",
   ["The adapter stays in full precision.", None, "Text is not quantised.", "Gradients flow to the adapter in full precision."]],
  ["Our rank-8 adapter on only q and v trained 16,384 numbers and got 58 of 64. What does that show?", ["q and v cannot learn anything", "Where the adapter goes matters, not only its size", "Rank 8 is always worse than rank 2", "The run was broken"], 1, "Rank 2 on every matrix used a similar budget and learned all 64; on this task the feed-forward matrices helped.",
   ["It learned 58 of 64.", None, "Rank 8 on every matrix got all 64.", "Its loss fell normally."]],
  ["On this tiny model, what did LoRA save during training?", ["Time per step, by half", "Memory for gradients and the optimiser", "Nothing at all", "The forward pass through the frozen model"], 1, "Every method took about the same time per step; what shrank was the memory for gradients and AdamW’s averages.",
   ["Times were about equal.", None, "Memory for 39,040 numbers instead of 800,000 is a real saving.", "The frozen model still runs forwards and backwards."]],
  ["Which open tool can apply a LoRA adapter at run time without merging?", ["A JSON schema passed in alongside the prompt", "llama.cpp, with its --lora option", "A chat template", "The tokenizer"], 1, "llama.cpp loads adapters with --lora, or --lora-scaled with a strength.",
   ["Schemas constrain output (Lesson 33).", None, "Templates lay out messages.", "Tokenizers do not hold adapters."]],
 ],
}

STEPSJS = r'''
const LS=[['Frozen base','W₀ is the original 128 × 128 weight: 16,384 numbers. It is used, never changed.','y = W₀x'],
 ['Squeeze','A (4 × 128) turns the 128 inputs into 4 numbers: 512 numbers in A.','h = Ax  (4 numbers)'],
 ['Spread','B (128 × 4) turns those 4 back into 128 outputs: 512 numbers in B.','Bh  (128 numbers)'],
 ['Scale and add','The adapter’s output is scaled by α / r and added to the frozen path.','y = W₀x + (α / r)·BAx'],
 ['Start at zero','B starts at zero, so at step 0 the adapter adds nothing: the model is the original.','B = 0  →  y = W₀x'],
 ['Train','Gradients reach only A and B: 1,024 numbers here instead of 16,384.','update A, B;  W₀ stays'],
 ['Use','Merge once, W = W₀ + (α / r)BA, and run at full speed, or keep it apart to switch on and off.','W = W₀ + (α / r)·BA']];
function lr(x,y,w,h,t,on,frozen){return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" style="fill:${on?'var(--hot-soft)':'var(--bg2)'};stroke:${on?'var(--hot)':frozen?'var(--mute)':'var(--line)'};stroke-dasharray:${frozen?'4 3':'0'}"/><text x="${x+w/2}" y="${y+h/2+4}" text-anchor="middle" style="font:600 12px var(--f-body);fill:var(--ink)">${t}</text>`}
function drawLora(st){let h='';const on=i=>i===st||(st===6&&(i===1||i===2||i===0))||(st===5&&(i===1||i===2));
 h+=lr(10,60,22,150,'x',false,false);
 h+=lr(70,30,140,110,'W₀ frozen',on(0)||st===3,true);
 h+=lr(70,200,140,22,'A  4 × 128',on(1),false);
 h+=lr(240,150,22,120,'B',on(2),false);
 h+=`<circle cx="330" cy="135" r="16" style="fill:${st===3?'var(--hot-soft)':'var(--bg2)'};stroke:var(--line)"/><text x="330" y="140" text-anchor="middle" style="font:700 16px var(--f-body);fill:var(--ink)">+</text>`;
 h+=lr(380,60,22,150,'y',st===3||st===6,false);
 const L=(a,b,c,d)=>`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" style="stroke:var(--mute);stroke-width:1.5"/>`;
 h+=L(32,85,70,85)+L(32,211,70,211)+L(210,85,314,128)+L(210,211,240,211)+L(262,180,314,142)+L(346,135,380,135);
 h+=`<text x="270" y="170" style="font:12px var(--f-body);fill:var(--mute)">× α / r</text>`;
 if(st===4)h+=`<text x="270" y="290" style="font:600 12px var(--f-body);fill:var(--hot)">B = 0 at the start</text>`;
 if(st===5)h+=`<text x="70" y="290" style="font:600 12px var(--f-body);fill:var(--hot)">only A and B learn: 1,024 numbers</text>`;
 h+=`<text x="70" y="20" style="font:12px var(--f-body);fill:var(--mute)">dashed: frozen · solid: trains</text>`;return h}
AM.stepper('lorasteps',{steps:LS,draw:drawLora});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
@@CLM@@
@@LORA@@
const PR=["PILOT:\nIs motor two safe to fly?\n\nMECHANIC:\n","PILOT:\nGood morning. Can you check the rear left prop for me?\n\nMECHANIC:\n","ROMEO:\n"];
let LM=null,AD=null,pi=0,str=1,busy=false;
function esc(t){return t.replace(/&/g,'&amp;').replace(/</g,'&lt;')}
function seg(id,attr,set){document.querySelectorAll('#'+id+' button').forEach(b=>b.onclick=()=>{set(b.dataset[attr]);document.querySelectorAll('#'+id+' button').forEach(x=>x.setAttribute('aria-pressed',x===b));write()})}
async function write(){if(busy||!LM)return;busy=true;$('lgo').disabled=true;const p=PR[pi];
 const t0=performance.now();LORA.apply(LM,AD,str);const ms=performance.now()-t0;
 $('lout').innerHTML=esc(p)+'<b>…</b>';await new Promise(r=>setTimeout(r,0));
 let lg=CLM.prime(LM,p).lg,out='';
 for(let i=0;i<110;i++){let bi=0;for(let j=1;j<lg.length;j++)if(lg[j]>lg[bi])bi=j;out+=LM.chars[bi];
  lg=LM.pos>=LM.cfg.ctx?CLM.prime(LM,p+out).lg:CLM.step(LM,bi)}
 $('lout').innerHTML=esc(p)+'<b style="color:var(--hot)">'+esc(out)+'</b>';
 $('lres').innerHTML=`<div><span>Adapter strength</span><b class="num">${str}</b></div><div><span>Adapter numbers</span><b class="num">${AD.params.toLocaleString('en')}</b></div><div><span>Merge took</span><b class="num">${ms.toFixed(1)} ms</b></div>`;
 busy=false;$('lgo').disabled=false}
seg('lprompt','p',v=>pi=+v);seg('lstr','s',v=>str=+v);$('lgo').onclick=write;
Promise.all([CLM.load('../32-llm/charlm.bin'),fetch('adapter_r4.bin').then(r=>{if(!r.ok)throw new Error('adapter '+r.status);return r.arrayBuffer()})])
 .then(async([m,b])=>{LM=m;AD=await LORA.load(m,b);$('lgo').disabled=false;$('lgo').textContent='Write';write()})
 .catch(e=>{$('lgo').textContent='The model did not load';$('lout').textContent='A weight file could not be read ('+(e&&e.message||e)+'). Reload the page to try again.'});
'''
LABJS = LABJS.replace("@@CLM@@", open(os.path.join(HERE, "l32_clm.js")).read()).replace("@@LORA@@", open(os.path.join(HERE, "l34_lora.js")).read())

LESSON = dict(
    num=34, slug="34-lora", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="lora",
    title="Fine-tuning with LoRA and QLoRA", short="LoRA and QLoRA",
    lede="Teach a trained model a new job by training a tiny add-on instead of the whole model. You will build a big table from a few numbers, watch Lesson 32’s Shakespeare model learn to talk like a drone mechanic with a rank-2 adapter of about 2% of its weights, see it forget and fix that, and shrink the frozen base to 4 bits.",
    minutes=50, needs="needs Lesson 32",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-34-lora.ipynb",
    nb_note="The NumPy parts run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 5, training your own adapter, needs PyTorch, so run that one in Colab or on your own computer. Colab fetches the data files once.",
    nb_intro="Now do it yourself. The notebook builds low-rank tables, trains a LoRA adapter from scratch with gradients written by hand, merges the course’s adapter into Lesson 32’s model at any strength, squeezes the base into 4 bits, and, in PyTorch, trains an adapter of your own.",
    keyterms=[("lora", "LoRA"), ("qlora", "QLoRA"), ("matrix-rank", "rank"), ("catastrophic-forgetting", "catastrophic forgetting"), ("quantisation", "quantisation")],
    prev=("Lesson 33 · LLM engineering", "Prompts, structured output, tool calls.", "../33-llm-engineering/"),
    next=("Lesson 35 · Local inference", "llama.cpp, GGUF and the KV cache.", "../35-local-inference/"),
    next_text="Next, Lesson 35: run open models on your own machine with llama.cpp: the GGUF file format, quantised weights and the key-value cache.",
    read='<a href="../../sources/#src-raschka">Raschka, Build a Large Language Model (From Scratch)</a>, Appendix E, Parameter-efficient Finetuning with LoRA, and chapters 6 and 7 on fine-tuning for classification and for following instructions; <a href="../../sources/#src-llmeh">Labonne and Iusztin, LLM Engineer’s Handbook</a>, chapter 5, on supervised fine-tuning. The papers: <a href="https://arxiv.org/abs/2106.09685">LoRA</a> (2021) and <a href="https://arxiv.org/abs/2305.14314">QLoRA</a> (2023). The open library most people use is Hugging Face <a href="https://github.com/huggingface/peft">PEFT</a> (Apache-2.0 licence).',
)

CHEAT = dict(
    lede="LoRA trains two small tables beside each frozen weight; QLoRA does it on a 4-bit base. Prints on one sheet.",
    key_aria="LoRA: y equals W0 x plus alpha over r times B A x; numbers trained r times in plus out per matrix",
    key=[(None, "y = W₀x + (α / r)·BAx", "LoRA layer", "W₀ frozen, B starts at 0"), ("cost", "r × (in + out) per matrix", "Adapter size", "vs in × out")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Freeze the model; learn a low-rank change BA for each weight. <a href="../../../glossary/#lora">LoRA</a> trains a small share of the numbers (2.4% at rank 2 on the course model, under 1% at rank 8 on Qwen3-0.6B), can be merged for full speed or switched off to get the original back. <a href="../../../glossary/#qlora">QLoRA</a> keeps the frozen base in 4 bits.</p>'),
     dict(h="Measured (300 steps)", body=f'<table><tr><td>full, 800,000</td><td class="eq">{act("full")}</td></tr><tr><td>rank 1, 9,760</td><td class="eq">{act("r1")}</td></tr><tr><td>rank 2, 19,520</td><td class="eq">{act("r2")}</td></tr><tr><td>QLoRA rank 8</td><td class="eq">{act("q4r8")}</td></tr></table><p class="small">Right actions on the drone task.</p>'),
     dict(h="Forgetting", body=f'<table><tr><td>Shakespeare loss before</td><td class="eq">{f3(R["base"]["shake"])}</td></tr><tr><td>after, drone only</td><td class="eq">{f3(R["r4"]["after_shake"])}</td></tr><tr><td>after, a quarter old text</td><td class="eq">{f3(R["r4mix"]["after_shake"])}</td></tr><tr><td>adapter switched off</td><td class="eq">{f3(R["base"]["shake"])}</td></tr></table>'),
     dict(h="Qwen3-0.6B, counted", body='<table><tr><td>weights</td><td class="eq">596 M</td></tr><tr><td>rank-8 LoRA, all matrices</td><td class="eq">5.0 M</td></tr><tr><td>gradients + AdamW, full</td><td class="eq">7.2 GB</td></tr><tr><td>gradients + AdamW, LoRA</td><td class="eq">61 MB</td></tr></table>'),
     dict(h="Checklist", body='<ul><li>Test the old skills too, not only the new job.</li><li>Mix some general data in.</li><li>Rank 2 to 16 is plenty to start.</li><li>Keep adapters apart to swap them.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>A = randn(r, d_in) / sqrt(d_in); B = zeros(d_out, r)     # W0 frozen\ny = W0 @ x + (alpha / r) * B @ (A @ x)                    # train A and B only\nW = W0 + (alpha / r) * B @ A                              # merge for use</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 4 are plain NumPy and run in the browser lab; "
          "section 5 trains your own adapter and needs PyTorch (Colab or your own computer). It uses Lesson 32’s model and the course’s drone adapter from <code>data/</code>.")

NOTEBOOK = [
 ("md", "## 0. Setup: Lesson 32's model\n\nLoads the model, the course's rank-4 drone adapter and the unseen drone text, and measures the untouched model. `BASE` holds the original weights and is never changed; `W` is what the model runs with."),
 ("code", NB("c1")),
 ("md", "## 1. Low rank, by hand\n\nA column times a row builds a whole table from a few numbers."),
 ("code", NB("c2")),
 ("md", "The shapes of every matrix in one Qwen3-0.6B layer, from its `config.json`, and the model's total size."),
 ("code", NB("c3")),
]
NOTEBOOK += your_turn(1, "count an adapter",
    "Each adapted (out, in) matrix gets A, r × in, and B, out × r. Complete `lora_count` to add up the numbers for one layer.",
    NB("yt1"), NB("yt1c"), NB("yt1a"))
NOTEBOOK += [
 ("md", "## 2. LoRA from scratch\n\nA frozen 8 × 8 weight, a new task that needs a rank-2 change, and an adapter trained by gradient descent with the gradients written out by hand. Watch that W0 never changes."),
 ("code", NB("c4")),
 ("md", "## 3. The course's adapter at any strength\n\nThe adapter in `data/` was trained for 300 steps on drone dialogue (rank 4, every matrix of every block)."),
]
NOTEBOOK += your_turn(2, "merge an adapter",
    "Write `merge`, the weight the adapted model runs with: the frozen W0 plus strength times scale times B A.",
    NB("yt2"), NB("yt2c"), NB("yt2a"))
NOTEBOOK += [
 ("code", NB("c5")),
 ("md", "Strength 0 is the original; 1 is the trained adapter. The losses use eight 128-character windows, so they are close to, not equal to, the page's."),
 ("code", NB("c6")),
 ("md", "## 4. QLoRA's base: 4 bits per weight"),
]
NOTEBOOK += your_turn(3, "4-bit rounding",
    "Each group of 32 weights in a row shares one scale, its largest size divided by 7. Fill in the line that turns weights into whole numbers from -8 to 7.",
    NB("yt3"), NB("yt3c"), NB("yt3a"))
NOTEBOOK += [
 ("md", "Now the whole base in 4 bits, then the adapter placed on top. (QLoRA proper trains the adapter on the 4-bit base; the page's table has that run.)"),
 ("code", NB("c9")),
 ("md", "## 5. Train your own adapter (needs PyTorch)\n\nThe same model in PyTorch, with W0 frozen and an A, B pair beside each matrix. 150 steps take about half a minute on a laptop CPU. Skip this cell in the browser lab."),
 ("code", NB("c8")),
 ("md", "## 6. Edge corner: what training needs, counted\n\nGradients plus AdamW's two running averages, 4 bytes each, for every trained number; the weights and activations come on top."),
 ("code", NB("c7")),
 ("md", "## Try changing this\n\n- In section 2, make the true change rank 3 but keep r = 2. How low does the error go now?\n- In section 3, try strength 1.5. Does more adapter mean better drone answers?\n- In section 5, train rank 1 instead of 4, then put your adapter into `apply_adapter` and write a drone answer."),
]
F = "../lessons/34-lora/"
TERMS = [
 dict(id="lora", name="LoRA", also="low-rank adaptation, adapter", defn="Fine-tuning that freezes a model’s weights and trains, beside each chosen weight matrix, two small tables B and A whose product is a low-rank change: y = W₀x + (α / r)·BAx. The change can be merged into the weight or kept apart and switched off.",
      phys=f"Lesson 32’s model learned drone-maintenance answers with a rank-2 adapter of 19,520 numbers, 2.4% of its weights; switched off, the original came back exactly.", first=(F + "#lora", "Lesson 34 · 3 How LoRA works"), rel=["qlora", "matrix-rank", "catastrophic-forgetting"]),
 dict(id="qlora", name="QLoRA", also="quantised LoRA", defn="LoRA trained on top of a base model stored in 4 bits per weight. The base stays frozen and quantised; gradients flow through it into a full-precision adapter.",
      phys=f"On the course model, rank 8 on a 4-bit base reached drone loss {f3(R['q4r8']['after_drone'])}, against {f3(R['r8']['after_drone'])} on the full-precision base. The paper fine-tuned a 65-billion model on one 48 GB GPU.", first=(F + "#qlora", "Lesson 34 · 7 QLoRA"), rel=["lora", "quantisation"]),
 dict(id="matrix-rank", name="Rank (of a matrix)", also="matrix rank, low rank", defn="The number of independent directions in a matrix’s rows. A column times a row has rank 1; a sum of r such products has rank at most r, and needs only r × (rows + columns) numbers.",
      phys="A 128 × 128 change at rank 4 needs 1,024 numbers instead of 16,384.", first=(F + "#lowrank", "Lesson 34 · 2 Low rank"), rel=["lora", "matrix"]),
 dict(id="catastrophic-forgetting", name="Catastrophic forgetting", also="forgetting", defn="Losing an old skill while training on a new task, because the same weights are pushed to serve only the new data.",
      phys=f"Trained only on drone dialogue, the Shakespeare model’s loss on the plays went from {f3(R['base']['shake'])} to {f3(R['r4']['after_shake'])}; with a quarter of each batch from the plays it stayed at {f3(R['r4mix']['after_shake'])}.", first=(F + "#forget", "Lesson 34 · 6 Forgetting"), rel=["lora", "qlora"]),
]
