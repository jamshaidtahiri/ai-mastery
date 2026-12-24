"""Paper walk-through · Attention Is All You Need (Vaswani et al., 2017), with Lesson 31.
Every figure below was read in arXiv 1706.03762 v7 (see the working notes, "Stage 6 facts checked at source"):
base N 6, d_model 512, d_ff 2048, h 8, d_k = d_v 64, dropout 0.1, label smoothing 0.1, 100K steps, 65M parameters; big d 1024, d_ff 4096, h 16, dropout 0.3, 300K steps, 213M.
Test BLEU EN-DE 27.3 base, 28.4 big; EN-FR 38.1 base, 41.8 big in Table 2 (the text of 6.1 says 41.0). Training cost 3.3e18 and 2.3e19 FLOPs.
8 P100 GPUs; base 0.4 s a step, about 12 hours; big 1.0 s a step, 3.5 days. lr = d^-0.5 min(step^-0.5, step warm^-1.5), warm 4000; Adam 0.9, 0.98, 1e-9.
WMT 2014 EN-DE 4.5 million sentence pairs, byte-pair encoding of about 37,000 shared tokens; EN-FR 36 million, 32,000 word pieces. Batches of about 25,000 source and 25,000 target tokens.
Embeddings shared with the pre-softmax layer and multiplied by sqrt(d_model). Beam 4, length penalty 0.6. Learned positions: dev BLEU 25.7 against 25.8. One head: 0.9 BLEU worse.
Worked: lr at step 4000 for d 512 = 512^-0.5 x 4000^-0.5 = 0.000699; at 16,000 half that, 0.000349.
Re-implementation (course machine, PyTorch 2.16 CPU, 1 thread): see RESULT below."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox, your_turn

G = "../../glossary/#"
L31 = "../../lessons/31-transformer/"
# Results from /home/user/s6/p31nb.log (one run, seed 0).

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2017", body=f'''
  <p>In 2017 the best translation systems were recurrent networks with attention added on top (Lessons 27 and 28). They read a sentence one word after another, so training could not use a big computer’s parallel power well, and long sentences still strained their memory.</p>
  <p>The paper, by eight authors then mostly at Google, asked a sharp question: what if attention did all the work and the recurrence was dropped? Its title is its answer. The model it proposed, the Transformer, trained faster than the recurrent systems and translated better. Almost every language model since is built from its block.</p>
  <h3>How to read it</h3>
  <p>The paper is 15 pages. Read the abstract, then section 3 (the model) with Figure 1 open beside it, then Table 3 (what each choice is worth). Section 5 (training) and Table 2 (results) come last. This page follows that order.</p>
'''))

S.append(dict(id="model", toc="The model", h2="Section 3: the model in one picture", body=f'''
  <p>Figure 1 shows two stacks. The <b>encoder</b> reads the source sentence: six identical blocks, each with self-attention and a feed-forward network. The <b>decoder</b> writes the translation one word at a time: six blocks, each with masked self-attention over the words written so far, then cross-attention that looks at the encoder’s output, then a feed-forward network.</p>
  <p>Around every sub-layer sits a residual connection followed by LayerNorm: LayerNorm(x + Sublayer(x)). That is the post-norm block of <a href="{L31}#block">Lesson 31</a>. The base model’s sizes:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>setting</th><th>base</th><th>big</th></tr></thead><tbody>
   <tr><td>blocks in each stack, N</td><td>6</td><td>6</td></tr>
   <tr><td>width, d<sub>model</sub></td><td>512</td><td>1,024</td></tr>
   <tr><td>feed-forward width, d<sub>ff</sub></td><td>2,048</td><td>4,096</td></tr>
   <tr><td>heads, h (each d<sub>k</sub> = d<sub>model</sub> ÷ h)</td><td>8 (64 each)</td><td>16 (64 each)</td></tr>
   <tr><td>dropout</td><td>0.1</td><td>0.3</td></tr>
   <tr><td>parameters</td><td>65 million</td><td>213 million</td></tr>
  </tbody></table></div>
  <p>One detail saves weights: the input embeddings of both languages and the final layer that picks the next word share one matrix, and the embeddings are multiplied by √d<sub>model</sub> before the positions are added.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="attention", toc="Attention, three ways", h2="Sections 3.2 and 3.3: attention, used three ways", body=f'''
  <p>Section 3.2 defines scaled dot-product attention, softmax(QKᵀ ÷ √d<sub>k</sub>) V, exactly as in <a href="../../lessons/28-attention/#scale">Lesson 28</a>. Its footnote gives the reason for √d<sub>k</sub>: if the numbers in q and k are random with spread 1, their dot product has a spread of √d<sub>k</sub>, which pushes softmax into regions with tiny slopes. Multi-head attention runs h of these on slices of 64 numbers and joins them.</p>
  <p>Section 3.2.3 lists the three places attention appears, worth knowing because later models keep only some of them:</p>
  <ul>
   <li><b>Encoder self-attention:</b> every source word looks at every source word, with no mask.</li>
   <li><b>Decoder self-attention:</b> every target word looks at earlier target words only, with the causal mask. Today’s chat models are a stack of just this.</li>
   <li><b>Cross-attention:</b> queries come from the decoder, keys and values from the encoder’s output. This is how each written word finds the source words it translates.</li>
  </ul>
  <p>Table 1 compares the cost per layer. Self-attention does work that grows with n² (every pair of positions), a recurrent layer with n, but self-attention needs only one step to connect any two positions where a recurrent layer needs n steps.</p>
'''))

S.append(dict(id="positions", toc="Positions", h2="Section 3.5: positions from sines and cosines", body=f'''
  <p>With no recurrence, the model has no idea of order, so the paper adds a <a href="{G}positional-encoding">positional encoding</a> to each embedding: for position pos and pair i, sin(pos ÷ 10000<sup>2i/d</sup>) and cos(pos ÷ 10000<sup>2i/d</sup>). Pair 0 changes fastest, the last pair very slowly, like the hands of a clock with many speeds.</p>
  <p>The authors also tried learned position vectors (Table 3, row E): development BLEU 25.7 against 25.8 for the sines. They kept the sines in the hope that the model could handle sentences longer than any it trained on. In practice that hope was only partly met, and <a href="{L31}#rope">RoPE</a>, which you met in Lesson 31, replaced both in most open models.</p>
'''))

S.append(dict(id="training", toc="Training", h2="Section 5: how it was trained", body=f'''
  <ul>
   <li><b>Data:</b> WMT 2014 English–German, about 4.5 million sentence pairs, split into about 37,000 shared byte-pair tokens. English–French: 36 million pairs and 32,000 word pieces.</li>
   <li><b>Batches:</b> sentences of similar length grouped together, about 25,000 source and 25,000 target tokens per batch.</li>
   <li><b>Hardware:</b> one machine with 8 P100 GPUs. Base model: 100,000 steps at 0.4 seconds each, about 12 hours. Big model: 300,000 steps at 1.0 second, 3.5 days.</li>
   <li><b>Optimiser:</b> Adam with β₁ 0.9, β₂ 0.98 and ε 10⁻⁹, and a learning rate that warms up and then decays.</li>
   <li><b>Regularisation:</b> dropout 0.1 on every sub-layer output and on the embeddings, and <a href="{G}label-smoothing">label smoothing</a> 0.1.</li>
  </ul>
  <h3>Worked example: the warm-up schedule</h3>
  <p>The learning rate is d<sub>model</sub><sup>−0.5</sup> × min(step<sup>−0.5</sup>, step × 4000<sup>−1.5</sup>). It rises in a straight line for 4,000 steps, then falls with 1 ÷ √step.</p>
  <ul>
   <li>At step 4,000, with d<sub>model</sub> = 512: 512<sup>−0.5</sup> × 4000<sup>−0.5</sup> = 0.0442 × 0.0158 = 0.000699, the peak.</li>
   <li>At step 16,000, four times later, it is half that: 0.000349.</li>
  </ul>
  <p>The warm-up mattered for the post-norm block: starting at full speed, a stack of post-norm blocks often fails to train. Today’s pre-norm blocks are far less fussy, which is one reason they took over.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="results", toc="Results", h2="Table 2 and Table 3: what it achieved, and what each part is worth", body='''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>model</th><th>English–German BLEU</th><th>English–French BLEU</th><th>training cost</th></tr></thead><tbody>
   <tr><td>Transformer, base</td><td>27.3</td><td>38.1</td><td>3.3 × 10¹⁸ operations</td></tr>
   <tr><td>Transformer, big</td><td>28.4</td><td>41.8</td><td>2.3 × 10¹⁹ operations</td></tr>
  </tbody></table></div>
  <p>BLEU counts how many short runs of words match human translations; a gain of 1 is a clear improvement. The big model beat every earlier system on English–German, including ensembles of several models, at a fraction of their training cost. One small trap for careful readers: Table 2 gives 41.8 for the big English–French model while the text of section 6.1 says 41.0.</p>
  <p>Table 3 is the most useful part for a builder. Changing one thing at a time on the base model, development BLEU fell by 0.9 with a single head instead of eight, fell when the key width d<sub>k</sub> shrank, and barely moved when sines were swapped for learned positions. Bigger models and dropout helped.</p>
'''))

S.append(dict(id="since", toc="Since 2017", h2="What changed since", body=f'''
  <p>The block survived; its parts did not. Lesson 31’s <a href="{L31}#now">then and now</a> section covers each swap: pre-norm RMSNorm, RoPE, SwiGLU, grouped-query attention, QK-norm and mixture of experts. The two-stack shape also split. Language models kept only the decoder, readers such as BERT kept only the encoder, and translation and speech models such as Whisper still use both.</p>
  <p>The paper’s weakest point is the one Table 1 shows: attention’s cost grows with n². Much of the work since, from the KV cache (Lesson 35) to the hybrid models of Lesson 31, is about living with it on real machines.</p>
'''))

S.append(dict(id="reimpl", toc="Re-implementation", h2="Re-implement it: a tiny translator", body=f'''
  <p>The notebook builds the paper’s model at toy size, with the paper’s choices: encoder and decoder stacks of post-norm blocks, sine positions, embeddings multiplied by √d and shared with the output layer, label smoothing 0.1, Adam with β₂ 0.98 and the warm-up schedule. The “languages” are English number words and digits: “three hundred forty two” becomes “342”. That keeps the data inside the notebook and the training on a laptop processor.</p>
  <p>On the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, PyTorch 2.16 on the processor, one thread), the model has 236,288 weights: two encoder and two decoder blocks, width 64, 4 heads. It trained on 9,000 numbers from 0 to 9,999 in batches of 64, and was tested on the 1,000 numbers it never saw, counting a number right only if every digit came out right:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>step</th><th>500</th><th>1,000</th><th>1,500</th><th>2,000</th><th>2,500</th><th>3,000</th></tr></thead><tbody>
   <tr><td>unseen numbers right</td><td>45.8%</td><td>94.1%</td><td>97.7%</td><td>99.9%</td><td>99.7%</td><td>99.4%</td></tr>
   <tr><td>time so far</td><td>16 s</td><td>33 s</td><td>48 s</td><td>64 s</td><td>80 s</td><td>100 s</td></tr>
  </tbody></table></div>
  <p>One run, so the small dip after step 2,000 is noise you may or may not see. At the end “four thousand ninety six” came out as “4096” and “nine thousand one” as “9001”. The training loss stopped near 0.54 and never reached zero, and that is the label smoothing at work: with 0.1 spread over the 13 output symbols, even a model that is always right cannot score below about 0.537.</p>
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem in 2017 and how to read the paper", ["problem"]),
         ("The model", "Sections 2–4 · the two stacks, attention three ways, positions", ["model", "attention", "positions"]),
         ("Training and results", "Sections 5–7 · training, results, what changed since", ["training", "results", "since"]),
         ("Build it", "Section 8, the quiz, then the notebook", ["reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In the paper’s base model, how many numbers does each of the 8 heads work in?", ["512", "64", "8", "2,048"], 1, "d_k = d_model ÷ h = 512 ÷ 8.",
   ["That is the whole width.", None, "That is the number of heads.", "That is the feed-forward width."]],
  ["Which matrix does the paper share with the final layer that picks the next word?", ["The query weights", "The embedding table", "The feed-forward weights", "No matrix at all"], 1, "The token embeddings and the pre-softmax layer share one matrix, and the embeddings are scaled by √d_model.",
   ["Attention weights are not shared.", None, "Those belong to each block.", "Sharing saves weights here."]],
 ],
 "q2": [
  ["With the paper’s schedule, when is the learning rate highest?", ["At step 1", "At step 4,000", "At step 100,000", "It stays constant"], 1, "It rises for 4,000 warm-up steps, then falls with 1 ÷ √step.",
   ["It starts near zero.", None, "By then it has fallen a lot.", "It warms up, then decays."]],
  ["What does label smoothing 0.1 do?", ["Drops 10% of the words", "Gives wrong words a little target", "Shrinks the learning rate by 10% each step", "Removes 10% of the data"], 1, "The target puts 0.9 on the right word and spreads 0.1 over the rest, so the model is less overconfident.",
   ["That would be dropout on words.", None, "The schedule sets the learning rate.", "All the data is used."]],
 ],
 "final": [
  ["What did the Transformer remove from the best 2017 translators?", ["Attention between words", "The recurrence", "The decoder", "Word embeddings"], 1, "It kept attention and dropped the step-by-step recurrent layers, so training could run in parallel.",
   ["Attention became the whole model.", None, "It kept a decoder.", "It kept embeddings."]],
  ["In the decoder, what does cross-attention look at?", ["Only the earlier target words", "The encoder’s output", "The positional encodings", "The next word in the target"], 1, "Queries come from the decoder; keys and values come from the encoder’s output over the source sentence.",
   ["That is masked self-attention.", None, "Positions are added to the inputs.", "The next word is hidden by the mask."]],
  ["Why does the paper divide scores by √d_k?", ["To save memory inside each attention head", "Large dot products saturate softmax", "To make all scores positive", "To match the number of heads"], 1, "For random vectors the dot product’s spread grows like √d_k, which pushes softmax where its slopes are tiny.",
   ["Memory is unchanged.", None, "Scores can be negative.", "It is about width, not heads."]],
  ["Learned position vectors against the paper’s sines: what did Table 3 show?", ["Learned ones were far worse", "Nearly the same: 25.7 against 25.8", "Sines failed to train at all", "Learned ones were far better"], 1, "Development BLEU 25.7 with learned positions against 25.8 with sines.",
   ["The gap was 0.1 BLEU.", None, "Both trained.", "The gap was 0.1 BLEU."]],
  ["The base model trained on 8 P100 GPUs for about how long?", ["Ten minutes", "About 12 hours", "About three weeks", "Six months"], 1, "100,000 steps at 0.4 seconds each; the big model took 3.5 days.",
   ["Far too short.", None, "The big model took 3.5 days.", "Far too long."]],
  ["What test BLEU did the big model reach on English–German?", ["27.3", "28.4", "41.8", "38.1"], 1, "Table 2: 28.4, above earlier ensembles.",
   ["That is the base model.", None, "That is English–French.", "That is the base model on English–French."]],
  ["Which change cost 0.9 development BLEU in Table 3?", ["Doubling the width of every layer", "One head instead of eight", "Learned positions", "More dropout"], 1, "Single-head attention gave 24.9 development BLEU against 25.8 for the base model’s eight heads.",
   ["Bigger models helped.", None, "That cost 0.1.", "Dropout helped."]],
  ["Which part of the 2017 block do today’s open language models still keep?", ["Post-norm LayerNorm", "Residuals around attention and FFN", "Sine positions added to inputs", "A separate encoder stack"], 1, "The residual-wrapped attention and feed-forward halves remain; the norms, positions and the encoder were replaced or dropped.",
   ["Pre-norm RMSNorm replaced it.", None, "RoPE replaced them in most.", "Language models are decoder-only."]],
 ],
}

LESSON = dict(
    num=31, slug="attention-is-all-you-need", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="transformer",
    title="Attention Is All You Need (2017)", short="Attention Is All You Need",
    lede="The 2017 paper that every language model descends from, read section by section: the problem it solved, the two stacks of blocks, attention used three ways, positions from sines, how it was trained, what each part was worth, and what changed since. Then re-implement it at toy size.",
    minutes=40, needs="read after Lesson 31",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-attention-is-all-you-need.ipynb", browser=False,
    nb_note="This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. It needs no internet: the data is made inside the notebook. Training takes about two minutes on one laptop processor thread.",
    pip="torch numpy matplotlib ipywidgets jupyterlab",
    nb_intro="Rebuild the paper’s model at toy size in PyTorch, with its own choices: post-norm encoder and decoder, sine positions, shared embeddings, label smoothing and the warm-up schedule, trained to turn English number words into digits.",
    keyterms=[("transformer-block", "transformer block"), ("positional-encoding", "positional encoding"), ("multi-head-attention", "multi-head attention"), ("label-smoothing", "label smoothing"), ("cross-attention", "cross-attention")],
    prev=None,
    next=("Lesson 31 · The transformer block", "Back to the lesson this paper belongs to.", "../../lessons/31-transformer/"),
    next_text="Back to Lesson 31, or on to Lesson 32, where these blocks become a language model.",
    read='Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>, NeurIPS 2017 (arXiv 1706.03762, read here in version 7). Free to read.',
)

NB_TOP = ("This notebook re-implements the paper at toy size. It needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. "
          "Training takes a few minutes on a laptop processor and needs no internet: the data is made inside the notebook.")

NOTEBOOK = [('md', '## 1. The data: number words to digits\n\nEvery number from 0 to 9,999, written in English words, paired with its digits. 1,000 numbers are kept back to test on; the model never trains on them.'), ('code', 'try:\n    import torch\nexcept ImportError:\n    raise SystemExit("This notebook needs PyTorch. Open it in Colab, or install PyTorch on your computer.")\nimport math, random, time, torch, torch.nn as nn, torch.nn.functional as F\ntorch.set_num_threads(1); torch.manual_seed(0); random.seed(0)\nONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()\nTENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()\ndef words(n):\n    if n < 20: return [ONES[n]]\n    if n < 100: return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])\n    if n < 1000: return [ONES[n // 100], "hundred"] + (words(n % 100) if n % 100 else [])\n    return words(n // 1000) + ["thousand"] + (words(n % 1000) if n % 1000 else [])\nSRC = ["<pad>"] + sorted(set(ONES + TENS[2:] + ["hundred", "thousand"]))\nTGT = ["<pad>", "<s>", "</s>"] + list("0123456789")\nsi = {w: i for i, w in enumerate(SRC)}; ti = {c: i for i, c in enumerate(TGT)}\nnums = list(range(10000)); random.shuffle(nums); test_n, train_n = nums[:1000], nums[1000:]\ndef batch(ns):\n    s = [[si[w] for w in words(n)] for n in ns]; t = [[1] + [ti[c] for c in str(n)] + [2] for n in ns]\n    S = torch.zeros(len(ns), max(map(len, s)), dtype=torch.long); T = torch.zeros(len(ns), max(map(len, t)), dtype=torch.long)\n    for i, (a, b) in enumerate(zip(s, t)): S[i, :len(a)] = torch.tensor(a); T[i, :len(b)] = torch.tensor(b)\n    return S, T\nprint(words(4096), \'->\', \'4096\'); print(len(SRC), \'source words,\', len(TGT), \'target symbols\')'), ('md', "## 2. The paper's parts: sine positions, attention, post-norm blocks\n\nOne `MHA` class serves all three uses of attention in the paper: encoder self-attention, masked decoder self-attention, and cross-attention, where the queries come from the decoder and the keys and values from the encoder's output."), ('code', 'def sinusoids(n, d):\n    pos = torch.arange(n)[:, None].float(); i = torch.arange(0, d, 2).float()\n    pe = torch.zeros(n, d); pe[:, 0::2] = torch.sin(pos / 10000 ** (i / d)); pe[:, 1::2] = torch.cos(pos / 10000 ** (i / d)); return pe\nclass MHA(nn.Module):\n    def __init__(s, d, h): super().__init__(); s.h = h; s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))\n    def forward(s, x, mem, mask):\n        B, T, D = x.shape; M = mem.shape[1]; dh = D // s.h\n        q = s.q(x).view(B, T, s.h, dh).transpose(1, 2); k = s.k(mem).view(B, M, s.h, dh).transpose(1, 2); v = s.v(mem).view(B, M, s.h, dh).transpose(1, 2)\n        a = (q @ k.transpose(-1, -2) / math.sqrt(dh)).masked_fill(~mask, float("-inf")).softmax(-1)\n        return s.o((a @ v).transpose(1, 2).reshape(B, T, D))\nclass Enc(nn.Module):   # post-norm, as in the paper\n    def __init__(s, d, h, ff, p): super().__init__(); s.att = MHA(d, h); s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d)); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.dr = nn.Dropout(p)\n    def forward(s, x, m): x = s.n1(x + s.dr(s.att(x, x, m))); return s.n2(x + s.dr(s.ff(x)))\nclass Dec(nn.Module):\n    def __init__(s, d, h, ff, p): super().__init__(); s.sa, s.ca = MHA(d, h), MHA(d, h); s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d)); s.n1, s.n2, s.n3 = (nn.LayerNorm(d) for _ in range(3)); s.dr = nn.Dropout(p)\n    def forward(s, y, mem, ym, mm): y = s.n1(y + s.dr(s.sa(y, y, ym))); y = s.n2(y + s.dr(s.ca(y, mem, mm))); return s.n3(y + s.dr(s.ff(y)))'), ('md', '## 3. The whole model\n\nEmbeddings are multiplied by √d and have positions added; the output layer reuses the target embedding table, as in section 3.4 of the paper.'), ('code', 'class Transformer(nn.Module):\n    def __init__(s, d=64, h=4, ff=256, N=2, p=0.1):\n        super().__init__(); s.d = d\n        s.se, s.te = nn.Embedding(len(SRC), d), nn.Embedding(len(TGT), d)\n        s.register_buffer("pe", sinusoids(64, d)); s.dr = nn.Dropout(p)\n        s.enc = nn.ModuleList(Enc(d, h, ff, p) for _ in range(N)); s.dec = nn.ModuleList(Dec(d, h, ff, p) for _ in range(N))\n    def embed(s, e, x): return s.dr(e(x) * math.sqrt(s.d) + s.pe[: x.shape[1]])         # x sqrt(d), plus positions\n    def encode(s, S):\n        mm = (S != 0)[:, None, None, :]; m = s.embed(s.se, S)\n        for l in s.enc: m = l(m, mm)\n        return m, mm\n    def decode(s, T, m, mm):\n        n = T.shape[1]; ym = (T != 0)[:, None, None, :] & torch.ones(n, n, dtype=torch.bool).tril()\n        y = s.embed(s.te, T)\n        for l in s.dec: y = l(y, m, ym, mm)\n        return y @ s.te.weight.T                             # output layer shares the target embedding, as in the paper\n    def forward(s, S, T): m, mm = s.encode(S); return s.decode(T, m, mm)'), ('md', "## 4. Train with the paper's recipe\n\nAdam with β₂ = 0.98 and ε = 10⁻⁹, the warm-up schedule (400 steps here instead of 4,000, because the run is short), dropout 0.1 and label smoothing 0.1. About 100 seconds on one processor thread on the course machine."), ('code', '@torch.no_grad()\ndef greedy(net, S, maxlen=7):\n    net.eval(); m, mm = net.encode(S); T = torch.ones(len(S), 1, dtype=torch.long)\n    for _ in range(maxlen): T = torch.cat([T, net.decode(T, m, mm)[:, -1].argmax(-1, keepdim=True)], 1)\n    out = []\n    for row in T[:, 1:].tolist(): out.append("".join(TGT[i] for i in row).split("</s>")[0])\n    net.train(); return out\nnet = Transformer(); print("parameters", sum(p.numel() for p in net.parameters()))\nwarm, d = 400, 64\nopt = torch.optim.Adam(net.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)\nsched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: d ** -0.5 * min((t + 1) ** -0.5, (t + 1) * warm ** -1.5))\nt0 = time.time()\nfor step in range(1, 3001):\n    S, T = batch(random.sample(train_n, 64))\n    logits = net(S, T[:, :-1])\n    loss = F.cross_entropy(logits.reshape(-1, len(TGT)), T[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.1)\n    opt.zero_grad(); loss.backward(); opt.step(); sched.step()\n    if step % 500 == 0:\n        S, _ = batch(test_n); pred = greedy(net, S)\n        acc = sum(p == str(n) for p, n in zip(pred, test_n)) / len(test_n)\n        print(f"step {step}: loss {loss.item():.3f}, test numbers right {acc:.1%}, {time.time() - t0:.0f} s", flush=True)\nS, _ = batch([7, 15, 342, 9001, 4096]); print(list(zip([" ".join(words(n)) for n in [7, 15, 342, 9001, 4096]], greedy(net, S))))\n'), ('md', '## Try changing this\n\n- Set `label_smoothing=0.0`. Where does the loss stop now, and is the test score any different?\n- Replace `sinusoids` in the model with a learned table: `s.pe = nn.Parameter(torch.zeros(64, d))`. The paper found it made almost no difference; do you?\n- Set `warm = 1` so there is no warm-up. Does training still settle?')]
TERMS = [
 dict(id="label-smoothing", name="Label smoothing", also="smoothed targets", defn="Training against a target that puts most of the probability on the right answer and spreads a little over all the others, which keeps a model from becoming overconfident.",
      phys="With smoothing 0.1 the right word gets 0.9 and the rest share 0.1; Attention Is All You Need used it.", first=("../papers/attention-is-all-you-need/#training", "Paper · Attention Is All You Need, training"), rel=["cross-entropy"]),
 dict(id="cross-attention", name="Cross-attention", also="encoder-decoder attention", defn="Attention in which the queries come from one sequence and the keys and values from another, such as a decoder’s words looking at an encoder’s reading of the source sentence.",
      phys="In a translator, each written word uses cross-attention to find the source words it translates.", first=("../papers/attention-is-all-you-need/#attention", "Paper · Attention Is All You Need, attention three ways"), rel=["attention", "self-attention"]),
]
