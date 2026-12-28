"""Paper walk-through · ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction (Santhanam, Khattab, Saad-Falcon,
Potts and Zaharia, NAACL 2022), with Lesson 55.
Read in arXiv 2112.01488 (ar5iv HTML), 25 Dec 2026: state-of-the-art quality within and outside the training domain while reducing late
interaction's space footprint by 6-10x; residual representation (nearest centroid ID plus residual quantised to one or two bits a dimension;
n = 128: 4 bytes for the centroid ID and 16 or 32 bytes of residual, 20 or 36 bytes a vector; ColBERT uses 256-byte vectors at 16-bit);
MS MARCO index 154 GiB for ColBERT, 16 GiB at 1 bit or 25 GiB at 2 bits for ColBERTv2 including 4.5 GiB of inverted list; a typical
single-vector model a little over 25 GiB. Denoised supervision: hard negatives retrieved with ColBERT and scored by a 22M-parameter MiniLM
cross-encoder; 64-passage tuples; KL-divergence distillation; in-batch negatives; repeated once. MS MARCO dev MRR@10 39.7 (ColBERT 36.0).
LoTTE: 12 test sets from StackExchange in five domains, search queries from GooAQ, forum queries from post titles, Success@5. Highest quality
on 22 of 28 out-of-domain tests; against SPLADEv2 on BEIR: 6 wins, 2 ties, 5 losses. Limitations: English only; trained on MS MARCO.
Re-implementation (course machine, NumPy, /home/user/s9/p55/exp.py = p55_ref.py): the course's LSA word vectors as token vectors (31,628),
256 centres, residuals at 0, 1 and 2 bits; results in p55_results.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "p55_results.json")))
G = "../../glossary/#"
L55 = "../../lessons/55-rewrite-rerank/"
def pc(v): return f"{v * 100:.0f}%"

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2021", body=f'''
  <p>ColBERT (Khattab and Zaharia, 2020) had shown that <a href="{G}late-interaction">late interaction</a>, one vector per token and MaxSim at search time (<a href="{L55}#late">Lesson 55</a>), ranks passages better than a single vector per passage and far faster than a cross-encoder. Its weakness was size: a vector for every token of every passage. For the MS MARCO collection of passages, the paper reports, ColBERT’s index needs 154 GiB.</p>
  <p>ColBERTv2, by Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts and Matei Zaharia, fixes the size and improves the quality at the same time. In the abstract’s words, it establishes “state-of-the-art quality within and outside the training domain” while cutting late interaction’s space footprint by 6 to 10 times.</p>
  <h3>How to read it</h3>
  <p>Read the abstract and the introduction, then section 3: 3.2 (supervision) and 3.3 (representation) are the two ideas. Section 4 introduces a new benchmark, LoTTE; section 5 has the results. Skim the tables; the index sizes are in section 5.3.</p>
'''))

S.append(dict(id="residual", toc="Residual compression", h2="Section 3.3: a centre and a small correction", body=f'''
  <p>The observation behind the compression: token vectors cluster. The vectors for one word in its different sentences sit close together, so most of a vector’s information is “which cluster”, and only a little is “where inside it”. ColBERTv2 therefore:</p>
  <ol>
   <li>runs k-means over a sample of token vectors to find centres;</li>
   <li>stores each token vector as the number of its nearest centre plus the residual, the difference between the vector and that centre;</li>
   <li>rounds every number of the residual to one or two bits.</li>
  </ol>
  <p>With 128 numbers per vector the paper uses 4 bytes for the centre number and 16 or 32 bytes for the residual: 20 or 36 bytes, against 256 bytes for ColBERT’s 16-bit vectors. The MS MARCO index falls from 154 GiB to 16 GiB at 1 bit or 25 GiB at 2 bits, including 4.5 GiB for the list that says which passages use each centre. The paper notes that a typical single-vector model on the same collection needs “a little over 25 GiBs”, so late interaction no longer costs more storage than its simpler rival.</p>
  <p>It is the same trick as describing a house as “number 14 on Mall Road, then two doors left”: the street does most of the work, and the small correction is cheap to write down.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="supervision", toc="Denoised supervision", h2="Section 3.2: training on better examples", body='''
  <p>A retriever learns from questions paired with a right passage and some wrong ones, the negatives. Random wrong passages are too easy; the model learns more from hard negatives, passages that look relevant but are not. The original ColBERT took its negatives from BM25. ColBERTv2 instead:</p>
  <ul>
   <li>retrieves candidates for each training question with a ColBERT model, so the negatives are hard for this kind of model;</li>
   <li>scores them with a cross-encoder (a 22-million-parameter MiniLM), the slow, careful model of Lesson 55;</li>
   <li>trains ColBERTv2 on groups of 64 passages per question to match the cross-encoder’s scores, using a KL-divergence loss (Lesson 6): the student copies the teacher’s whole ranking, not only which passage is right;</li>
   <li>adds in-batch negatives, then repeats the whole procedure once with the improved model.</li>
  </ul>
  <p>“Denoised” refers to the teacher: labels in MS MARCO are sparse, and many unlabelled passages are actually relevant. Letting a strong cross-encoder score the candidates corrects some of those false negatives. It is the distillation idea of Lesson 43, applied to ranking.</p>
'''))

S.append(dict(id="results", toc="Results", h2="Sections 4 and 5: what it achieved", body='''
  <ul>
   <li><b>In domain:</b> on the MS MARCO development set ColBERTv2 scores 39.7 MRR@10, against 36.0 for the original ColBERT, the best of the standalone retrievers the paper compares.</li>
   <li><b>A new out-of-domain test, LoTTE:</b> 12 test sets of StackExchange questions across five areas (writing, recreation, science, technology, lifestyle), with “search” questions taken from GooAQ and “forum” questions from post titles, scored by Success@5 (is a right answer in the top five?). It was built because older benchmarks often reuse the kind of text models were trained on.</li>
   <li><b>Out of domain overall:</b> the highest quality on 22 of 28 tests. On BEIR, against SPLADEv2 (a strong learned sparse model), it wins on six, ties on two and loses on five: strong, not universal.</li>
   <li><b>The limits the paper states:</b> every benchmark is in English, and the out-of-domain results all come from models trained on MS MARCO.</li>
  </ul>
'''))

B = R
S.append(dict(id="reimpl", toc="Our re-implementation", h2="Re-implemented on the course: how many bits are enough?", body=f'''
  <p>We cannot train ColBERTv2 here, but we can test its compression on the token vectors of Lesson 55: the course’s 128-number LSA word vectors, one for each distinct word in each of the 388 chunks, {R["vectors"]:,} in all. We ran k-means with {R["centres"]} centres (so the centre number fits in one byte), stored residuals at 0, 1 and 2 bits a number, rebuilt the vectors and searched with MaxSim:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>stored as</th><th>size</th><th>cosine with the original</th><th>shares of the original top 10</th><th>found first</th><th>in the top 5</th></tr></thead><tbody>
   <tr><td>full 32-bit vectors</td><td class="num">{B["full"]["bytes"] / 1e6:.1f} MB</td><td class="num">1</td><td class="num">100%</td><td class="num">{pc(B["full"]["hit1"])}</td><td class="num">{pc(B["full"]["hit5"])}</td></tr>
   <tr><td>centre only (0 bits)</td><td class="num">{B["bits0"]["bytes"] / 1e6:.2f} MB</td><td class="num">{B["bits0"]["cos"]:.3f}</td><td class="num">{pc(B["bits0"]["overlap10"])}</td><td class="num">{pc(B["bits0"]["hit1"])}</td><td class="num">{pc(B["bits0"]["hit5"])}</td></tr>
   <tr><td>centre + 1 bit</td><td class="num">{B["bits1"]["bytes"] / 1e6:.2f} MB</td><td class="num">{B["bits1"]["cos"]:.3f}</td><td class="num">{pc(B["bits1"]["overlap10"])}</td><td class="num">{pc(B["bits1"]["hit1"])}</td><td class="num">{pc(B["bits1"]["hit5"])}</td></tr>
   <tr><td>centre + 2 bits</td><td class="num">{B["bits2"]["bytes"] / 1e6:.2f} MB</td><td class="num">{B["bits2"]["cos"]:.3f}</td><td class="num">{pc(B["bits2"]["overlap10"])}</td><td class="num">{pc(B["bits2"]["hit1"])}</td><td class="num">{pc(B["bits2"]["hit5"])}</td></tr>
  </tbody></table></div>
  <p>The paper’s design holds up. The centre alone is not enough: it throws away which word inside the cluster this is, and search falls apart. Adding the residual at just 1 bit a number brings found first back to {pc(B["bits1"]["hit1"])} (against {pc(B["full"]["hit1"])}), though only {pc(B["bits1"]["overlap10"])} of the original top ten stay; 2 bits keep {pc(B["bits2"]["overlap10"])} of it at about a sixteenth of the size. The sizes count the stored vectors only (one byte for the centre number plus the residual bits); the table of 256 centres adds a fixed {256 * 128 * 4 / 1e6:.2f} MB on top. Our vectors are not ColBERT’s contextual ones, and our collection is tiny, so the absolute scores say nothing about ColBERTv2’s quality; the shape of the table is what carries over.</p>
  {quizbox("q2")}
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem and how to read it", ["problem"]),
         ("The two ideas", "Sections 2–3 · residual compression, denoised supervision", ["residual", "supervision"]),
         ("Results and our test", "Sections 4–5, the quiz, then the notebook", ["results", "reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What does ColBERTv2 store for each token vector?", ["The full vector in 16-bit numbers, just as the first ColBERT had done", "Its nearest centre’s number and a residual of 1 or 2 bits a number", "Only the word itself", "A hash of the passage"], 1, "20 or 36 bytes instead of 256.",
   ["That is what it replaced.", None, "Vectors are kept, compressed.", "No."]],
  ["How big is the MS MARCO index at 2 bits, according to the paper?", ["About 154 GiB, the same as the original ColBERT", "About 25 GiB, including the inverted list", "About 1 GiB", "About 1 TB"], 1, "16 GiB at 1 bit; a single-vector model needs a little over 25 GiB.",
   ["That is ColBERT’s.", None, "Far more.", "Far less."]],
 ],
 "q2": [
  ["In our test, why did the centre alone do so badly?", ["Because 256 centres take far more memory than the full vectors", "It loses which word inside the cluster each vector is", "The k-means failed", "MaxSim needs bits"], 1, "Cosine 0.72 with the originals; 1 bit of residual fixes most of it.",
   ["It is the smallest form.", None, "The centres were fine.", "It needs vectors."]],
  ["What carries over from our toy test to the paper, and what does not?", ["Everything, including the absolute scores we measured on the course questions", "The shape: 2 bits keep nearly all the ranking; not the absolute scores", "Nothing at all", "Only the sizes"], 1, "Our vectors are LSA word vectors, not contextual ones.",
   ["Our vectors and data differ.", None, "The shape matched the paper.", "More than sizes."]],
 ],
 "final": [
  ["What did the original ColBERT already do well?", ["It stored a single small vector for each passage", "Late interaction: better ranking than one vector, faster than a cross-encoder", "It needed no training", "It ran without an index"], 1, "Its problem was size.",
   ["That is a single-vector model.", None, "It was trained.", "It had an index."]],
  ["What makes a negative “hard”?", ["It is a very long passage with many words in it", "It looks relevant to the question but is not", "It is in another language", "It is a duplicate"], 1, "Hard negatives teach the most.",
   ["Length is not the point.", None, "No.", "No."]],
  ["Who supplies the training scores in ColBERTv2’s denoised supervision?", ["People who mark every passage for every question by hand", "A cross-encoder, which ColBERTv2 learns to copy", "BM25", "The questions"], 1, "A 22M-parameter MiniLM; KL-divergence distillation.",
   ["MS MARCO labels are sparse.", None, "BM25 was the old source of negatives.", "No."]],
  ["What MRR@10 does the paper report for ColBERTv2 on the MS MARCO dev set?", ["36.0", "39.7", "74.3", "97.0"], 1, "Against 36.0 for the original ColBERT.",
   ["That is the original ColBERT.", None, "That is another model on another test.", "No."]],
  ["Why build LoTTE?", ["To have a benchmark with far more training data than MS MARCO", "To test on text unlike the training data, out of domain", "To test speed", "To test non-English search"], 1, "StackExchange questions in five areas.",
   ["It is for testing.", None, "It tests quality.", "It is English."]],
  ["Which limitation does the paper state?", ["That ColBERTv2 is slower than a cross-encoder at search time", "All benchmarks are English, and training used MS MARCO", "It needs a TPU", "It cannot compress"], 1, "Stated in the paper itself.",
   ["It is faster.", None, "Not stated.", "It compresses."]],
 ],
}

NB_TOP = ("This notebook re-tests the paper’s compression idea at toy size, on the course’s own word vectors. It is plain NumPy, so it runs in the browser lab; "
          "the first cell fetches the course text.")
REF = open(os.path.join(HERE, "p55_ref.py"), encoding="utf-8").read()
C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.CHUNKERS + "\n" + K.TFIDF + "\n" + K.EVAL + '''
C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
tf = TfIdf(T); ls = LSA(tf, 128); WV = ls.word_vectors().astype(np.float32)
tokv = [np.array(sorted({tf.ix[w] for w in tokens(t) if w in tf.ix}), int) for t in T]   # one vector per distinct word of each chunk
''' + REF[REF.index("def kmeans"):REF.index("def compress")].rstrip() + '''
print(f"{len(TV):,} token vectors; {len(Cn)} centres")'''
C2 = REF[REF.index("def compress"):REF.index('R = {"vectors"')].rstrip() + '''
full = scorer(TV); tops = [set(np.argsort(-full(q["question"]))[:10]) for q in Q]
r = evaluate(C, Q, D, full); print(f"full vectors   {len(TV) * 512 / 1e6:5.2f} MB   found first {r['hit@1']:.0%}  top 5 {r['hit@5']:.0%}")
for bits in (0, 1, 2):
    rec = compress(bits); sc = scorer(rec); r = evaluate(C, Q, D, sc)
    ov = np.mean([len(t & set(np.argsort(-sc(q["question"]))[:10])) / 10 for t, q in zip(tops, Q)])
    print(f"centre + {bits} bits {len(TV) * (1 + 128 * bits // 8) / 1e6:5.2f} MB   cosine {np.mean(np.sum(rec * TV, 1)):.3f}   shares {ov:.0%} of the top 10   found first {r['hit@1']:.0%}  top 5 {r['hit@5']:.0%}")'''

NOTEBOOK = [
 ("md", "## 1. Token vectors and their centres\n\nThe course's LSA word vectors stand in for ColBERT's token vectors; 256 centres, so a centre number fits in one byte."),
 ("code", C1),
 ("md", "## 2. Residuals at 0, 1 and 2 bits, searched with MaxSim"),
 ("code", C2),
 ("md", "## Try changing this\n\n- Use 64 or 1,024 centres. Does a finer set of centres need fewer residual bits?\n- Store 3 bits (eight levels). Is it worth the extra size here?\n- Compress the question's vectors too. Does it matter?"),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "p55_yt.py"))

LESSON = dict(
    num=55, slug="colbertv2", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="rerank",
    title="ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction (2022)", short="ColBERTv2",
    lede="The 2022 paper that made late interaction small enough to use: each token vector stored as a centre plus a one- or two-bit correction, and training on a cross-encoder’s judgements. Read it section by section, then test its compression on the course’s own word vectors.",
    minutes=30, needs="read after Lesson 55",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-colbertv2.ipynb",
    nb_note="This notebook is plain NumPy, so it runs in the browser lab or anywhere else; it fetches the course text on first run.",
    nb_intro="Re-test the paper’s residual compression at toy size: centres for the course’s word vectors, residuals at 0, 1 and 2 bits, and how much of the MaxSim ranking each keeps.",
    keyterms=[("late-interaction", "late interaction"), ("reranking", "reranking"), ("cross-encoder", "cross-encoder")],
    prev=None,
    next=("Lesson 55 · Query rewriting and reranking", "Back to the lesson this paper belongs to.", "../../lessons/55-rewrite-rerank/"),
    next_text="Back to Lesson 55, or on to the PLAID walk-through, which makes the same index fast to search.",
    read='Santhanam, Khattab, Saad-Falcon, Potts and Zaharia, <a href="https://arxiv.org/abs/2112.01488">ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction</a>, NAACL 2022 (arXiv 2112.01488). Free to read.',
)
TERMS = []
