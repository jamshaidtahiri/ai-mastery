"""Paper walk-through · PLAID: An Efficient Engine for Late Interaction Retrieval (Santhanam, Khattab, Potts and Zaharia, CIKM 2022),
with Lesson 55.
Read in arXiv 2205.09707, 25 Dec 2026: "Without impacting quality, PLAID swiftly eliminates low-scoring passages using a novel centroid
interaction mechanism"; centroid interaction substitutes each token's vector with its nearest centroid and scores with MaxSim over centroid
scores (section 4.2); centroid pruning scores only tokens whose best centroid score meets t_cs (4.3); four stages: candidate generation,
centroid pruning (ndocs candidates), centroid interaction (ndocs/4), full scoring with residual decompression. Abstract: up to 7x faster on a
GPU and 45x on a CPU than vanilla ColBERTv2; introduction 2.5-7x GPU, 9-45x CPU; conclusion 2.5-6.8x and 9.2-45x. MS MARCO v1 latency
(Table 3, ms, 1 CPU / 8 CPUs / GPU): vanilla ColBERTv2 3485.1 / 921.8 / 53.4; PLAID k=10 185.5 / 31.5 / 11.5; k=1000 352.3 / 101.3 / 38.4.
Settings (Table 2): nprobe 1, 2, 4; t_cs 0.5, 0.45, 0.4; ndocs 256, 1024, 4096 for k = 10, 100, 1000. At k = 1000 PLAID matches vanilla
ColBERTv2's MRR@10 and Recall@100.
Re-implementation (course machine, NumPy, /home/user/s9/p55b/exp.py = p55b_ref.py): the four stages on the course's 388 chunks and 31,628
token vectors with 256 centres; results in p55b_results.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "p55b_results.json")))
G = "../../glossary/#"
L55 = "../../lessons/55-rewrite-rerank/"
def pc(v): return f"{v * 100:.0f}%"
RU = R["runs"]

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2022", body=f'''
  <p>ColBERTv2 (see its <a href="../colbertv2/">walk-through</a>) made late-interaction indexes small. Searching them was still slow: for each question word, find the nearest centres, gather every passage that uses them, decompress all those passages’ token vectors and run full MaxSim (<a href="{L55}#late">Lesson 55</a>) on each. The paper measures plain ColBERTv2 on the MS MARCO passages at 53.4 ms per question on a GPU and 921.8 ms on 8 CPU cores.</p>
  <p>PLAID, by the same group (Keshav Santhanam, Omar Khattab, Christopher Potts and Matei Zaharia), observes that the centres alone already say a great deal about which passages can win. In the abstract’s words, “Without impacting quality, PLAID swiftly eliminates low-scoring passages using a novel centroid interaction mechanism.”</p>
  <h3>How to read it</h3>
  <p>Read the abstract, then section 3 (where plain ColBERTv2 spends its time) and section 4, the four stages, with Figure 5. Section 5 has the results; Table 3 gives the latencies.</p>
'''))

S.append(dict(id="stages", toc="Four stages", h2="Section 4: four stages, each cheaper than the next", body='''
  <ol>
   <li><b>Candidate generation.</b> Score every question word against every centre, and gather the passages that use the top centres for each question word (nprobe of them).</li>
   <li><b>Centroid pruning.</b> Many of a passage’s centres are far from every question word. Ignore any centre whose best score against the question falls below a threshold, t_cs. Keep the best ndocs passages.</li>
   <li><b>Centroid interaction.</b> Score the survivors with MaxSim, but using each token’s centre in place of the token itself: one table look-up per token instead of decompressing and multiplying. Keep the top ndocs ÷ 4.</li>
   <li><b>Full scoring.</b> Only now decompress the token vectors of the few passages left and run exact MaxSim.</li>
  </ol>
  <p>It is a tournament: cheap heats for everyone, a careful final for a few. The paper’s settings grow with how many results are wanted: for the top 10, nprobe 1, t_cs 0.5 and ndocs 256; for the top 1,000, nprobe 4, t_cs 0.4 and ndocs 4,096.</p>
'''))

S.append(dict(id="results", toc="Results", h2="Section 5: what it achieved", body='''
  <ul>
   <li><b>Speed.</b> The abstract reports search up to 7 times faster on a GPU and 45 times faster on a CPU than plain ColBERTv2; the introduction gives 2.5 to 7 times and 9 to 45 times, depending on settings and collection. On MS MARCO, wanting the top 10: 11.5 ms on a GPU and 31.5 ms on 8 CPU cores, against 53.4 and 921.8 ms for plain ColBERTv2.</li>
   <li><b>Quality.</b> At the top-1,000 setting PLAID matches plain ColBERTv2’s MRR@10 and Recall@100 on MS MARCO; the faster settings give up a little quality for more speed.</li>
   <li><b>Why it matters for small machines.</b> The biggest gains are on CPUs: a late-interaction search that took most of a second on 8 cores became tens of milliseconds, the difference between unusable and fine on a machine with no graphics card.</li>
  </ul>
'''))

S.append(dict(id="reimpl", toc="Our re-implementation", h2="Re-implemented on the course: what the stages save", body=f'''
  <p>We ran the four stages on the course’s {R["chunks"]} chunks and {R["vectors"]:,} token vectors (Lesson 55’s LSA word vectors, 256 centres), at four settings, and compared with exact MaxSim over every chunk:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>nprobe</th><th>t_cs</th><th>ndocs</th><th>candidates after stage 1</th><th>centres kept</th><th>chunks fully scored</th><th>same first result as exact</th><th>found first</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{r["nprobe"]}</td><td class="num">{r["tcs"]}</td><td class="num">{r["ndocs"]}</td><td class="num">{r["cand"]:.0f}</td><td class="num">{r["centres_kept"]:.0f}</td><td class="num">{r["scored"]:.0f}</td><td class="num">{pc(r["same_first"])}</td><td class="num">{pc(r["hit1"])}</td></tr>' for r in RU)}
  </tbody></table></div>
  <p>Exact MaxSim over all chunks found the answer first for {pc(R["full_hit1"])} of questions. Two things to read from the table. First, the stages do what the paper says: fully scoring only 16 chunks of 388 gave the same first result as exact search {pc(RU[1]["same_first"])} of the time, 64 chunks {pc(RU[3]["same_first"])}, with about the same found-first score. Second, at our size it did not save time: our plain-Python pipeline took {RU[1]["ms"]:.0f} ms a question against {R["full_ms"]:.1f} ms for exact MaxSim over everything, because stage 1 still touched most chunks (a small collection shares its centres widely) and Python loops cost more than one NumPy product. PLAID is an engine for millions of passages, written in compiled code; the idea, a cheap approximate score to decide where to spend the exact one, works at any size, but it pays only at scale.</p>
  {quizbox("q1")}
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem and how to read it", ["problem"]),
         ("The method and results", "Sections 2–3 · four stages, what it achieved", ["stages", "results"]),
         ("Our test", "Section 4, the quiz, then the notebook", ["reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In our test, why was the PLAID pipeline not faster than exact MaxSim?", ["Because the centroid scores were simply wrong for most of the 60 questions", "A small collection, and Python loops; it pays at millions of passages", "PLAID is always slower", "The GPU was busy"], 1, "Stage 1 still touched most of the 388 chunks.",
   ["They agreed with exact search often.", None, "The paper measures large gains.", "No GPU was used."]],
  ["What did fully scoring 64 of 388 chunks keep?", ["Nothing at all: the first result was a different one every time", "The same first result as exact search 92% of the time", "Exactly the same ranking always", "Only BM25 order"], 1, "With found-first close to exact search’s.",
   ["Far from it.", None, "Not always.", "No BM25 here."]],
 ],
 "final": [
  ["What is centroid interaction?", ["Training new centres for every question at search time", "MaxSim computed with each token replaced by its centre", "A cross-encoder", "A compression method"], 1, "One table look-up per token instead of decompressing.",
   ["Centres are fixed.", None, "No.", "That is ColBERTv2’s residuals."]],
  ["What does centroid pruning skip?", ["Every passage that has fewer than ten tokens left in it after cleaning", "Centres whose best score against the question is below t_cs", "Short questions", "Stop words"], 1, "Most of a passage’s centres are far from every question word.",
   ["Not by length.", None, "No.", "No."]],
  ["In which stage are token vectors finally decompressed?", ["Candidate generation, the very first stage, for every passage found", "Full scoring, the last stage, for the few passages left", "Centroid pruning", "Never"], 1, "Only the final few pay the full price.",
   ["That uses centres only.", None, "That uses centres only.", "They are, at the end."]],
  ["How much faster than plain ColBERTv2 is PLAID on a CPU, at best, by the abstract?", ["About 2 times", "About 7 times, as on a GPU", "About 45 times", "No faster"], 2, "And up to 7 times on a GPU.",
   ["More.", "That is the GPU figure.", None, "Much faster."]],
  ["At the top-1,000 setting, what happens to quality?", ["It falls sharply compared with plain ColBERTv2 on MS MARCO", "It matches plain ColBERTv2’s MRR@10 and Recall@100", "It doubles", "It is not measured"], 1, "Faster settings trade a little quality.",
   ["Not at that setting.", None, "No.", "It is measured."]],
  ["Why do the CPU numbers matter for this course?", ["Because graphics cards cannot run late interaction at all", "Offline and edge machines often have no graphics card", "CPUs are always faster", "They are cheaper to measure"], 1, "921.8 ms became 31.5 ms on 8 cores.",
   ["They can.", None, "Not so.", "Not the reason."]],
 ],
}

NB_TOP = ("This notebook re-tests the paper’s four stages at toy size, on the course’s own word vectors. It is plain NumPy, so it runs in the browser lab; "
          "the first cell fetches the course text.")
REF = open(os.path.join(HERE, "p55b_ref.py"), encoding="utf-8").read()
C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.CHUNKERS + "\n" + K.TFIDF + "\n" + K.EVAL + '''
C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
tf = TfIdf(T); ls = LSA(tf, 128); WV = ls.word_vectors().astype(np.float32)
tokv = [np.array(sorted({tf.ix[w] for w in tokens(t) if w in tf.ix}), int) for t in T]
''' + REF[REF.index("def kmeans"):REF.index("def plaid")].rstrip() + '''
print(f"{len(TV):,} token vectors, {len(Cn)} centres; a centre is used by {np.mean([len(x) for x in inv]):.0f} chunks on average")'''
C2 = REF[REF.index("def plaid"):REF.index('R = {"chunks"')].rstrip() + '''

fulltop = []; t = time.perf_counter()
for q in Q:
    qv = qvecs(q["question"]); fulltop.append(list(np.argsort(-np.array([full_maxsim(qv, i) for i in range(len(T))]))[:10]))
print(f"exact MaxSim over all {len(T)} chunks: {(time.perf_counter() - t) / len(Q) * 1000:.1f} ms a question")
for nprobe, tcs, ndocs in [(1, 0.5, 32), (2, 0.45, 64), (4, 0.4, 128), (8, 0.3, 256)]:
    res = [plaid(q["question"], nprobe, tcs, ndocs) for q in Q]
    same = np.mean([bool(o) and o[0] == f[0] for (o, _), f in zip(res, fulltop)])
    print(f"nprobe {nprobe}, t_cs {tcs}, ndocs {ndocs:3d}: candidates {np.mean([s['cand'] for _, s in res]):5.0f}, fully scored {np.mean([s['final'] for _, s in res]):4.0f}, same first result {same:.0%}")'''

NOTEBOOK = [
 ("md", "## 1. Token vectors, centres, and which chunks use each centre"),
 ("code", C1),
 ("md", "## 2. The four stages, against exact MaxSim"),
 ("code", C2),
 ("md", "## Try changing this\n\n- Raise t_cs to 0.6. How many centres survive, and what happens to agreement?\n- Skip stage 3 (score the stage-2 survivors exactly). How many more chunks are fully scored?\n- Join the 388 chunks with copies of themselves to make a bigger collection. When does the pipeline start to save time?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "p55b_yt.py"))

LESSON = dict(
    num=55, slug="plaid", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="rerank",
    title="PLAID: An Efficient Engine for Late Interaction Retrieval (2022)", short="PLAID",
    lede="The 2022 paper that made late-interaction search fast, above all on CPUs: score passages first by their centres, prune, and run exact MaxSim only on the few left. Read it section by section, then run the four stages on the course’s own word vectors.",
    minutes=25, needs="read after Lesson 55 and the ColBERTv2 walk-through",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-plaid.ipynb",
    nb_note="This notebook is plain NumPy, so it runs in the browser lab or anywhere else; it fetches the course text on first run.",
    nb_intro="Re-test the paper’s four stages at toy size: candidates from centres, centroid pruning, centroid interaction, and full MaxSim on the few left, against exact search.",
    keyterms=[("late-interaction", "late interaction"), ("reranking", "reranking")],
    prev=None,
    next=("Lesson 55 · Query rewriting and reranking", "Back to the lesson this paper belongs to.", "../../lessons/55-rewrite-rerank/"),
    next_text="Back to Lesson 55, or on to Lesson 56, which asks how much of any measured difference is real.",
    read='Santhanam, Khattab, Potts and Zaharia, <a href="https://arxiv.org/abs/2205.09707">PLAID: An Efficient Engine for Late Interaction Retrieval</a>, CIKM 2022 (arXiv 2205.09707). Free to read.',
)
TERMS = []
