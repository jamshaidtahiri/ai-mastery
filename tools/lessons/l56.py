"""Lesson 56 · Retrieval evaluation: recall@k, MRR, nDCG.
Experiment (course machine, NumPy, /home/user/s9/l56/exp.py = l56_ref.py): 388 chunks, 60 questions; grade 2 = the chunk holds the
answer, grade 1 = another chunk of the same lesson, 0 otherwise. Results in l56_results.json: BM25 MRR 0.868, found first 0.817, top 5 0.95,
recall@10 0.95, P@5 0.19, nDCG@10 0.658; LSA 128: 0.745 / 0.617 / 0.90 / 0.95 / 0.18 / 0.658; hybrid RRF (k 10): 0.824 / 0.733 / 0.95 /
0.95 / 0.19 / 0.665. Bootstrap (10,000 resamples of questions): BM25 MRR 95% interval 0.789 to 0.938. Paired, BM25 minus hybrid MRR 0.044,
95% interval 0.003 to 0.090, sign-flip permutation p = 0.046; the two differ on 14 questions (BM25 better on 10, hybrid on 4).
Missing judgement: "the machine the course measured speeds on" has its judged answer at BM25 rank 34, but 24 chunks in 22 lessons name the
course machine and the first is at rank 3.
Reading: Lin, Nogueira and Yates, chapter 2, Setting the Stage (2.3 Relevance, 2.4 Relevance Judgments, 2.5 Ranking Metrics, 2.6 Community
Evaluations and Reusable Test Collections) (titles checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l56_results.json")))
def pc(v): return f"{v * 100:.0f}%"
SY = [("BM25", "BM25"), ("LSA, 128 numbers", "LSA 128"), ("hybrid (RRF)", "hybrid (RRF)")]
MA = R["machine"]

S = []
S.append(dict(id="why", toc="Why measure", h2="A search you have not measured is a guess", body=f'''
  <p>Every lesson of this stage has compared methods by a few percentage points on 60 questions: 82% against 73%, 95% against 90%. This lesson asks what those numbers mean, how sure we can be of them, and what they cannot see.</p>
  <p>An evaluation needs three things: a fixed set of questions, a judgement of which pieces of text answer each one (the <a href="{G}relevance-judgement">relevance judgements</a>, often called qrels), and a metric that turns a ranked list into a score. Ours: 60 questions written by hand, and for each the exact words that answer it; a chunk counts as relevant (grade 2) if it holds at least half of those words. For graded metrics we also give grade 1 to the other chunks of the same lesson: on topic, but not the answer.</p>
  <p>The same habit as Lesson 9’s test set applies: the questions are written before you tune anything, kept fixed, and never used to train or tune the thing being tested, or the score flatters you.</p>
'''))

S.append(dict(id="metrics", toc="The metrics", h2="Five ways to score a ranked list", body=f'''
  <ul>
   <li><b>Found within k</b> (hit@k, also called success@k): did any of the top k hold the answer? Easy to read; the right metric when one good chunk is enough, as in RAG.</li>
   <li><b><a href="{G}recall">Recall</a>@k:</b> what share of all the relevant chunks are in the top k? It matters when an answer is spread over several chunks.</li>
   <li><b><a href="{G}precision">Precision</a>@k:</b> what share of the top k are relevant? With one relevant chunk per question, P@5 can never exceed 0.2, so read it with care.</li>
   <li><b><a href="{G}mean-reciprocal-rank">MRR</a>:</b> 1 ÷ the rank of the first relevant chunk, averaged: rewards putting it first.</li>
   <li><b><a href="{G}ndcg">nDCG</a>@k:</b> uses grades. Each result adds (2<sup>grade</sup> − 1) ÷ log₂(rank + 1), so high grades near the top count most (the discounted cumulative gain, DCG); divide by the best DCG possible for that question to get a number from 0 to 1.</li>
  </ul>
'''))

STEPS = stepper_html("evsteps", "Worked example: five metrics on one ranked list",
    "Five results with grades 1, 0, 2, 0, 1. The collection holds two chunks of grade 2 and three of grade 1. Press Play, or use Back and Next.",
    "Step-through computing found-within-5, precision, recall, reciprocal rank and nDCG for one list", viewbox="0 0 420 300")

S.append(dict(id="steps", toc="Worked example", h2="All five on one list", body=f'''
  {STEPS}
  <p>The same list scores 1 on found-within-5, 0.2 on precision, 0.5 on recall, 0.33 on reciprocal rank and 0.46 on nDCG. None is “the” score: each answers a different question about the list. Choose the one that matches how the results will be used, and say which you chose.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="table", toc="Measured", h2="The course’s three searches, every metric", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>search</th><th>MRR</th><th>found first</th><th>found in 5</th><th>recall@10</th><th>P@5</th><th>nDCG@10</th></tr></thead><tbody>
   {"".join(f'<tr><td>{n}</td><td class="num">{R[k]["rr"]:.3f}</td><td class="num">{pc(R[k]["hit1"])}</td><td class="num">{pc(R[k]["hit5"])}</td><td class="num">{pc(R[k]["recall10"])}</td><td class="num">{R[k]["p5"]:.2f}</td><td class="num">{R[k]["ndcg10"]:.3f}</td></tr>' for n, k in SY)}
  </tbody></table></div>
  <p>By MRR and found-first BM25 leads clearly. By recall@10 all three tie at 95%. By nDCG@10 LSA ties BM25 and the hybrid is a hair ahead. Why? nDCG also rewards grade-1 chunks, other parts of the right lesson, and LSA is good at finding chunks <i>about the same topic</i> even when it misses the one with the answer. So “which search is best?” has no single answer: for RAG, where one chunk with the answer must reach the model, found-first and MRR are the ones that matter; for browsing a topic, nDCG says something useful too.</p>
'''))

S.append(dict(id="sure", toc="How sure?", h2="How sure is a score from 60 questions?", body=f'''
  <p>Sixty questions are a sample. Ask another sixty and the scores would move. The <a href="{G}bootstrap">bootstrap</a> estimates how much: draw 60 questions at random from our 60, with repeats allowed, compute the score, and do it 10,000 times. The middle 95% of those scores is a 95% interval. For BM25’s MRR of {R["BM25"]["rr"]:.3f} the interval runs from {R["bm25_mrr_ci"][0]:.3f} to {R["bm25_mrr_ci"][1]:.3f}: about ±0.07. So a single score from this set is good to about that much: an MRR of 0.87 cannot be told from 0.82 by itself. Comparing two systems on the same questions is a different, sharper test, as the next paragraph shows.</p>
  <p>Comparing two systems is sharper when it is <b>paired</b>: both answer the same questions, so look at the difference question by question. BM25’s MRR beat the hybrid’s by {R["mrr_diff"]:.3f}. The bootstrap interval of that difference runs from {R["mrr_diff_ci"][0]:.3f} to {R["mrr_diff_ci"][1]:.3f}, just above zero. A permutation test asks how often a difference this large would appear if the labels “BM25” and “hybrid” were swapped at random on each question: {R["perm_p"] * 100:.1f}% of the time, so p = {R["perm_p"]:.3f}. And the whole difference rests on {R["n_differ"]} questions where the two disagree ({R["bm25_better"]} for BM25, {R["hybrid_better"]} for the hybrid); on the other {60 - R["n_differ"]} they scored the same. Honest summary: BM25 probably is better here, but not by much, and a few more questions could change it.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="judging", toc="Missing judgements", h2="When the judgements are wrong, not the search", body=f'''
  <p>Our question “{MA["q"]}” is judged to have one answer: a sentence in Lesson 19 naming the course machine. BM25 puts that chunk at rank {MA["judged_rank"]}, a clear miss on paper. But {MA["chunks_naming_machine"]} chunks in {len(MA["lessons"])} lessons name the same machine, because every edge corner does, and the first of them is at rank {MA["first_naming_rank"]}. The search was right; the judgement was incomplete.</p>
  <p>This is the commonest flaw in retrieval test sets, including big public ones, which is why ColBERTv2’s training used a cross-encoder to re-judge passages its labels missed. The standard fix is <b>pooling</b>: run several different systems, take the top results of each, and judge everything in the pool, so a relevant chunk that only one system finds still gets judged. When a score looks surprisingly bad, read the top results yourself before blaming the search.</p>
  <p>Judging with a language model instead of a person is fast and increasingly common, but the judge has its own preferences (for longer answers, for its own phrasing). Check a sample of its judgements by hand, and keep it fixed while you compare systems; Lesson 84 returns to this.</p>
'''))

S.append(dict(id="lab", toc="Metric lab", h2="Try it: grade a ranked list", body='''
  <p>Ten results. Click a result to cycle its grade: 0 (not relevant), 1 (on topic), 2 (the answer). Set how many relevant chunks exist in the whole collection.</p>
  <div class="ctl"><label for="vg2">Grade-2 chunks in the collection</label><input type="number" id="vg2" min="0" max="10" value="1" style="width:4em">
   <label for="vg1">Grade-1 chunks</label><input type="number" id="vg1" min="0" max="20" value="3" style="width:4em"></div>
  <div id="vlist" style="display:flex;gap:6px;flex-wrap:wrap;margin:10px 0"></div>
  <div class="res" id="vres" aria-live="polite"></div>
  <ol class="try">
   <li>Put the only answer at rank 1, then rank 2, then rank 10. How do MRR and nDCG fall?</li>
   <li>Leave the answer at rank 3 and add grade-1 results above it. Which metrics notice?</li>
   <li>Make three answers exist but find only one. Which metric shows the two you missed?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: evaluation runs offline, so run it often", body=f'''
  <ul>
   <li><b>Cheap to rerun.</b> Scoring three systems on 60 questions with every metric, plus 10,000 bootstrap draws, takes a few seconds in NumPy on the course machine. Keep the question set and judgements in files next to the code and rerun them on every change of chunking, model or index, as Lesson 9 did for models.</li>
   <li><b>The expensive part is people.</b> Writing and judging the 60 questions took far longer than any run. Spend that effort once, well, and reuse it; add new questions when users ask things your set does not cover.</li>
   <li><b>No outside service needed:</b> on an air-gapped network the whole loop, questions, judgements, search and metrics, stays inside, and a language-model judge, if you use one, must run locally too.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: a test that cannot see attacks", body='''
  <p>Our 60 questions measure whether search finds answers. None of them measures whether it can be pushed into finding the wrong thing. A system can score 95% and still rank Lesson 54’s planted chunk first. Three habits:</p>
  <ul>
   <li><b>Add attack questions to the set.</b> Plant documents in a copy of the index (instructions, near-duplicates of real answers with one fact changed) and score how often they reach the top five. Treat that as a number to drive down, with its own threshold.</li>
   <li><b>Keep the test set out of reach.</b> If questions or judgements leak into tuning, or into a model’s training data, scores rise without the system getting better. Store them separately, and record which version of the set produced each score.</li>
   <li><b>Measure who sees what.</b> For a system with access rules (Lesson 53), include questions asked by users who must not see the answer, and count any restricted chunk that reaches them as a failure, however relevant.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where retrieval evaluation is used", body='''
  <ul>
   <li><b>Public benchmarks</b> such as MS MARCO, BEIR and LoTTE: the numbers in the papers of Lessons 52 to 55.</li>
   <li><b>Before every change to a production search:</b> a fixed set of real user questions, scored offline before anything ships.</li>
   <li><b>RAG systems:</b> retrieval scored separately from the final answer, so you know which half failed (Lesson 84 scores the answers).</li>
  </ul>
  <p>Two cautions. A number without its interval invites over-reading: report both. And a metric is only as good as the judgements behind it: read the top results for a sample of questions with your own eyes, every time.</p>
'''))

ROUTE = [("The metrics", "Sections 1–3 · why, five metrics, a worked example", ["why", "metrics", "steps"]),
         ("How sure?", "Sections 4–6 · the table, intervals and tests, missing judgements", ["table", "sure", "judging"]),
         ("Try and secure it", "Sections 7–10, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["The answer is at rank 4. What is the reciprocal rank?", ["4", "0.25", "0.40", "1"], 1, "1 ÷ 4.",
   ["That is the rank itself.", None, "That would be rank 2.5.", "Only for rank 1."]],
  ["With one relevant chunk per question, what is the highest possible P@5?", ["1.0, when all five results are right", "0.2", "0.5", "5"], 1, "One right result out of five.",
   ["Only one can be right.", None, "That needs more relevant chunks.", "Precision is a share."]],
 ],
 "q2": [
  ["BM25’s MRR is 0.868 with a 95% interval of 0.789 to 0.938. What does that mean?", ["The true MRR is exactly 0.868 on any other set of questions you could ever ask", "On other questions like these, its MRR would likely fall in that range", "It is wrong 5% of the time", "It found 86.8% of answers"], 1, "The interval shows how much a different sample would move it.",
   ["Another sample would differ.", None, "That is not what it says.", "That is a different measure."]],
  ["Why compare two systems question by question?", ["Because the two systems must be run on different questions for it to be fair", "Both face the same questions, so the difference is measured more sharply", "It is faster", "It avoids metrics"], 1, "A paired test removes how hard each question is.",
   ["The same questions, on purpose.", None, "Not the reason.", "It still uses a metric."]],
 ],
 "final": [
  ["What are relevance judgements?", ["The scores a search engine gives to each chunk it returns", "For each question, which texts count as answering it", "User ratings of the website", "The questions themselves"], 1, "Often called qrels.",
   ["Those are being judged.", None, "No.", "They go with the questions."]],
  ["Which metric uses grades such as 0, 1 and 2?", ["Found within k", "nDCG", "Precision", "Recall"], 1, "Each result adds (2^grade − 1) ÷ log₂(rank + 1).",
   ["It is yes or no.", None, "Yes or no.", "Yes or no."]],
  ["Why did LSA tie BM25 on nDCG@10 but not on MRR?", ["Because nDCG ignores where in the ranked list each of the results appears", "nDCG also rewards chunks from the right lesson, which LSA finds well", "LSA cheats", "A bug"], 1, "Different metrics reward different things.",
   ["It discounts by rank.", None, "No.", "No."]],
  ["What does the bootstrap do?", ["It reruns the whole search with a different random seed each time it runs", "Resamples the questions with repeats to see how much the score moves", "Adds questions", "Removes outliers"], 1, "10,000 resamples of the 60 questions.",
   ["The search is fixed.", None, "No new questions.", "No."]],
  ["BM25 beat the hybrid with p = 0.046. What is the honest reading?", ["BM25 is far better than the hybrid on every kind of data you could try", "Probably better here, by a little, resting on 14 questions", "They are the same", "The test failed"], 1, "10 questions for BM25, 4 for the hybrid.",
   ["One small set cannot say that.", None, "Probably not the same.", "It ran."]],
  ["The judged answer was at rank 34, but rank 3 also named the machine. What went wrong?", ["The search engine was broken for that one question and its answer", "The judgements were incomplete: other chunks also answer it", "The question was too long", "The chunks were too short"], 1, "24 chunks name the course machine.",
   ["It found a right answer at 3.", None, "No.", "No."]],
  ["What is pooling?", ["Merging several different search systems together into one single hybrid system", "Judging the top results of several systems so each one’s finds get judged", "Averaging scores", "Sharing an index"], 1, "So a relevant chunk found by one system is still judged.",
   ["That is fusion.", None, "No.", "No."]],
  ["How can an evaluation miss a security problem?", ["By using too many questions for the people judging them to check", "None of its questions test planted or forbidden documents", "By using nDCG", "By running offline"], 1, "Add attack questions with their own threshold.",
   ["More would help.", None, "Any metric can miss it.", "Offline is fine."]],
 ],
}

STEPSJS = r'''
const VS=[['The list','Grades 1, 0, 2, 0, 1 at ranks 1 to 5. Two grade-2 and three grade-1 chunks exist in all.',''],
 ['Found within 5','A grade-2 chunk is in the top five: yes.','hit@5 = 1'],
 ['Precision and recall','One of five is grade 2: P@5 = 0.2. One of the two grade-2 chunks found: recall@5 = 0.5.','P@5 = 1 ÷ 5 · R@5 = 1 ÷ 2'],
 ['Reciprocal rank','The first grade-2 chunk is at rank 3.','RR = 1 ÷ 3 = 0.33'],
 ['nDCG','Gains 1, 0, 3, 0, 1 discounted by log₂(rank + 1): DCG = 1 + 1.5 + 0.39 = 2.89. The best order (2, 2, 1, 1, 1) gives 6.21.','nDCG = 2.89 ÷ 6.21 = 0.46']];
const GR=[1,0,2,0,1];
function drawV(st){let h='';const col=g=>g===2?'var(--ok)':g===1?'var(--acc)':'var(--line2)';
 GR.forEach((g,i)=>{h+=`<rect x="30" y="${30+i*44}" width="200" height="34" rx="8" style="fill:${col(g)};opacity:${g?0.25:0.15};stroke:${col(g)}"/><text x="44" y="${52+i*44}" style="font:600 13px var(--f-body);fill:var(--ink)">rank ${i+1} · grade ${g}</text>`;
  if(st>=4){const gain=(2**g-1)/Math.log2(i+2);h+=`<text x="250" y="${52+i*44}" style="font:12px var(--f-mono);fill:var(--mute)">${(2**g-1)} ÷ log₂(${i+2}) = ${gain.toFixed(2)}</text>`}});
 if(st===3)h+=`<text x="250" y="${52+2*44}" style="font:600 13px var(--f-mono);fill:var(--ok)">← first answer</text>`;return h}
AM.stepper('evsteps',{steps:VS,draw:drawV});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const G=[0,0,2,0,1,0,0,0,0,0];
function run(){const n2=Math.max(+$('vg2').value,G.filter(g=>g===2).length),n1=Math.max(+$('vg1').value,G.filter(g=>g===1).length);
 $('vlist').innerHTML=G.map((g,i)=>`<button data-i="${i}" style="min-width:58px;padding:8px;border-radius:8px;border:1px solid var(--line2);background:${g===2?'color-mix(in srgb,var(--ok) 30%,transparent)':g===1?'color-mix(in srgb,var(--acc) 25%,transparent)':'transparent'};color:var(--ink)">${i+1}<br><small>grade ${g}</small></button>`).join('');
 [...$('vlist').querySelectorAll('button')].forEach(b=>b.onclick=()=>{const i=+b.dataset.i;G[i]=(G[i]+1)%3;run()});
 const first=G.findIndex(g=>g===2),rr=first<0?0:1/(first+1),p5=G.slice(0,5).filter(g=>g===2).length/5,r10=n2?G.filter(g=>g===2).length/n2:0;
 const dcg=G.reduce((s,g,i)=>s+(2**g-1)/Math.log2(i+2),0),ideal=Array(n2).fill(2).concat(Array(n1).fill(1)).concat(Array(10).fill(0)).slice(0,10),idcg=ideal.reduce((s,g,i)=>s+(2**g-1)/Math.log2(i+2),0);
 $('vres').innerHTML=`<div><span>Found within 5</span><b class="num">${G.slice(0,5).includes(2)?'yes':'no'}</b></div><div><span>Reciprocal rank</span><b class="num">${rr.toFixed(2)}</b></div><div><span>P@5</span><b class="num">${p5.toFixed(2)}</b></div><div><span>Recall@10</span><b class="num">${r10.toFixed(2)}</b></div><div><span>nDCG@10</span><b class="num">${idcg?(dcg/idcg).toFixed(2):'—'}</b></div>`}
['vg2','vg1'].forEach(i=>$(i).oninput=run);run();
'''

LESSON = dict(
    num=56, slug="56-retrieval-evaluation", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="ireval",
    title="Retrieval evaluation: recall@k, MRR, nDCG", short="Retrieval evaluation",
    lede="Find out how much a search score means. You will compute five metrics by hand, score the course’s three searches with all of them, put a confidence interval on a score from 60 questions, test whether two systems really differ, and catch a judgement that was wrong rather than the search.",
    minutes=45, needs="needs Lessons 9 and 54",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-56-retrieval-evaluation.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: graded judgements, five metrics, the table for three searches, a bootstrap interval, a paired permutation test, and the question whose judgement was incomplete.",
    keyterms=[("relevance-judgement", "relevance judgements"), ("ndcg", "nDCG"), ("mean-reciprocal-rank", "MRR"), ("bootstrap", "bootstrap")],
    prev=("Lesson 55 · Query rewriting and reranking", "Looking again at the best few, carefully.", "../55-rewrite-rerank/"),
    next=("Lesson 57 · Ontologies and graph queries", "Knowledge with structure: classes, relations and rules.", "../57-ontologies/"),
    next_text="Search finds passages; it does not know that a motor is part of a drone or that a barometer is a sensor. Lesson 57 writes that kind of knowledge down as triples, queries it with patterns, lets rules infer new facts, and shows how one wrong rule makes every motor a drone.",
    read='Lin, Nogueira and Yates, <a href="https://arxiv.org/abs/2010.06467"><i>Pretrained Transformers for Text Ranking</i></a>, chapter 2, Setting the Stage: sections 2.3 to 2.6 on relevance, judgements, ranking metrics and test collections.',
)

CHEAT = dict(
    lede="Five retrieval metrics, intervals, paired tests and judging. Prints on one sheet.",
    key_aria="reciprocal rank is one over the rank of the first relevant result; DCG sums two to the grade minus one over log base two of rank plus one",
    key=[(None, "RR = 1 ÷ rank of the first relevant", "MRR", "BM25 0.868 (0.79–0.94)"), ("nDCG", "Σ (2^g − 1) ÷ log₂(r + 1), ÷ best", "Graded", "1, 0, 2, 0, 1 → 0.46")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An evaluation is a fixed question set, <a href="../../../glossary/#relevance-judgement">judgements</a> and a metric. Choose the metric that matches the use (found-first and <a href="../../../glossary/#mean-reciprocal-rank">MRR</a> for RAG, <a href="../../../glossary/#ndcg">nDCG</a> for graded lists), report an interval, compare paired, and read the top results yourself.</p>'),
     dict(h="The course", body='<table><tr><td></td><td>MRR</td><td>nDCG@10</td></tr><tr><td>BM25</td><td class="eq">0.868</td><td class="eq">0.658</td></tr><tr><td>LSA</td><td class="eq">0.745</td><td class="eq">0.658</td></tr><tr><td>hybrid</td><td class="eq">0.824</td><td class="eq">0.665</td></tr></table>'),
     dict(h="How sure", body='<table><tr><td>BM25 MRR 95%</td><td class="eq">0.79–0.94</td></tr><tr><td>BM25 − hybrid</td><td class="eq">0.044 (0.003–0.090)</td></tr><tr><td>permutation</td><td class="eq">p = 0.046</td></tr><tr><td>questions differing</td><td class="eq">14 of 60</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Missing judgements look like misses.</li><li>Pool several systems before judging.</li><li>Never tune on the test set.</li><li>Add attack questions.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>boots = [rng.choice(rr, len(rr)).mean() for _ in range(10000)]       # bootstrap\nlo, hi = np.quantile(boots, [0.025, 0.975])\nperm = np.abs((rng.choice([-1, 1], (10000, n)) * diff).mean(1))     # paired sign-flip test</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab.")
REF = open(os.path.join(HERE, "l56_ref.py"), encoding="utf-8").read()
C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.CHUNKERS + "\n" + K.BM25 + "\n" + K.TFIDF + "\n" + K.FUSION + '''
C = build_chunks(D, chunk_fixed, size=200); T = [c["text"] for c in C]
bm = BM25(T); tf = TfIdf(T); ls = LSA(tf, 128)
systems = {"BM25": bm.scores, "LSA 128": ls.scores, "hybrid (RRF)": lambda q: rrf(bm.scores(q), ls.scores(q), k=10)}
print(len(T), "chunks;", len(Q), "questions;", list(systems))'''
C2 = REF[REF.index("def grades"):REF.index("# paired bootstrap")].rstrip().replace("    print(name, R[name])", "    print(f\"{name:<13}\", R[name])").replace("per = {}", "R = {}; per = {}")
C3 = REF[REF.index("# paired bootstrap"):REF.index("# a missing judgement")].rstrip() + '''
print(f"BM25 MRR {R['BM25']['rr']:.3f}, 95% interval {R['bm25_mrr_ci']}")
print(f"BM25 minus hybrid: {R['mrr_diff']:.3f}, interval {R['mrr_diff_ci']}, permutation p = {R['perm_p']}; they differ on {R['n_differ']} questions ({R['bm25_better']} for BM25, {R['hybrid_better']} for the hybrid)")'''
C4 = REF[REF.index("# a missing judgement"):REF.index("# worked example")].rstrip() + '''
print(R["machine"])'''

NOTEBOOK = [
 ("md", "## 1. The course, three searches"),
 ("code", C1),
 ("md", "## 2. Grades and five metrics for every question"),
 ("code", C2),
 ("md", "## 3. How sure? A bootstrap interval and a paired permutation test"),
 ("code", C3),
 ("md", "## 4. A judgement that was incomplete"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Count grade-1 chunks as relevant for MRR too. Which search wins now, and is that fair?\n- Bootstrap the LSA MRR. Does its interval overlap BM25's?\n- Add the 23 other machine-naming chunks to that question's judgements. How much does BM25's MRR change?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l56_yt.py"))

F = "../lessons/56-retrieval-evaluation/"
TERMS = [
 dict(id="relevance-judgement", name="Relevance judgements", also="qrels", defn="For each test question, the record of which documents or passages answer it, sometimes with grades; the ground truth a search is scored against.",
      phys="For each of the course’s 60 questions, the exact words of the answer and the lesson they are in.", first=(F + "#why", "Lesson 56 · 1 Why measure"), rel=["recall", "precision", "ndcg"]),
 dict(id="ndcg", name="nDCG", also="normalised discounted cumulative gain", defn="A ranking score that adds (2^grade − 1) ÷ log₂(rank + 1) over the top results and divides by the best possible sum, giving 0 to 1.",
      phys="Grades 1, 0, 2, 0, 1 in the top five score 0.46 when two answers and three on-topic chunks exist.", first=(F + "#metrics", "Lesson 56 · 2 Five ways to score"), rel=["relevance-judgement", "mean-reciprocal-rank"]),
 dict(id="bootstrap", name="Bootstrap", also="resampling", defn="Estimating how much a measured number would vary by recomputing it on many random resamples of the data, drawn with repeats.",
      phys="BM25’s MRR of 0.868 on 60 questions has a 95% interval of about 0.79 to 0.94.", first=(F + "#sure", "Lesson 56 · 5 How sure"), rel=["relevance-judgement"]),
]
