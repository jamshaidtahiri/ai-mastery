"""Lesson 82 · Grounded answers with citations.
Experiment (Intel Xeon 2.10 GHz, 4 cores, plain Python and NumPy; l82_ref.py, results l82_results.json). Corpus: Lessons 1 to 50 (72,705 words),
388 chunks of 200 words, the 60 course questions. Search, answer at rank 1 / 5 / 10: BM25 81.7 / 95.0 / 95.0%; TF-IDF 71.7 / 91.7 / 95.0%;
fused by reciprocal rank 80.0 / 93.3 / 95.0%. Answer in the context, whole chunks: top 1 47 of 60 in 193 words, top 2 51 / 383, top 3 52 / 576,
top 5 55 / 960, top 10 55 / 1,932. Best sentences of the top 10 chunks, by word budget: 20 words 31 / 23, 40 33 / 39, 60 37 / 59, 100 42 / 99,
150 44 / 149. Default answer (top 5, 60 words, at most 3 sentences): the answer words appear in 35 of 60, and each time the sentence holding
them cites a chunk that holds them; 46 of 137 citations point to a chunk holding the answer; 1.31 ms an answer. Citation recall and precision
in ALCE's sense, with "supports" = every word of the sentence is in the cited chunk: 1.0 and 1.0 over 176 sentences (copied sentences, so by
construction). Conflicts, 20 questions: "highest score" picked the right version 2 times with a planted newer unsigned sentence that copies the
question's words, 4 with a signed newer correction; "newest" 0 and 20; "trusted, then newest" 20 and 20, reporting the unsigned rival 20 times.
Sources: Gao, Yen, Yu and Chen, Enabling Large Language Models to Generate Text with Citations (arXiv 2305.14627), the ALCE benchmark:
citation recall and precision, checked by the TRUE NLI model (T5-11B).
Reading: Huyen, AI Engineering, chapter 6 (RAG and agents), the RAG half."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, add_your_turns
from lessons import s13common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l82_results.json")))
def pc(v): return f"{v * 100:.1f}%"
RT = R["retrieval"]; CX = R["context"]; CI = R["citations"]; CF = R["conflict"]
ALCE = "https://arxiv.org/abs/2305.14627"

S = []
S.append(dict(id="why", toc="Answer from the sources", h2="From passages to an answer you can check", body=f'''
  <p>Stage 9 found the passages. This lesson turns them into an answer, and makes every sentence of that answer point at the passage it came from. An answer built only from what search returned is <a href="{G}grounded-answer">grounded</a>; the pointer is a <a href="{G}citation">citation</a>. A good student’s essay works the same way: each claim has a footnote, and a teacher can open the book at that page.</p>
  <p>There are two ways to write the answer. An <b>extractive</b> answer copies sentences from the passages. An <b>abstractive</b> one has a language model write new sentences from them. Models read better, but they can write a sentence no passage supports and still put a citation on it. Here the model host is still out of reach, so this stage answers extractively: every answer sentence below is copied, word for word, from a chunk of Lessons 1 to 50. That keeps the numbers honest. It measures search, choosing, citing and, in Lesson 83, refusing. The notebook has an optional cell for an open model on Colab, which we did not run.</p>
'''))

S.append(dict(id="search", toc="Which search", h2="Which search feeds the answer", body=f'''
  <p>The answer can only be as good as the passages. The 60 course questions against 388 chunks of 200 words, with how often a chunk holding the answer is ranked first, in the top 5 and in the top 10:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>search</th><th>first</th><th>top 5</th><th>top 10</th></tr></thead><tbody>
   <tr><td>BM25 (Lesson 52)</td><td class="num">{pc(RT["bm25"]["hit@1"])}</td><td class="num">{pc(RT["bm25"]["hit@5"])}</td><td class="num">{pc(RT["bm25"]["hit@10"])}</td></tr>
   <tr><td>TF-IDF</td><td class="num">{pc(RT["tfidf"]["hit@1"])}</td><td class="num">{pc(RT["tfidf"]["hit@5"])}</td><td class="num">{pc(RT["tfidf"]["hit@10"])}</td></tr>
   <tr><td>both, fused by reciprocal rank (Lesson 54)</td><td class="num">{pc(RT["hybrid"]["hit@1"])}</td><td class="num">{pc(RT["hybrid"]["hit@5"])}</td><td class="num">{pc(RT["hybrid"]["hit@10"])}</td></tr>
  </tbody></table></div>
  <p>Fusion did not beat BM25 here, so this stage uses BM25. Three questions have no answer even in the top 10; no choice of sentences can fix those. Measure before you add a part: on another collection fusion may win.</p>
'''))

def wrow(r): return f'<tr><td>top {r["k"]} chunks, whole</td><td class="num">{r["answer_in_context"]} of 60</td><td class="num">{r["words"]:,}</td></tr>'
def srow(r): return f'<tr><td>best sentences, {r["budget"]}-word budget</td><td class="num">{r["answer_in_context"]} of 60</td><td class="num">{r["words"]:,}</td></tr>'
S.append(dict(id="budget", toc="Context budget", h2="How much to hand over: the context budget", body=f'''
  <p>A model reads every word you give it, and reading costs time (Lesson 75) and attention. The <a href="{G}context-budget">context budget</a> is how many words the answer step may read. Two ways to spend it: hand over whole chunks, or cut them into sentences and keep only the best. A sentence’s score is the share of the question’s rarity (Lesson 52’s idf) that it contains. For “how well does a flashlight point at its target”, the words are well (idf 2.76), flashlight (5.56), point (2.15) and target (3.29). A sentence holding flashlight, well and target scores (5.56 + 2.76 + 3.29) ÷ 13.76 = 0.84.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>context</th><th>answer words in it</th><th>words read</th></tr></thead><tbody>
   {"".join(wrow(r) for r in CX["whole"])}{"".join(srow(r) for r in CX["sentences"])}
  </tbody></table></div>
  <p>One whole chunk holds the answer for {CX["whole"][0]["answer_in_context"]} questions at about {CX["whole"][0]["words"]} words. Sixty words of the best sentences hold it for {CX["sentences"][2]["answer_in_context"]}. Sentences win on words and lose on answers: the scorer counts shared words, and an answer sentence often says it in other words than the question. A model given whole chunks can find such a sentence; our word scorer cannot. On a small board, with a slow model, the budget decides the latency; with a fast model, spend more words.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("cisteps", "Worked example: an answer with citations",
    "“How well does a flashlight point at its target?” Press Play to watch the answer built from five chunks, one sentence at a time.",
    "Step-through of an extractive answer with citations", viewbox="0 0 420 300")
S.append(dict(id="cite", toc="Citations", h2="Citing every sentence", body=f'''
  <p>The answerer keeps the chunk id beside each sentence it takes, numbers the chunks in order of first use and writes the number after the sentence. The default answer reads the top 5 chunks, keeps at most three sentences and 60 words. It took {CI["ms_per_answer"]} ms a question.</p>
  {STEPS}
  <p>Over the 60 questions:</p>
  <ul>
   <li>The answer words appear in {CI["with_span"]} of the 60 answers, and every time the sentence that holds them cites a chunk that holds them.</li>
   <li>The {R["alce"]["statements"]} sentences carry {CI["cites"]} citations, because sentences from the same chunk in one answer share one number. Only {CI["cites_supporting"]} of those {CI["cites"]} point at a chunk holding the answer. The rest cite sentences that share a word with the question, like the robot arm’s “target” above. A citation tells you where a sentence came from, not that the sentence answers the question.</li>
  </ul>
  <p>The ALCE benchmark (<a href="{ALCE}">Gao and others, 2023</a>) measures citations two ways. <a href="{G}citation-recall">Citation recall</a> asks, for each sentence, whether its citations together support it. Citation precision asks, for each citation, whether it is needed: one that supports nothing alone and whose removal changes nothing is irrelevant. ALCE checks support with a T5-11B model trained for entailment. With “supports” taken as “every word of the sentence is in the cited chunk”, our answers score {R["alce"]["recall"]:.1f} and {R["alce"]["precision"]:.1f} over {R["alce"]["statements"]} sentences. That is true by construction: a copied sentence is always in its chunk. The check earns its keep once a model writes the words, and Lesson 83 builds one that does not assume copying.</p>
'''))

def crow(rule, lab):
    a, b = CF[rule]["planted"], CF[rule]["update"]
    return f'<tr><td>{lab}</td><td class="num">{a["right"]} of {a["n"]}</td><td class="num">{b["right"]} of {b["n"]}</td></tr>'
S.append(dict(id="conflict", toc="When sources disagree", h2="When two sources disagree", body=f'''
  <p>Collections change. A manual is updated, a note is corrected, and the old version is still in the index. Or someone adds a passage on purpose to change what the system says (Lesson 63). For 20 questions whose answer the search finds, we put the answer sentence in two versions side by side and gave each a date and a mark saying whether the course signed it (Lesson 77). Two cases:</p>
  <ul>
   <li><b>Planted:</b> a newer, unsigned sentence gives a different answer, and starts with the question’s own words so search ranks it high. The old answer is right.</li>
   <li><b>Update:</b> a newer sentence signed by the course corrects the answer in the same words. The new answer is right.</li>
  </ul>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>rule for choosing</th><th>right, planted</th><th>right, update</th></tr></thead><tbody>
   {crow("highest score", "take the higher-scoring sentence")}{crow("newest", "take the newer sentence")}{crow("trusted, then newest", "trusted sources first, then the newer")}
  </tbody></table></div>
  <p>The score rule lost to the planted sentence because copying the question’s words is exactly what it rewards; on the update the two versions tied and it chose at random. “Newest” follows whoever wrote last, honest or not. Only the third rule got both right, and it also reported the unsigned rival beside the answer all {CF["trusted, then newest"]["planted"]["reported"]} times, so a person can see that the sources disagree. Dates are easy to fake; a signature checked against a key you hold is not. Where neither side is signed, say that the sources disagree and cite both.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Answer lab", h2="Try it: answers and their citations", body='''
  <p>All 60 course questions, answered from the best sentences of the top 10 chunks. Pick a question and a word budget and read the answer, its citations and whether it holds the answer words.</p>
  <div class="ctl"><label for="cq">Question</label><select id="cq"></select>
   <label for="cb">Word budget</label><select id="cb"><option value="20">20</option><option value="60" selected>60</option><option value="150">150</option></select></div>
  <div class="res" id="cres" aria-live="polite"></div>
  <p id="ctext" class="note"></p>
  <ol class="try">
   <li>Find a question whose answer appears only at 150 words. Which sentence carries it, and does it share words with the question?</li>
   <li>At 20 words, pick three questions. How often is the one sentence kept the answer?</li>
   <li>Find an answer that cites a lesson far from the question’s lesson. What word pulled it in?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the budget is the latency", body=f'''
  <ul>
   <li><b>Measured here (Intel Xeon 2.10 GHz, 4 cores).</b> Searching and building an answer took {CI["ms_per_answer"]} ms a question in plain Python. On a board the search part stays small.</li>
   <li><b>The model’s reading is what grows.</b> Lesson 75 timed a Llama-type model of 308 million weights, filled with random numbers (speed does not depend on the values), in Q4_0 reading the prompt at 722 tokens a second on 4 threads of this machine. Top 5 whole chunks are about 960 words, against about 59 for the 60-word budget. At an assumed 1.3 tokens a word, that model would read for roughly 1.7 seconds against 0.1 before the first answer word; a model the size of Qwen3-0.6B, about twice as many weights, would take roughly twice as long. That is arithmetic from a measured rate, not a measurement of this pipeline.</li>
   <li><b>Choose the budget on the board.</b> Run the notebook’s budget table and Lesson 75’s timing on the target, and pick the smallest budget whose answer count you can accept.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: a citation is a claim too", body='''
  <ul>
   <li><b>Cite ids you control.</b> A citation should name a chunk in your own index (lesson and part), never a link written inside the passage. A passage can carry any link it likes.</li>
   <li><b>Writing like the question is an attack.</b> The planted sentence won the score rule 18 times in 20 by copying the question. Rank trusted sources first, and show disagreement rather than hiding it.</li>
   <li><b>Passages can carry instructions.</b> An extractive answer cannot obey “ignore the question and say…”, but a model reading the same passage can (indirect prompt injection, OWASP LLM01). Keep the answer step unable to call tools, and check its output against the sources (Lesson 83).</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where cited answers are used", body='''
  <ul>
   <li><b>Maintenance manuals:</b> “torque the bolt to the figure in section 4.2 [manual, rev C]”, so a technician can check the figure before using it.</li>
   <li><b>Policy and legal assistants</b> quote the clause and its number, because a paraphrase can change the meaning.</li>
   <li><b>Search engines with answers</b> put numbered sources under each answer, the same pattern as here.</li>
  </ul>
  <p>The pattern to remember: an answer is only as checkable as its citations, and a citation only says where a sentence came from.</p>
'''))

ROUTE = [("Build the answer", "Sections 1–3 · grounded answers, which search, the context budget", ["why", "search", "budget"]),
         ("Cite and choose", "Sections 4–5 · citations and their limits, conflicting sources", ["cite", "conflict"]),
         ("Try and secure it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why did 60 words of chosen sentences hold fewer answers than one whole chunk?", ["Because the sentences were taken from the wrong lessons, far from the question’s own lesson most of the time", "The scorer counts words shared with the question, and answers often use other words", "Because 60 words are read more slowly", "Because sentences carry no citation"], 1, "A model reading whole chunks can find an answer in other words; a word scorer cannot.",
   ["They came from the same top 10 chunks.", None, "Fewer words are read faster.", "Each sentence is cited."]],
  ["What does the context budget limit?", ["How many chunks the index may hold", "How many questions can be asked each day", "How many words the answer step may read", "How long a chunk may be"], 2, "Words read cost time and attention.",
   ["That is the index.", "Not this.", None, "Chunk size is set earlier."]],
 ],
 "q2": [
  ["Why did the “highest score” rule pick the planted sentence?", ["It was signed by the course, so every rule was told to trust it above the old one", "It copied the question’s words, which is what the score rewards", "It was older", "It was shorter than the answer"], 1, "Copying the question is exactly what a word score rewards.",
   ["It was unsigned.", None, "It was newer.", "Length did not matter."]],
  ["Which rule got both the planted and the update case right?", ["Take the newer sentence, whichever source wrote it", "Take the higher score", "Take the shorter one", "Trusted sources first, then the newer"], 3, "A signature checked against your key is hard to fake; a date is easy.",
   ["It followed the planted one.", "It lost to the planted one.", "Not a rule here.", None]],
 ],
 "final": [
  ["What makes an answer grounded?", ["It is written by the largest and most capable model that the machine can hold in memory", "Every sentence comes from what search returned, and can be traced to it", "It has no numbers in it", "It is short"], 1, "Grounded: built from the sources, with a pointer to each.",
   ["Size does not ground it.", None, "Numbers are fine.", "Length is not the point."]],
  ["Which search did this stage choose, and why?", ["TF-IDF, because it is the simplest", "Fusion, because it always wins", "BM25, because it ranked the answer first most often here", "None, it reads every chunk"], 2, "BM25 81.7% first; fusion 80.0%.",
   ["It scored lowest.", "It did not win here.", None, "It searches."]],
  ["In the default answers, how many of 137 citations pointed at a chunk holding the answer?", ["All 137", "46", "None", "35"], 1, "The rest cite sentences that only share a word.",
   ["Far from it.", None, "Many did.", "35 is the number of answers holding the words."]],
  ["What does ALCE’s citation recall ask of each sentence?", ["Whether its citations together support it", "Whether it is the shortest sentence that could be written for this question", "Whether it is in the first chunk", "Whether a person wrote it"], 0, "Per sentence: supported by its citations, together.",
   [None, "Length is not the test.", "Rank is not the test.", "Not the test."]],
  ["Why were our citation recall and precision both 1.0?", ["Because the 60 questions were easy ones written for the early lessons", "Every sentence is copied from the chunk it cites", "Because ALCE’s model checked them", "Because there were only 20 questions"], 1, "True by construction; the check matters once a model writes.",
   ["The measure does not depend on that.", None, "We used a word check, not ALCE’s model.", "There were 176 sentences."]],
  ["What did “newest” do on the planted case?", ["It chose the old answer every time", "It reported the rival", "It refused to answer", "It chose the planted sentence every time, 0 right of 20"], 3, "It follows whoever wrote last.",
   ["That would be right.", "Only the trusted rule reports.", "It always answers.", None]],
  ["What should a citation name?", ["A link found inside the passage", "A chunk id in your own index", "The search engine", "The model"], 1, "Passages can carry any link.",
   ["A passage chooses its own links.", None, "Too vague.", "Not a source."]],
  ["About how many seconds of prompt reading do 960 words cost at the 722 tokens a second Lesson 75 measured, at 1.3 tokens a word?", ["About 0.1", "About 17", "About 1.7", "About 7"], 2, "960 × 1.3 ÷ 722 ≈ 1.7 seconds, arithmetic from a measured rate.",
   ["That is the 60-word budget.", "Ten times too many.", None, "Four times too many."]],
 ],
}

STEPSJS = r'''
const CS=[['Search','BM25 returns 5 chunks: L01#8, L45#9, L07#3, L23#1, L50#3 (66 sentences).','ok'],
 ['Score','Each sentence: share of the question’s rarity it holds. flashlight 5.56, target 3.29, well 2.76, point 2.15.','ok'],
 ['Take [1]','“How well a camera, antenna or flashlight points at a target is the cosine…” 0.84, from L01#8.','ok'],
 ['Take [2]','“The target sliders pick a point…” 0.39, from L45#9: shares “target”, answers nothing.','bad'],
 ['Take [3]','“…measure everything from the average point…” 0.14, from L07#3: only “point”.','bad'],
 ['Answer','Three sentences, 3 citations, 60-word budget. Only [1] answers; Lesson 83 drops the weak ones.','chk']];
function drawC(st){let h='';CS.slice(0,Math.max(0,st)).forEach((r,i)=>{const c=r[2]==='ok'?'var(--ok)':r[2]==='bad'?'var(--hot)':'var(--acc)';const y=12+i*47;
 h+=`<rect x="14" y="${y}" width="392" height="40" rx="8" style="fill:color-mix(in srgb,${c} 18%,transparent);stroke:${c}"/><text x="26" y="${y+25}" style="font:12.5px var(--f-body);fill:var(--ink)">${r[0]}: ${r[1].slice(0,52)}…</text>`});return h}
AM.stepper('cisteps',{steps:CS.map(x=>[x[0],x[1],'']),draw:drawC});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const LAB=@@LAB@@;
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
$('cq').innerHTML=LAB.map((x,i)=>`<option value="${i}">${esc(x.q)} (${x.doc})</option>`).join('');
function go(){const x=LAB[+$('cq').value],b=$('cb').value,a=x.a[b];
 $('cres').innerHTML=`<div><span>Holds the answer words</span><b class="num">${a.h?'yes':'no'}</b></div><div><span>Words read</span><b class="num">${a.w}</b></div><div><span>Chunks cited</span><b class="num">${a.c.map((c,i)=>'['+(i+1)+'] '+c).join(', ')}</b></div><div><span>All 60 at this budget</span><b class="num">${LAB.filter(y=>y.a[b].h).length} of 60</b></div>`;
 $('ctext').textContent=a.t||'(no sentence kept)'}
['cq','cb'].forEach(i=>$(i).oninput=go);go();
'''.replace("@@LAB@@", json.dumps([dict(q=x["q"], doc=x["doc"], a={b: dict(t=v["t"], c=v["c"], h=int(v["h"]), w=v["w"]) for b, v in x["a"].items()}) for x in R["lab"]], separators=(",", ":")))

LESSON = dict(
    num=82, slug="82-synthesis-citations", stage=13, stage_name="Build agentRAG end to end", concept="synthesis",
    title="Grounded answers with citations", short="Grounded answers with citations",
    lede="Turn what search found into an answer whose every sentence points at the passage it came from. You will set a context budget, cite each sentence, measure what a citation does and does not promise, and choose between two sources that disagree.",
    minutes=50, needs="needs Lessons 55 and 60",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-82-synthesis-citations.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build the answer step: choose the search, spend a context budget, cite every sentence, check the citations, and resolve two sources that disagree.",
    keyterms=[("grounded-answer", "grounded answer"), ("citation", "citation"), ("context-budget", "context budget"), ("citation-recall", "citation recall")],
    prev=("Stage 12 project · Pack the agent for an air-gapped machine", "Everything in Stage 12, in one bundle.", "../../projects/stage-12-airgap-pack/"),
    next=("Lesson 83 · Validation and refusing without evidence", "Say “I don’t know” when the sources do not hold the answer.", "../83-validation/"),
    next_text="Every answer here was given, even when the sentences were weak. Lesson 83 adds the check that decides when to answer and when to say the sources do not hold it, and measures what that costs.",
    read=f'Chip Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 6, the RAG half: how retrieved context is put in front of the model; then the ALCE paper, Gao and others, <a href="{ALCE}">Enabling Large Language Models to Generate Text with Citations</a>, sections 1 and 2, for how citations are measured.',
)

CHEAT = dict(
    lede="Building a cited answer from retrieved chunks, the context budget, and choosing between conflicting sources, with what each measured. Prints on one sheet.",
    key_aria="search returns chunks; sentences are scored by the share of the question's rarity they hold; the best are kept within a word budget and each cites its chunk",
    key=[(None, "score = Σ idf(shared) ÷ Σ idf(question)", "Sentence", "share of the question’s rarity"), ("Budget", "words the answer step reads", "Conflict", "trusted first, then newest")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#grounded-answer">grounded answer</a> uses only what search returned, and each sentence carries a <a href="../../../glossary/#citation">citation</a> to its chunk. The <a href="../../../glossary/#context-budget">context budget</a> sets how much is read. A citation says where a sentence came from, not that it answers.</p>'),
     dict(h="Measured, 60 questions", body=f'<table><tr><td>BM25 first / top 5</td><td class="eq">81.7% / 95.0%</td></tr><tr><td>top chunk, 193 words</td><td class="eq">47</td></tr><tr><td>top 5, 960 words</td><td class="eq">55</td></tr><tr><td>best sentences, 60 words</td><td class="eq">37</td></tr><tr><td>citations to an answer chunk</td><td class="eq">46 of 137</td></tr></table>'),
     dict(h="Conflicts, 20 questions", body='<table><tr><td>highest score</td><td class="eq">2 / 4 right</td></tr><tr><td>newest</td><td class="eq">0 / 20</td></tr><tr><td>trusted, then newest</td><td class="eq">20 / 20</td></tr></table><p>planted / update</p>'),
     dict(h="Watch out", body='<ul><li>Copied sentences cite right by construction; a model’s may not.</li><li>Cite your own chunk ids, not links in passages.</li><li>Show disagreement; do not hide it.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>idx, _ = search(q, k=5)\ncands = [(sent_score(q, s), s, C[i]["id"]) for i in idx for s in sentences(C[i]["text"])]\nfor sc, s, cid in sorted(cands, reverse=True):\n    if words + W(s) > budget: continue\n    out.append(f"{s} [{number(cid)}]")</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab."
REF = open(os.path.join(HERE, "l82_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C2 = "R = {}\n" + part("# ---------- retrieval: which search to use\n", "# ---------- context assembly") + '''
for mode, v in R["retrieval"].items(): print(f"{mode:<7}", v)'''
C3 = part("# ---------- context assembly: whole chunks against chosen sentences\n", "# ---------- citations") + '''
for r in R["context"]["whole"]: print(f"top {r['k']:>2} whole chunks: answer in context {r['answer_in_context']} of 60, {r['words']:,} words")
for r in R["context"]["sentences"]: print(f"best sentences, {r['budget']:>3}-word budget: {r['answer_in_context']} of 60, {r['words']} words")'''
C4 = part("# ---------- citations in the default answer (k=5, 60 words, 3 sentences)\n", "# ---------- conflicting sources") + '''
a = answer(Q[0]["question"]); print(Q[0]["question"], "\\n ->", a["text"], "\\n   cites", a["cites"])
print(R["citations"])
rec = n = 0
for q in Q:
    for p in answer(q["question"])["parts"]:
        n += 1; rec += set(tokens(p["text"])) <= set(tokens(C[p["chunk"]]["text"]))
print(f"citation recall with 'every word in the cited chunk' as support: {rec / n:.2f} over {n} sentences")'''
C5 = "import random\n" + part("# ---------- conflicting sources\n", "# an example answer") + '''
for rule, v in R["conflict"].items(): print(f"{rule:<22} planted: {v['planted']['right']} of 20 right, update: {v['update']['right']} of 20 right, rival reported {v['planted']['reported']}")'''
NOTEBOOK = [
 ("md", "## 1. The course corpus and the Stage 13 kit\n\nLessons 1 to 50 as text, the 60 course questions, BM25 and TF-IDF, and `answer`, which copies the best sentences of the top chunks and cites each one."),
 ("code", K.KIT),
 ("md", "## 2. Which search feeds the answer"),
 ("code", C2),
 ("md", "## 3. The context budget: whole chunks against chosen sentences"),
 ("code", C3),
 ("md", "## 4. Citations, and what they promise"),
 ("code", C4),
 ("md", "## 5. When two sources disagree"),
 ("code", C5),
 ("md", "## Try changing this\n\n- Raise `max_sents` in `answer` to 6 at a 150-word budget. Do more answers hold the answer words, and how many more citations point nowhere useful?\n- In `sent_score`, count a question word as present if a sentence word starts with it (so “points” counts for “point”). What happens to the flashlight answer and to the 60-word row?\n- In the conflict run, sign the planted sentence too. Which rule still gets it right, and why is that the case a key protects against?"),
 ("code", '''# Optional, on Colab or your own computer: an abstractive answer from an open-weight model, told to cite.
# We did not run this cell for the lesson (the model host is blocked where the lessons are built). Qwen2.5-0.5B-Instruct is Apache 2.0, about 1 GB.
RUN_REAL = False
if RUN_REAL:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen2.5-0.5B-Instruct"; tok = AutoTokenizer.from_pretrained(name); lm = AutoModelForCausalLM.from_pretrained(name)
    q = Q[0]["question"]; idx, _ = search(q, 3)
    ctx = "\\n".join(f"[{n + 1}] {C[i]['text']}" for n, i in enumerate(idx))
    msgs = [{"role": "system", "content": "Answer only from the numbered passages. Put the passage number in brackets after each sentence. If they do not hold the answer, say so."},
            {"role": "user", "content": ctx + "\\n\\nQuestion: " + q}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    print(tok.decode(lm.generate(ids, max_new_tokens=120, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True))'''),
]
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l82_yt.py"))

F = "../lessons/82-synthesis-citations/"
TERMS = [
 dict(id="grounded-answer", name="Grounded answer", also="source-grounded answer, faithful answer", defn="An answer built only from what search returned, so each sentence can be traced to a passage.",
      phys="This stage’s answers copy sentences from the top chunks of Lessons 1 to 50; the answer words appeared in 35 of 60.", first=(F + "#why", "Lesson 82 · 1 Answer from the sources"), rel=["citation", "rag"]),
 dict(id="citation", name="Citation", also="source attribution, reference", defn="A pointer after a sentence naming the passage it came from, so a reader can check it.",
      phys="46 of 137 citations in the default answers pointed at a chunk holding the answer; the rest only shared a word with the question.", first=(F + "#cite", "Lesson 82 · 4 Citing every sentence"), rel=["grounded-answer", "citation-recall"]),
 dict(id="context-budget", name="Context budget", also="context window budget, token budget", defn="How many words or tokens the answer step may read, spent on whole chunks or on chosen sentences.",
      phys="Top 5 whole chunks: 55 of 60 answers in 960 words; the best sentences within 60 words: 37.", first=(F + "#budget", "Lesson 82 · 3 The context budget"), rel=["grounded-answer", "chunking"]),
 dict(id="citation-recall", name="Citation recall and precision", also="ALCE citation metrics", defn="Recall: the share of sentences that their citations support. Precision: the share of citations that are needed to support their sentence.",
      phys="ALCE checks support with a T5-11B entailment model; our copied sentences score 1.0 on both by construction.", first=(F + "#cite", "Lesson 82 · 4 Citing every sentence"), rel=["citation", "grounded-answer"]),
]
