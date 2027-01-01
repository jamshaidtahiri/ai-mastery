"""Lesson 83 · Validation and refusing without evidence.
Experiment (Intel Xeon 2.10 GHz, 4 cores, plain Python and NumPy; l83_ref.py, results l83_results.json). The 60 course questions and 30
questions written for this stage whose answer is not in Lessons 1 to 50 (course-unanswerable.json: 5 general knowledge, 25 about later
lessons or near the course's words). Telling them apart (AUC): best sentence score 0.618; top BM25 score per question word 0.923. A question
word the collection never uses: whole word 28 of 30 unanswerable and 9 of 60 answerable; first 5 letters 25 of 30 and 4 of 60. Refusing on
an unknown word (first 5 letters) or a BM25 score per word below a threshold: 0 -> 56 answered (34 with the answer words, 22 without), 5 of
30 unanswerable answered; 1.5 -> 55 (34, 21), 3; 2.0 -> 45 (28, 17), 2; 2.5 -> 33 (24, 9), 1; 3.0 -> 25 (19, 6), 0. No refusal: 60 (35, 25), 30.
Dropping sentences scoring under half the best: sentences 176 -> 137, citations 137 -> 109, citations to a chunk holding the answer 46 -> 46,
answers holding the answer words 35 -> 35. Support check (share of the sentence's words in the cited chunk, and every number in it): copied
sentences pass 176 of 176 at every setting; a changed number caught 63 of 72 (65 at 1.0); one rare word swapped in from another lesson caught
35 of 171 at 0.8, 78 at 0.9, 170 at 1.0; the wrong chunk cited caught 176 of 176. Not measured: how often it refuses a model's honest rewording. Threshold chosen on the even-numbered half (least 2 x unanswerable answered + answerable refused): 1.5; on the odd half 2 of 15 unanswerable answered, 2 of 30 answerable refused (chosen half: 1 of 15, 3 of 30).
Sources: Self-RAG's IsSup token (arXiv 2310.11511) and CRAG's evaluator (arXiv 2401.15884), met in Lesson 65.
Reading: Huyen, AI Engineering, chapter 4 (evaluating AI systems)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, add_your_turns
from lessons import s13common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l83_results.json")))
def pc(v): return f"{v * 100:.1f}%"
HO = R["heldout"]; UK = R["unknown"]; SW = {r["tau"]: r for r in R["sweep_combined"]}; NO = R["sweep"][0]; TR = R["trim"]; SP = R["support"]

S = []
S.append(dict(id="why", toc="I don’t know", h2="“I don’t know” is an answer", body=f'''
  <p>Lesson 82’s answerer always answers. Ask it “what is the capital of Australia” and it cites a sentence about capital letters in Lesson 2. A confident wrong answer with a citation is worse than none, because it looks checked. A good assistant sometimes says “the sources I have do not cover that”. Refusing when the evidence is missing is called <a href="{G}abstention">abstention</a>.</p>
  <p>To measure it you need questions the collection cannot answer. We wrote 30 for this stage: 5 of general knowledge and 25 about topics the course only teaches after Lesson 50, such as BM25’s k1 or a Merkle proof, so they sit close to the collection’s own words. Together with the 60 course questions, every choice below has two costs: answering a question it should refuse, and refusing one it could answer.</p>
'''))

S.append(dict(id="signals", toc="Signals of no evidence", h2="What tells you the evidence is missing", body=f'''
  <p>We tried three signals. The first two are scores, judged by the chance that an answerable question scores higher than an unanswerable one (0.5 is guessing, 1.0 perfect):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>signal</th><th>how well it separates</th></tr></thead><tbody>
   <tr><td>best sentence score (share of the question’s rarity the best sentence holds)</td><td class="num">{R["auc"]["best"]:.3f}</td></tr>
   <tr><td>top BM25 score ÷ number of question words</td><td class="num">{R["auc"]["bm25"]:.3f}</td></tr>
  </tbody></table></div>
  <p>The share failed because it is relative. “What is the capital of Australia” has two words, and “australia” appears nowhere, so any sentence holding “capital” holds all the rarity the collection knows of: a score of 1.0. BM25’s own score grows with how rare and how frequent the matched words are, so a weak match stays weak.</p>
  <p>The third signal is a question word the collection never uses. Whole words flag {UK["whole word"]["unanswerable"]} of 30 unanswerable questions, but also {UK["whole word"]["answerable"]} of 60 answerable ones, mostly other forms of a known word (“kilogram” where the lessons say “kilograms”). Matching the first five letters flags {UK["first 5 letters"]["unanswerable"]} of 30 and {UK["first 5 letters"]["answerable"]} of 60. A caution: we wrote the 30 knowing the collection, and many use words from later lessons. A real user’s unanswerable question often uses known words, like the five this rule missed, such as “what rate does the Raspberry Pi 5 memory run at”.</p>
'''))

def srow(lab, r): return f'<tr><td>{lab}</td><td class="num">{r["answered"]}</td><td class="num">{r["right"]} / {r["wrong"]}</td><td class="num">{r["refused_answerable"]}</td><td class="num">{r["answered_unanswerable"]} of 30</td></tr>'
S.append(dict(id="threshold", toc="Set the threshold", h2="Choosing when to refuse", body=f'''
  <p>Combine them: refuse when the question has an unknown word (first five letters) or its BM25 score per word is below a threshold τ. “With the words” means the answer contains the exact words that answer the question; “without” means it does not, which is mostly wrong and sometimes half right.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>rule</th><th>answered (of 60)</th><th>with / without the words</th><th>answerable refused</th><th>unanswerable answered</th></tr></thead><tbody>
   {srow("never refuse", NO)}{srow("unknown word only", SW[0.0])}{srow("unknown word, or τ = 1.5", SW[1.5])}{srow("unknown word, or τ = 2.0", SW[2.0])}{srow("unknown word, or τ = 2.5", SW[2.5])}{srow("unknown word, or τ = 3.0", SW[3.0])}
  </tbody></table></div>
  <p>The unknown-word rule alone cut answers to unanswerable questions from 30 to {SW[0.0]["answered_unanswerable"]} while refusing {SW[0.0]["refused_answerable"]} answerable ones. Raising τ buys the last few at a steep price: at 3.0 nothing unanswerable gets through, but {SW[3.0]["refused_answerable"]} of 60 answerable questions are refused. The share of answered questions is the <a href="{G}selective-answering">coverage</a>; the share of those that are wrong is the risk. Choose the point from what a wrong answer costs: for a maintenance manual, refuse more; for a study aid, answer more.</p>
  <p>One honest warning about this table: the threshold and the unknown-word rule were chosen by looking at these same 90 questions, so the numbers are optimistic. To see how much, we chose τ again on the even-numbered half only (fewest mistakes, counting a wrong answer to an unanswerable question twice as bad as refusing an answerable one) and applied it to the odd-numbered half. The choice came out at τ = {HO["tau"]} again. On the half it was chosen on, it answered {HO["pick"]["answered_unanswerable"]} of {HO["pick"]["n_u"]} unanswerable questions and refused {HO["pick"]["refused_answerable"]} of {HO["pick"]["n_a"]} answerable ones; on the held-out half, {HO["test"]["answered_unanswerable"]} of {HO["test"]["n_u"]} and {HO["test"]["refused_answerable"]} of {HO["test"]["n_a"]}. Even that is flattering: the unknown-word rule was designed with all 90 in view, and we wrote the 30 unanswerable questions knowing the collection. On your own system, set the threshold on one set of questions and report it on another.</p>
  <p>Refusal cannot fix the {SW[1.5]["wrong"]} answered questions at τ = 1.5 whose answer misses the words: the evidence was there, and the answerer chose badly. That is Lesson 82’s sentence scorer, not a refusal problem.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="trim", toc="Drop weak sentences", h2="Drop the sentences that only share a word", body=f'''
  <p>Lesson 82’s answers padded the best sentence with weaker ones, like the robot arm’s “target”. A simple rule: keep a sentence only if it scores at least half the best one.</p>
  <ul>
   <li>Sentences fell from {TR["before_sents"]} to {TR["after_sents"]}, and citations from {TR["before_cites"]} to {TR["after_cites"]}.</li>
   <li>No answer lost its answer words ({TR["before_span"]} before and after), and all {TR["after_cites_ok"]} citations to a chunk holding the answer stayed.</li>
   <li>So the share of citations that point at the answer rose from {pc(TR["before_cites_ok"] / TR["before_cites"])} to {pc(TR["after_cites_ok"] / TR["after_cites"])}.</li>
  </ul>
'''))

def prow(lab, key): return f'<tr><td>{lab}</td>' + "".join(f'<td class="num">{SP[n][key][0]} of {SP[n][key][1]}</td>' for n in ("0.8", "0.9", "1.0")) + '</tr>'
STEPS = stepper_html("vasteps", "Worked example: answer or refuse",
    "Two questions through the checks. Press Play.", "Step-through of the evidence and support checks", viewbox="0 0 420 300")
S.append(dict(id="support", toc="Check support", h2="A support check that does not assume copying", body=f'''
  <p>Lesson 82’s citations were right by construction, because every sentence was copied. A model writes its own sentences, so the program must check each one against the chunk it cites. Ours asks two things: what share of the sentence’s words (after removing words like “the” and “of”) appear in the chunk, and whether every number in it appears there. Self-RAG trains its model to ask the same question (“is this supported?”); here the program asks it.</p>
  <p>With no model here, we damaged the 176 copied answer sentences the way a model can go wrong, and counted how many the check caught at three settings of the share it needs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>sentence</th><th>needs 0.8</th><th>needs 0.9</th><th>needs 1.0</th></tr></thead><tbody>
   <tr><td>copied, unchanged (should pass)</td>{"".join(f'<td class="num">{SP[n]["copied"][0]} of {SP[n]["copied"][1]} pass</td>' for n in ("0.8", "0.9", "1.0"))}</tr>
   {prow("one number changed", "number")}{prow("one rare word swapped in from another lesson", "word")}{prow("cites a chunk from another lesson", "cite")}
  </tbody></table></div>
  <p>A wrong citation is caught every time. A changed number is caught unless the new number happens to appear elsewhere in the chunk: at 0.8 and 0.9 that happened 9 times in 72, and at 1.0, where the word check also catches a few, 7 times. Some of the “words” swapped were numbers, which the number rule caught; the share alone caught 19 of 171 at 0.8. One wrong word among ten barely moves a share, so only “every word must be there” catches it. But a model rewords honest sentences too (“points” for “point”, a synonym), and that strict rule would refuse many of them. We could not measure that side without a model; measure it on yours before choosing. It took {R["support_us"]} microseconds a sentence.</p>
  {STEPS}
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Refusal lab", h2="Try it: where to refuse", body='''
  <p>The 60 answerable and 30 unanswerable questions, each with its top BM25 score per word, its best sentence score and whether it has an unknown word. Choose a signal and a threshold.</p>
  <div class="ctl"><label for="vsig">Signal</label><select id="vsig"><option value="1">BM25 score per word</option><option value="0">best sentence score</option></select>
   <label for="vt">Threshold</label><input type="range" id="vt" min="0" max="5" step="0.05" value="1.5"><b id="vtv" class="num">1.50</b>
   <label><input type="checkbox" id="vu" checked> also refuse on an unknown word</label></div>
  <div class="res" id="vres" aria-live="polite"></div>
  <ol class="try">
   <li>With the best sentence score, find a threshold that lets no unanswerable question through. How many answerable ones survive?</li>
   <li>Untick the unknown-word rule. What threshold keeps unanswerable answers under 5?</li>
   <li>Where does the count of answers with the words start to fall?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: refuse before the model runs", body=f'''
  <ul>
   <li><b>Measured here (Intel Xeon 2.10 GHz, 4 cores).</b> The support check took {R["support_us"]} microseconds a sentence in plain Python. The evidence checks reuse the search scores already computed.</li>
   <li><b>A refusal saves the expensive part.</b> The evidence check runs before the answer step, so a refused question never costs model time. On a small board, where answering takes seconds (Lesson 75), that matters more than on a server.</li>
   <li><b>Program checks first, model judges only where needed.</b> Numbers and citations can be checked by the program for free; a model judge that reads text costs a second model (Lesson 65).</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: refusals that leak nothing", body='''
  <ul>
   <li><b>Supported is not true.</b> A planted passage supports whatever it says. The support check proves the answer came from the sources; trusted collections and signatures (Lessons 77 and 82) decide whether the sources deserve it.</li>
   <li><b>A refusal must not reveal what is hidden.</b> If a user cannot see a document, “the sources I can show you do not cover that” is right; “that is in a restricted report” leaks that it exists (Lesson 85 applies this to roles).</li>
   <li><b>Attackers copy your words.</b> A planted passage written with the question’s words passes a word-based evidence check. Evidence checks reduce mistakes; they are not a defence against someone writing into your collection.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where refusing is the right answer", body='''
  <ul>
   <li><b>Medical and maintenance assistants</b> answer only from approved manuals and say when a question is outside them.</li>
   <li><b>Customer support bots</b> hand over to a person when their documents do not cover the question.</li>
   <li><b>Exam-marking and legal tools</b> flag an answer without a source rather than guess.</li>
  </ul>
  <p>The pattern to remember: decide what a wrong answer costs, then set the refusal point from measured coverage and risk.</p>
'''))

ROUTE = [("When to refuse", "Sections 1–3 · refusals, signals of missing evidence, the threshold", ["why", "signals", "threshold"]),
         ("Check the answer", "Sections 4–5 · dropping weak sentences, the support check", ["trim", "support"]),
         ("Try and secure it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why did the best sentence score fail to spot unanswerable questions?", ["It is relative: a common word can hold all the known rarity", "It was computed on a different and much smaller set of chunks for each question", "It takes far too long to compute on a small board like a Raspberry Pi", "It only works for long questions"], 0, "“capital of Australia”: australia is unknown, so “capital” scores 1.0.",
   [None, "Same chunks.", "It is fast.", "Length is not the reason."]],
  ["At τ = 3.0 nothing unanswerable got through. What did it cost?", ["Nothing at all, because every answerable question still got its answer", "The answers became far longer and slower to read on a phone", "35 of 60 answerable questions were refused", "The search itself became much slower for every question"], 2, "Refusing the last few wrong answers refused most right ones.",
   ["It cost a lot.", "Length did not change.", None, "Search is the same."]],
 ],
 "q2": [
  ["Which damage did the support check catch every time?", ["One rare word swapped in from another lesson of the course", "A chunk from another lesson cited", "One number changed to a nearby number", "None of them, every kind slipped through sometimes"], 1, "176 of 176 at every setting.",
   ["Only at 1.0, nearly.", None, "9 of 72 slipped through.", "One was always caught."]],
  ["Why not always require every word to be in the chunk?", ["It would let far too many changed numbers slip through unnoticed", "It is much too slow to run on every sentence of every answer", "Honest rewording would be refused too", "It misses citations that point to the wrong chunk"], 2, "The strict rule catches swaps and would also refuse paraphrases; we could not measure that side without a model.",
   ["Numbers are checked separately.", "Microseconds.", None, "It catches them."]],
 ],
 "final": [
  ["What is abstention?", ["Refusing to answer when evidence is missing", "Answering every question as quickly as the model can manage", "Removing words like “the” and “of” from the question", "Skipping the search step to save time"], 0, "“The sources I have do not cover that.”",
   [None, "The opposite.", "That is tokenising.", "It needs the search."]],
  ["Which signal separated answerable from unanswerable best?", ["The number of words in the question, counted before any search", "The best sentence score from the answer step", "Top BM25 score per question word", "The number of chunks in the collection"], 2, "0.923 against 0.618.",
   ["Not measured.", "0.618, near guessing.", None, "Not a signal here."]],
  ["Why can the unknown-word rule refuse answerable questions?", ["Because the collection holds far too many different words to check", "Another form of a word, like kilogram for kilograms", "Because BM25 gives rare words no weight at all", "Because it runs only after the answer is written"], 1, "Matching the first five letters cut false refusals from 9 to 4.",
   ["No.", None, "BM25 rewards them.", "It runs before."]],
  ["Why might the unknown-word rule do worse on real users?", ["Because it needs an internet connection to look words up", "Because it picks its answers at random", "Because real users only ever ask easy questions", "We wrote the 30 knowing the collection; real ones often use known words"], 3, "The five it missed used known words.",
   ["It is offline.", "It is not random.", "Not the reason.", None]],
  ["What did dropping weak sentences change?", ["It lost about a third of the answers that held the words", "Citations fell from 137 to 109, no answer lost", "It found several new answers that search had missed", "It doubled the number of words in each answer"], 1, "Citation share to the answer rose from 33.6% to 42.2%.",
   ["No answer was lost.", None, "Same answers.", "Fewer words."]],
  ["At 0.8, a changed number passed the check 9 times in 72. Why?", ["The new number appeared elsewhere in the chunk", "The check ignores every number in the sentence entirely", "The chunks of the course hold no numbers at all", "The check was switched off for those sentences"], 0, "Checking that a number is in the chunk is not checking that it is the right one.",
   [None, "It checks them.", "They do.", "It ran."]],
  ["Which refusal message is safe when the user cannot see a document?", ["“That is in a restricted report.”", "“Ask for clearance to read report 7.”", "“That report exists but is hidden.”", "“The sources I can show you do not cover that.”"], 3, "Say nothing about what exists beyond the user’s view.",
   ["It leaks that it exists.", "It leaks a name.", "It leaks existence.", None]],
  ["Why run the evidence check before the answer step?", ["Because the answer step cannot read the search scores at all", "So that a refused question costs no model time", "So the answer comes out longer and more complete", "It must run after the answer, never before"], 1, "On a small board that saves seconds a question.",
   ["It can; that is not why.", None, "Length is not the aim.", "Before is the point."]],
 ],
}

STEPSJS = r'''
const VS=[['Q1','how well does a flashlight point at its target','acc'],['Evidence','no unknown word; BM25 per word 3.24 ≥ 1.5: answer','ok'],
 ['Trim','keep [1] 0.84; drop 0.39 and 0.14 (under half of 0.84)','ok'],['Support','[1]: all words and numbers are in L01#8: accept','ok'],
 ['Q2','what is the capital of Australia','acc'],['Evidence','“australia” is not in the collection: refuse, before any answer is written','bad'],
 ['Reply','“The sources I have do not cover that.”','chk']];
function drawV(st){let h='';VS.slice(0,Math.max(0,st)).forEach((r,i)=>{const c=r[2]==='ok'?'var(--ok)':r[2]==='bad'?'var(--hot)':'var(--acc)';const y=10+i*41;
 h+=`<rect x="14" y="${y}" width="392" height="35" rx="8" style="fill:color-mix(in srgb,${c} 18%,transparent);stroke:${c}"/><text x="26" y="${y+22}" style="font:12.5px var(--f-body);fill:var(--ink)">${r[0]}: ${r[1].slice(0,54)}</text>`});return h}
AM.stepper('vasteps',{steps:VS.map(x=>[x[0],x[1],'']),draw:drawV});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const LA=@@A@@, LU=@@U@@;
function go(){const s=+$('vsig').value,t=+$('vt').value,uk=$('vu').checked;$('vtv').textContent=t.toFixed(2);
 let ans=0,ok=0,un=0;for(const q of LA){if((uk&&q[3])||q[s]<t)continue;ans++;ok+=q[2]}for(const u of LU){if((uk&&u[2])||u[s]<t)continue;un++}
 $('vres').innerHTML=`<div><span>Answerable answered</span><b class="num">${ans} of 60</b></div><div><span>With / without the answer words</span><b class="num">${ok} / ${ans-ok}</b></div><div><span>Answerable refused</span><b class="num">${60-ans}</b></div><div><span>Unanswerable answered</span><b class="num">${un} of 30</b></div>`}
['vsig','vt','vu'].forEach(i=>$(i).oninput=go);go();
'''.replace("@@A@@", json.dumps(R["lab"]["a"])).replace("@@U@@", json.dumps(R["lab"]["u"]))

LESSON = dict(
    num=83, slug="83-validation", stage=13, stage_name="Build agentRAG end to end", concept="validation",
    title="Validation and refusing without evidence", short="Validation and refusing",
    lede="Decide when to answer and when to say the sources do not cover a question, then check every answer sentence against the chunk it cites. You will measure three signals of missing evidence on 90 questions, set a refusal threshold from coverage and risk, and see what a support check catches and misses.",
    minutes=45, needs="needs Lessons 65 and 82",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-83-validation.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build the checks: signals of missing evidence, the refusal threshold, dropping weak sentences, and a support check tested against damaged sentences.",
    keyterms=[("abstention", "abstention"), ("selective-answering", "coverage and risk"), ("support-check", "support check"), ("hallucination", "hallucination")],
    prev=("Lesson 82 · Grounded answers with citations", "Cite every sentence.", "../82-synthesis-citations/"),
    next=("Lesson 84 · Evaluating the whole system", "Retrieval, answers and agent runs, measured together.", "../84-rag-evaluation/"),
    next_text="Lessons 82 and 83 each measured one part. Lesson 84 measures the whole system at once, compares judges with 20 answers marked one by one, and shows where judges are biased.",
    read='Chip Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 4, on evaluating AI systems: defining what a good answer is, and checking factual consistency against the sources; then look again at the Self-RAG and CRAG walk-throughs from Lesson 65.',
)

CHEAT = dict(
    lede="When to refuse, how to set the threshold, and what a support check catches, with what each measured. Prints on one sheet.",
    key_aria="refuse when a question word is unknown or the BM25 score per word is below a threshold; then check each sentence's words and numbers against its cited chunk",
    key=[(None, "unknown word or BM25 ÷ words < τ", "Refuse", "before any answer"), ("Support", "share of words in chunk, all numbers", "Coverage", "answered ÷ asked")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#abstention">Abstention</a> is a real answer. Set the refusal point from measured <a href="../../../glossary/#selective-answering">coverage and risk</a>, and check each sentence with a <a href="../../../glossary/#support-check">support check</a>: supported means it came from the sources, not that it is true.</p>'),
     dict(h="Measured, 60 + 30 questions", body=f'<table><tr><td>AUC best sentence / BM25</td><td class="eq">0.618 / 0.923</td></tr><tr><td>never refuse</td><td class="eq">30 of 30 wrongly answered</td></tr><tr><td>unknown word, τ 1.5</td><td class="eq">3 of 30; 5 of 60 refused</td></tr><tr><td>τ 3.0</td><td class="eq">0 of 30; 35 of 60 refused</td></tr></table>'),
     dict(h="Support check, 176 sentences", body='<table><tr><td>copied</td><td class="eq">all pass</td></tr><tr><td>wrong chunk cited</td><td class="eq">all caught</td></tr><tr><td>changed number</td><td class="eq">63 of 72</td></tr><tr><td>one word swapped, 0.8</td><td class="eq">35 of 171</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Honest rewording vs strict checks: measure on your model.</li><li>Refusals must not leak hidden documents.</li><li>Attackers copy your words.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>if unknown(q, stem=True) or top_bm25 / n_words < TAU:\n    return "The sources I have do not cover that."\nkeep = [p for p in parts if p.score >= 0.5 * best]\nok = all(support(p.text, chunk[p.cite])[2] for p in keep)</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab."
REF = open(os.path.join(HERE, "l83_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C2 = "R = {}\n" + part("# ---------- evidence for answering: best sentence score and top BM25 score per word of the question\n", "# ---------- the threshold sweep") + '''
print("chance an answerable question scores higher:", R["auc"])
for q in ("what is the capital of Australia", Q[0]["question"]):
    e = evidence(q); print(f"{q!r}: best sentence {e['best']:.2f}, BM25 per word {e['bm25']:.2f}")'''
C3 = "import random\n" + part("# ---------- the threshold sweep on the best sentence score\n", "R[\"scores_unanswerable\"]") + "\n" + part("# ---------- a third signal: a question word the collection never uses\n", "# ---------- drop weak sentences") + '''
print(R["unknown"]); print("missed:", R["unknown_examples"]["unanswerable_missed"])
for r in [R["sweep"][0]] + R["sweep_combined"]: print(r)'''
C4 = part("# ---------- drop weak sentences: keep a sentence only if it scores at least half the best\n", "# ---------- a support check") + "\nprint(R[\"trim\"])"
C5 = part("# ---------- a support check that does not assume copying\n", "t0 = time.perf_counter()") + '''
for need, row in R["support"].items(): print(f"needs {need}: " + ", ".join(f"{k} {v[0]} of {v[1]}" for k, v in row.items()))'''
NOTEBOOK = [
 ("md", "## 1. The course corpus, the Stage 13 kit and 30 unanswerable questions"),
 ("code", K.KIT),
 ("md", "## 2. What tells you the evidence is missing"),
 ("code", C2),
 ("md", "## 3. The refusal threshold, and a question word the collection never uses"),
 ("code", C3),
 ("md", "## 3b. Choose the threshold on one half, report it on the other"),
 ("code", "R = R if 'R' in dir() else {}\n" + REF.split("# ---------- choose the threshold on half the questions, report it on the other half (heldout.py in the experiment folder)\n", 1)[1] + "\nprint(R['heldout'])"),
 ("md", "## 4. Drop the sentences that only share a word"),
 ("code", C4),
 ("md", "## 5. A support check, tested on damaged sentences"),
 ("code", C5),
 ("md", "## Try changing this\n\n- Use the first 4 letters instead of 5 in `unknown`. How many answerable questions does it still refuse, and how many unanswerable ones get through?\n- In `support`, weight each word by its idf before taking the share. Does one swapped rare word get caught at 0.8 now?\n- Keep sentences at 0.3 of the best instead of 0.5. What happens to the citations?"),
]
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l83_yt.py"))

F = "../lessons/83-validation/"
TERMS = [
 dict(id="abstention", name="Abstention", also="refusal, “I don’t know”", defn="Declining to answer when the sources do not hold enough evidence, instead of guessing.",
      phys="With no refusal all 30 unanswerable questions got an answer; refusing on an unknown word or a low BM25 score cut that to 3 while refusing 5 of 60 answerable ones.", first=(F + "#why", "Lesson 83 · 1 “I don’t know” is an answer"), rel=["selective-answering", "support-check"]),
 dict(id="selective-answering", name="Coverage and risk", also="selective answering, selective prediction", defn="Coverage is the share of questions a system answers; risk is the share of those answers that are wrong. A refusal threshold trades one for the other.",
      phys="At τ = 3.0 no unanswerable question got through, but 35 of 60 answerable ones were refused.", first=(F + "#threshold", "Lesson 83 · 3 Choosing when to refuse"), rel=["abstention", "precision"]),
 dict(id="support-check", name="Support check", also="groundedness check, attribution check", defn="A test that each answer sentence is backed by the passage it cites, for example that its words and numbers appear there.",
      phys="Ours caught every wrong citation and 63 of 72 changed numbers, but only 35 of 171 single swapped words when it needed 80% of the words.", first=(F + "#support", "Lesson 83 · 5 A support check"), rel=["citation", "hallucination"]),
]
