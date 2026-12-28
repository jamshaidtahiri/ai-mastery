"""Paper walk-through · Corrective Retrieval Augmented Generation (Yan, Gu, Zhu and Ling, 2024), with Lesson 65.
Read in arXiv 2401.15884 (abstract and PDF), 28 Dec 2026: a lightweight retrieval evaluator, fine-tuned T5-large (about 0.77B), scores each
question-document pair from -1 to 1, trained with PopQA's gold Wikipedia titles as positives and similar-looking retrieved passages as
negatives (4.2, B.3); upper and lower thresholds set by experiment, for PopQA 0.59 and -0.99; Correct if any document scores above the
upper, Incorrect if all score below the lower, Ambiguous otherwise (4.3); Correct: refine the documents; Incorrect: discard them and use web
search; Ambiguous: both (4.3); refinement: split documents into strips of a few sentences, score each with the evaluator, drop strips below
-0.5 (top 5 kept), join the rest in order (4.4, B.3); web search: ChatGPT rewrites the question as at most three keywords, Google Search API,
top 5 pages, Wikipedia preferred, refined the same way (4.5). Datasets PopQA (1,399 long-tail questions), Biography (FactScore), PubHealth,
Arc-Challenge (5.1). PopQA accuracy, Table 1: LLaMA2-hf-7b RAG 50.5, CRAG 54.9; SelfRAG-LLaMA2-7b RAG 52.8, CRAG 59.8, Self-RAG 54.9,
Self-CRAG 61.8. Evaluator accuracy on PopQA, Table 4: T5 evaluator 84.3; ChatGPT 58.0, with chain of thought 62.4, few-shot 64.7.
Re-implementation (Intel Xeon 2.80 GHz, NumPy, p65b_ref.py with l65_ref.py; results p65b_results.json): 60 course questions; thresholds
grid 0.3 to 0.9 (28 pairs): answers in context 47 to 54, words 498 to 1,005; second source answered by the whole question 52, by its 1, 2,
3, 5 rarest words 38, 39, 48, 50 (3, 2, 1, 3, 3 of the 8 top-3 misses; ties broken alphabetically); strips kept 3, 6, 12, 20, 30, 50: 34, 37, 46, 47, 49, 52 answers at
71, 140, 261, 401, 594, 1,020 words; evaluator features, chance a miss scores below a hit / pair accuracy: word overlap only 0.615 / 96.7%,
all seven 0.642 / 96.7%, the two meaning features only 0.731 / 92.0%."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox
from lessons import s10common as K
from lessons import s9common as K9

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "p65b_results.json")))
G = "../../glossary/#"
L65 = "../../lessons/65-reflection/"
URL = "https://arxiv.org/abs/2401.15884"
GR = R["grid"]; RW = R["rewrite"]; RM = R["rewrite_on_misses"]; KP = R["keep"]; FE = R["features"]

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2024", body=f'''
  <p>A RAG system is only as good as what search returns, and plain RAG uses whatever comes back. When search fails, the model is handed the wrong passages and often answers from them anyway. Self-RAG (see its <a href="../self-rag/">walk-through</a>) teaches the model to judge passages, but that means training the whole generator.</p>
  <p>Corrective RAG, or CRAG (Shi-Qi Yan, Jia-Chen Gu, Yun Zhu and Zhen-Hua Ling, <a href="{URL}">arXiv 2401.15884</a>), keeps the generator as it is and puts a small, separate <a href="{G}retrieval-evaluator">evaluator</a> in front of it. The evaluator grades what search returned and picks one of three actions. The abstract calls it plug-and-play: it can sit in front of any RAG system.</p>
  <h3>How to read it</h3>
  <p>Read the abstract and section 1, then section 4 with Figure 2: the evaluator (4.2), the actions (4.3), refinement (4.4) and web search (4.5). Table 1 in section 5 has the main results, Table 4 the evaluator against ChatGPT. Appendix B.3 gives the settings. <a href="{L65}#grade">Lesson 65, sections 3 to 5</a> is the short version.</p>
'''))

S.append(dict(id="method", toc="The method", h2="Section 4: grade, act, refine", body='''
  <ol>
   <li><b>Grade (4.2).</b> A fine-tuned T5-large, about 0.77 billion parameters, reads the question with each retrieved document, about ten of them, and gives a score from −1 to 1. It was trained on PopQA with the right Wikipedia page as a positive and similar-looking wrong pages as negatives.</li>
   <li><b>Act (4.3).</b> Two thresholds, set by experiment (0.59 and −0.99 for PopQA), turn the scores into one action. <b>Correct:</b> some document scores above the upper threshold, so keep what search found, refined. <b>Incorrect:</b> every document scores below the lower one, so throw them all away and search the web instead. <b>Ambiguous:</b> anything between, so use both.</li>
   <li><b>Refine (4.4).</b> Cut each document into strips of a few sentences, score every strip with the same evaluator, drop those below a threshold, and join the rest in their original order. The paper calls this decompose-then-recompose.</li>
   <li><b>Search elsewhere (4.5).</b> For the web search, ChatGPT rewrites the question as at most three keywords. The top five pages from the Google Search API are fetched, Wikipedia preferred, and refined the same way.</li>
  </ol>
  <p>Think of a drone inspector handed a stack of photos for a report. They look at each one first. If some are clearly of the right bridge, they crop those to the part that matters. If none are, they go and take new photos. If unsure, they use both.</p>
'''))

S.append(dict(id="results", toc="Results", h2="Section 5: what it achieved", body='''
  <ul>
   <li><b>Accuracy.</b> On PopQA, with a Llama 2 7B generator, CRAG scored 54.9% against 50.5% for plain RAG. With the Self-RAG 7B generator, 59.8% against 52.8%. Put in front of Self-RAG itself (Self-CRAG), 61.8% against 54.9% (Table 1). The paper also reports gains on Biography, PubHealth and ARC-Challenge.</li>
   <li><b>The judge.</b> On PopQA the T5 evaluator judged relevance right 84.3% of the time. ChatGPT prompted for the same judgement got 58.0%, 62.4% with chain-of-thought and 64.7% with examples (Table 4). A small model trained for the job beat a large general one.</li>
  </ul>
  <p>Two cautions. The fallback and the query rewriter are closed services, ChatGPT and Google Search, which an offline system cannot use. And the evaluator is trained on PopQA itself, so its strength on other kinds of questions has to be measured again.</p>
'''))

def grow(r): return f'<tr><td class="num">{r["up"]}</td><td class="num">{r["low"]}</td><td class="num">{r["ambiguous"]}</td><td class="num">{r["incorrect"]}</td><td class="num">{r["right"]} of 60</td><td class="num">{r["words"]:,}</td></tr>'
PICK = [g for g in GR if (g["up"], g["low"]) in [(0.5, 0.4), (0.6, 0.4), (0.7, 0.4), (0.8, 0.4), (0.9, 0.4), (0.7, 0.7), (0.9, 0.9)]]
S.append(dict(id="reimpl", toc="Our re-implementation", h2="Re-tested on the course: each part varied", body=f'''
  <p>Lesson 65 built CRAG’s parts on the 60 course questions, all offline: a small evaluator (logistic regression on seven features), the same lessons cut by heading as the second source, and the three rarest question words as the rewritten query. Here each part is varied in turn.</p>
  <p><b>Thresholds.</b> We tried 28 pairs between 0.3 and 0.9. A few of them:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>upper</th><th>lower</th><th>ambiguous</th><th>incorrect</th><th>answer in context</th><th>words</th></tr></thead><tbody>{"".join(grow(r) for r in PICK)}</tbody></table></div>
  <p>Raising the upper threshold sends more questions to “ambiguous”, which adds the second source. That finds two more answers at the cost of many more words: 54 at 833 words with an upper threshold of 0.8, against 52 at 575 words with 0.5. Raising the lower one throws away good passages: 47 with both at 0.9. These thresholds were chosen on the same 60 questions they are measured on, so the best row flatters itself.</p>
  <p><b>The rewritten query.</b> “Plain search” here means the first search, BM25 over the 200-word chunks, top three. The second source is the same lessons cut at their headings, searched with its own BM25. Searching the second source with the whole question found the answer for {RW["whole question"]} of 60, with the three rarest words {RW["3 rarest words"]}, with one word {RW["1 rarest words"]}. For the 8 questions that plain search missed, the whole question found {RM["whole question"]} and three words {RM["3 rarest words"]}. Keyword queries suit a web search engine. Our BM25 did better with every word.</p>
  <p><b>How much refinement keeps.</b> Keeping the best 3, 6, 12, 20, 30 and 50 sentences of the top ten passages put the answer in the context for {", ".join(str(v["right"]) for v in KP.values())} questions, at {", ".join(f'{v["words"]:,}' for v in KP.values())} words.</p>
  <p><b>What the evaluator looks at.</b> The chance that a question search missed scores below one it answered, where 0.5 is guessing: word-overlap features alone {FE["word overlap only (5)"][0]}, all seven {FE["all seven"][0]}, the two meaning features alone {FE["meaning only (2)"][0]}. The meaning features judged single pairs worse ({FE["meaning only (2)"][1] * 100:.1f}% against {FE["all seven"][1] * 100:.1f}%) but were best at spotting the failures. They were the only evidence BM25 had not already used. Adding them to the five overlap features did not help (0.642 for all seven against 0.731 for the two alone), because the overlap features, which BM25 had already used, dominated the fit. That is CRAG’s real point, seen at toy size: a judge helps only through what it knows that the searcher did not, so give it that evidence and little else.</p>
  {quizbox("q1")}
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem and how to read it", ["problem"]),
         ("The method and results", "Sections 2–3 · grade, act, refine; what it achieved", ["method", "results"]),
         ("Our test", "Section 4, the quiz, then the notebook", ["reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why did the meaning features spot search failures best?", ["Because they judged each single pair more accurately than all seven together", "They were the only evidence BM25 had not already used", "They are faster", "They were trained longer"], 1, "Different evidence catches the other method’s mistakes.",
   ["They judged pairs worse: 92.0% against 96.7%.", None, "Not the point.", "Same training."]],
  ["Why did the whole question beat three keywords in our second search?", ["Because three keywords is too long for BM25 to handle in a single search", "BM25 uses every word it is given; keyword queries suit web engines", "The index was different", "By chance"], 1, "52 of 60 against 48.",
   ["BM25 takes any length.", None, "Same index.", "Consistent across rows."]],
 ],
 "final": [
  ["What is CRAG’s retrieval evaluator?", ["The generator model itself, asked to grade every passage it reads", "A fine-tuned T5-large, about 0.77B, scoring each question-document pair", "Google Search", "BM25"], 1, "Small, separate, trained for one job.",
   ["That is closer to Self-RAG.", None, "That is the fallback.", "That is a retriever."]],
  ["What does CRAG do when every document scores below the lower threshold?", ["It refines the documents into strips and answers from the best of them", "Discards them and searches the web", "Answers from memory", "Stops"], 1, "Incorrect: search elsewhere.",
   ["That is Correct.", None, "No.", "No."]],
  ["What is decompose-then-recompose?", ["Splitting the question into parts and answering each of them one by one", "Cutting documents into strips, keeping the best-scored, joining them in order", "Rewriting the query", "Training the evaluator"], 1, "Refinement of what is kept.",
   ["That is a different method.", None, "That is 4.5.", "That is 4.2."]],
  ["How did the T5 evaluator compare with ChatGPT on PopQA relevance?", ["ChatGPT was better, because it is a far larger general model", "84.3% against 58.0 to 64.7%", "Equal", "Not compared"], 1, "Table 4.",
   ["The small one won.", None, "No.", "Compared."]],
  ["With the Self-RAG 7B generator, how much did CRAG add over plain RAG on PopQA?", ["Nothing, because Self-RAG already grades passages for itself", "7.0 points: 59.8% against 52.8%", "20 points", "It lowered accuracy"], 1, "Plug-and-play in front of any generator.",
   ["It still helped.", None, "Too much.", "It helped."]],
  ["What must change to run CRAG offline?", ["Nothing, because every part of CRAG runs on a single local machine already", "The fallback and query rewriter, which are closed online services", "The thresholds only", "The datasets"], 1, "Use a trusted local collection and a local rewriter.",
   ["ChatGPT and Google Search are online.", None, "Not only.", "No."]],
 ],
}

NB_TOP = ("This notebook re-tests CRAG's parts at toy size on the course questions. It is plain Python and NumPy, so it runs in the browser lab; "
          "the first cell fetches the course text and trains the evaluators, which takes a minute or two there.")
L65REF = open(os.path.join(HERE, "l65_ref.py"), encoding="utf-8").read()
REF = open(os.path.join(HERE, "p65b_ref.py"), encoding="utf-8").read()
def part(s, a, b): return s.split(a, 1)[1].split(b, 1)[0].strip("\n")
C1 = K.KIT + "\n" + K9.TFIDF + "\nimport math, statistics as st\nR = {}\nCH = build_chunks(D, chunk_headings); bh = BM25([c[\"text\"] for c in CH])\n" + \
     part(L65REF, 'CH = build_chunks(D, chunk_headings); bh = BM25([c["text"] for c in CH])       # the second source: the same lessons cut by heading\n', "# ---------- reflection on answers") + \
     '\nprint("evaluators trained; three actions ready, upper", UP, "lower", LOW)'
C2 = '''print(f"{'upper':>6}{'lower':>7}{'ambiguous':>11}{'incorrect':>11}{'answers':>9}{'words':>7}")
for u in (0.5, 0.6, 0.7, 0.8, 0.9):
    for l in (0.4, 0.7):
        if l > u: continue
        UP, LOW = u, l; rs = [run_q(i, "three actions") for i in range(len(Q))]
        print(f"{u:>6}{l:>7}{sum(r['act'] == 'ambiguous' for r in rs):>11}{sum(r['act'] == 'incorrect' for r in rs):>11}{sum(r['right'] for r in rs):>9}{np.mean([r['words'] for r in rs]):>7.0f}")
UP, LOW = 0.6, 0.4'''
C3 = part(REF, "UP, LOW = 0.6, 0.4\n", 'R3["rewrite"] =') + '''
print("whole question:", sum(has(second(q, whole=True), q) for q in Q), "of 60")
for n in (1, 2, 3, 5): print(n, "rarest words:", sum(has(second(q, n), q) for q in Q), "of 60;", sum(has(second(q, n), q) for q, h in zip(Q, hit3) if not h), "of the", int((~hit3).sum()), "misses")'''
C4 = '''for k in (3, 6, 12, 20, 30, 50):
    print(f"keep {k:>2} strips: answer in context {sum(has(refine(i, k), Q[i]) for i in range(len(Q)))} of 60, {np.mean([W(refine(i, k)) for i in range(len(Q))]):,.0f} words")'''
C5 = part(REF, "# which features: the five word-overlap ones alone, against all seven\n", 'R3["features"] =') + '''
for name, cols in (("word overlap only", [0, 1, 2, 3, 4]), ("all seven", list(range(7))), ("meaning only", [5, 6])):
    a, acc = auc_with(cols); print(f"{name:<18} chance a miss scores below a hit {a:.3f}, pairs judged right {acc:.3f}")'''

NOTEBOOK = [
 ("md", "## 1. The course, the evaluators and the three actions from Lesson 65"),
 ("code", C1),
 ("md", "## 2. The thresholds"),
 ("code", C2),
 ("md", "## 3. The rewritten query for the second search"),
 ("code", C3),
 ("md", "## 4. How much refinement keeps"),
 ("code", C4),
 ("md", "## 5. What the evaluator looks at"),
 ("code", C5),
 ("md", "## Try changing this\n\n- Choose the thresholds on the first 30 questions and measure them on the other 30. How much of the gain is left?\n- Refine into strips of two sentences instead of one. Do the six answers that cross a sentence boundary come back?\n- Train the evaluator on the meaning features only and run the three actions with it."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "p65b_yt.py"))

LESSON = dict(
    num=65, slug="crag", stage=10, stage_name="Single agents: loops, tools and memory", concept="reflection",
    title="Corrective Retrieval Augmented Generation (2024)", short="CRAG",
    lede="The 2024 paper that put a small, separate judge in front of any RAG system: grade what search returned, then use it, replace it or add to it. Read it section by section, then vary each of its parts on the course, offline.",
    minutes=25, needs="read after Lesson 65 and the Self-RAG walk-through",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-crag.ipynb",
    nb_note="This notebook is plain Python and NumPy, so it runs in the browser lab or anywhere else; it fetches the course text on first run.",
    nb_intro="Re-test the paper's parts at toy size: the two thresholds, the rewritten query, how much refinement keeps, and which features the evaluator needs.",
    keyterms=[("retrieval-evaluator", "retrieval evaluator"), ("knowledge-refinement", "knowledge refinement")],
    prev=None,
    next=("Lesson 65 · Reflection, Self-RAG and CRAG", "Back to the lesson this paper belongs to.", "../../lessons/65-reflection/"),
    next_text="Back to Lesson 65, or on to Lesson 66, which measures agents over many runs.",
    read=f'Yan, Gu, Zhu and Ling, <a href="{URL}">Corrective Retrieval Augmented Generation</a> (arXiv 2401.15884). Free to read.',
)
TERMS = []
