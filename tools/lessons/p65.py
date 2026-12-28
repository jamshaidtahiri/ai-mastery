"""Paper walk-through · Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (Asai, Wu, Wang, Sil and
Hajishirzi, 2023), with Lesson 65.
Read in arXiv 2310.11511 (abstract and PDF), 28 Dec 2026: reflection tokens Retrieve (yes, no, continue), IsRel (relevant, irrelevant),
IsSup (fully, partially, no support), IsUse (5 to 1), Table 1; critic data from GPT-4, about 4k to 20k examples per token type, critic
from Llama 2 7B (3.2.1); generator Llama 2 7B and 13B trained on about 150k examples (145,619 in A.2) (3.2.2, 4.3); inference: retrieve
when the normalised probability of Retrieve=yes passes a threshold (0.2 by default, 0 for ALCE), segment-level beam search (width 2), score
= segment probability plus weighted critique probabilities, weights 1.0, 1.0, 0.5 for IsRel, IsSup, IsUse (3.3, 4.3); datasets PubHealth,
ARC-Challenge, PopQA, TriviaQA-unfiltered, biographies (FactScore), ASQA (4.1); PopQA accuracy, Table 2: Llama2-chat 13B 20.0 without and
51.8 with retrieval, ChatGPT 29.3 and 50.8, Self-RAG 7B 54.9, 13B 55.8; PubHealth: Llama2-chat 13B 49.4 and 52.1, ChatGPT 70.1 and 54.7,
Self-RAG 7B 72.4, 13B 74.5.
Re-implementation (Intel Xeon 2.80 GHz, NumPy, p65_ref.py with l65_ref.py; results p65_results.json): course questions, one candidate
sentence per passage of the top five, chosen by 1/rank + w_rel IsRel + w_sup IsSup + w_use IsUse (our evaluators): a right candidate exists
for 35 of 60; the first passage's 32; the paper's weights 32; every weight in a 48-point grid 31 or 32. Retrieve decision from question
words, leaving one out: 86 of 86 (26 workshop tasks, 60 course questions). Workshop, exact support critic, n runs as candidates, 40 per task:
slip 0.10, n = 1, 3, 5: critic 89.7 / 97.3 / 97.4%, majority vote 89.7 / 95.5 / 97.2%; slip 0.20: 81.4 / 96.8 / 97.2% against 81.4 / 91.1 / 95.2%."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox
from lessons import s10common as K
from lessons import s9common as K9

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "p65_results.json")))
G = "../../glossary/#"
L65 = "../../lessons/65-reflection/"
URL = "https://arxiv.org/abs/2310.11511"
def pc(v): return f"{v * 100:.1f}%"
SE = R["select"]

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2023", body=f'''
  <p>Retrieval-augmented generation (RAG) as Stage 9 built it searches for every question and pastes in a fixed number of passages, whether or not search was needed and whether or not what came back is any good. The abstract puts it plainly: this can make a model less versatile or lead to unhelpful answers.</p>
  <p>Self-RAG (Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil and Hannaneh Hajishirzi, <a href="{URL}">arXiv 2310.11511</a>) trains one model to decide when to search and to judge, as it writes, both the passages and its own output. It does this by writing special words, reflection tokens, alongside its text.</p>
  <h3>How to read it</h3>
  <p>Read the abstract and section 1, then section 3 with Table 1 (the tokens) and Figure 1 (the flow). Section 3.2 is how the critic and the generator are trained, 3.3 how they are used. Table 2 in section 5 has the main results. <a href="{L65}#selfrag">Lesson 65, section 6</a> is the short version.</p>
'''))

S.append(dict(id="tokens", toc="Reflection tokens", h2="Section 3: four questions the model asks itself", body='''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>token</th><th>reads</th><th>asks</th><th>values</th></tr></thead><tbody>
   <tr><td>Retrieve</td><td>the question, and what is written so far</td><td>Should I search now?</td><td>yes, no, continue</td></tr>
   <tr><td>IsRel</td><td>the question and one passage</td><td>Does this passage help?</td><td>relevant, irrelevant</td></tr>
   <tr><td>IsSup</td><td>the question, the passage and the new text</td><td>Is what I wrote backed by the passage?</td><td>fully, partially, no support</td></tr>
   <tr><td>IsUse</td><td>the question and the answer</td><td>Is the answer useful?</td><td>5 down to 1</td></tr>
  </tbody></table></div>
  <p><b>Training (3.2).</b> Labelling text with these tokens by hand would be slow, so GPT-4 labels between about 4,000 and 20,000 examples for each kind of token. Those train a <b>critic</b>, initialised from Llama 2 7B. The critic then labels about 150,000 instruction-and-answer examples, with passages, and those train the <b>generator</b> at 7B and 13B. The finished generator writes the tokens itself, so no critic is needed when it is used.</p>
  <p><b>Using it (3.3).</b> At each segment of the answer the model first judges Retrieve. If the probability of “yes” passes a threshold (0.2 by default), it searches and writes one continuation for each passage, in parallel. Each continuation is scored by its own probability plus a weighted sum of the critique probabilities: 1.0 for IsRel, 1.0 for IsSup and 0.5 for IsUse by default. The best two are kept (a beam of width 2). Because the weights are applied when answering, not when training, a user can ask for more caution, such as more weight on IsSup, without retraining.</p>
'''))

S.append(dict(id="results", toc="Results", h2="Section 5: what it achieved", body='''
  <ul>
   <li><b>Short answers.</b> On PopQA, questions about less-known people and things, Self-RAG scored 54.9% (7B) and 55.8% (13B), against 51.8% for Llama2-chat 13B given the same passages and 50.8% for ChatGPT given them (Table 2). Without passages those two scored 20.0% and 29.3%.</li>
   <li><b>Fact checking.</b> On PubHealth, 72.4% and 74.5%, against 52.1% for Llama2-chat with passages and 54.7% for ChatGPT with them.</li>
   <li><b>Also measured:</b> ARC-Challenge, TriviaQA, biographies scored by FactScore and ASQA, with gains in factuality and in how often citations support the text.</li>
  </ul>
  <p>Two cautions when you read Table 2. The numbers compare against particular versions of other models in 2023. And the critic’s training labels came from GPT-4, a closed model, so the open weights of Self-RAG carry that teacher’s judgement.</p>
'''))

S.append(dict(id="reimpl", toc="Our re-implementation", h2="Re-tested on the course: the critic decides", body=f'''
  <p>With no language model we cannot train reflection tokens, but we can test the idea underneath: write several candidates, score each with critiques, keep the best. We tried it twice, with a weak critic and with an exact one.</p>
  <p><b>Course questions, weak critics.</b> For each question we took one candidate sentence from each of the top five passages and scored it with stand-ins for the tokens: IsRel from Lesson 65’s passage evaluator, IsSup from its sentence evaluator, IsUse as the share of question words in the sentence, and 1 ÷ rank in place of the model’s own probability. A right candidate existed for {R["any_right"]} of 60 questions. Taking the first passage’s candidate got {R["first_passage"]}. The paper’s weights got {R["paper_weights"]}. All 48 weight settings we tried got {R["grid_worst"]} or {R["grid_best"]}. Our stand-in critics were built from the same word overlap as the ranking, so they had little to add, and in this test weighting them changed almost nothing.</p>
  <p><b>The workshop, an exact critic.</b> Here IsSup can be checked exactly: is the answer one of the tool results (Lesson 65)? We ran each task n times as n candidates and kept the first answer the critic accepted, against a majority vote of the n answers. 40 trials a task, all 38 tasks:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>slip</th><th>candidates</th><th>kept by the critic</th><th>majority vote</th></tr></thead><tbody>
   {"".join(f'<tr><td class="num">{k.split()[0]}</td><td class="num">{k.split("=")[1]}</td><td class="num">{pc(v["critic"])}</td><td class="num">{pc(v["vote"])}</td></tr>' for k, v in SE.items())}
  </tbody></table></div>
  <p>Three candidates and an exact critic took a slip-0.20 agent from {pc(SE["0.20 n=1"]["critic"])} to {pc(SE["0.20 n=3"]["critic"])}, well ahead of voting. And the Retrieve decision was easy here: a classifier on question words, trained leaving each one out, told {R["retrieve_decision"]["n"]} questions apart, the 26 workshop tasks that need no search and the 60 course questions that do, {R["retrieve_decision"]["right"]} times in {R["retrieve_decision"]["n"]}. The 12 workshop tasks that also search were left out, because they need both. The paper’s method is only as good as its critic, which is why it spends most of its effort, and GPT-4’s labels, on training one.</p>
  {quizbox("q1")}
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem and how to read it", ["problem"]),
         ("The method and results", "Sections 2–3 · reflection tokens, what it achieved", ["tokens", "results"]),
         ("Our test", "Section 4, the quiz, then the notebook", ["reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why did critique weights change nothing on the course questions?", ["Because the weights used in the paper are wrong for very small models", "Our critics were built from the same word overlap as the ranking", "There were no candidates", "The beam was too wide"], 1, "A right candidate existed for 35, and every weighting found 31 or 32.",
   ["The weights were not the issue.", None, "Five a question.", "No beam here."]],
  ["With an exact critic, what did three candidates do at slip 0.20?", ["Nothing, because the extra candidates make exactly the same mistakes again", "Raised it from 81.4% to 96.8%, ahead of a 91.1% vote", "Made it worse", "Only helped voting"], 1, "The critic picks the supported answer.",
   ["Slips are independent between runs.", None, "Better.", "The critic helped more."]],
 ],
 "final": [
  ["What does the IsSup token judge?", ["Whether the passage is relevant to the question that was asked", "Whether the text just written is backed by the passage", "Whether to search", "How useful the answer is"], 1, "Fully, partially or no support.",
   ["That is IsRel.", None, "That is Retrieve.", "That is IsUse."]],
  ["Who labelled the critic’s training data?", ["People hired to read every example and label each kind of token", "GPT-4", "The generator itself", "Nobody; it is unsupervised"], 1, "About 4,000 to 20,000 examples per token type.",
   ["Too slow at that scale.", None, "The critic labels the generator’s data.", "It is supervised."]],
  ["What does the retrieval threshold control?", ["How many passages are pasted in for every single question that is asked", "When the model searches: if P(Retrieve = yes) passes it (0.2 by default)", "The beam width", "The critique weights"], 1, "Search only when needed.",
   ["The point is not to search every time.", None, "That is 2.", "Those are 1.0, 1.0 and 0.5."]],
  ["Why can a user change Self-RAG’s caution without retraining?", ["Because the model is retrained quickly on the user’s own device", "The critique weights are applied when answering, not when training", "It has no weights", "It asks the user"], 1, "More weight on IsSup means more caution.",
   ["No retraining is needed.", None, "It has three weights.", "No."]],
  ["On PopQA, how did Self-RAG 13B compare with ChatGPT given the same passages?", ["ChatGPT did better, because it is a much larger and newer model", "55.8% against 50.8%", "They were equal", "Not compared"], 1, "Table 2, 2023 versions.",
   ["Not in Table 2.", None, "No.", "Compared."]],
  ["What is the generator initialised from?", ["A model trained from nothing on Wikipedia alone for this one paper", "Llama 2, at 7B and 13B", "GPT-4", "T5"], 1, "Trained on about 150,000 critic-labelled examples.",
   ["No.", None, "GPT-4 labelled the critic’s data.", "That is CRAG’s evaluator."]],
 ],
}

NB_TOP = ("This notebook re-tests Self-RAG's idea at toy size: candidates scored by critics. It is plain Python and NumPy, so it runs in the browser lab; "
          "the first cell fetches the course text and trains the two evaluators, which takes a minute or two there.")
L65REF = open(os.path.join(HERE, "l65_ref.py"), encoding="utf-8").read()
REF = open(os.path.join(HERE, "p65_ref.py"), encoding="utf-8").read()
def part(s, a, b): return s.split(a, 1)[1].split(b, 1)[0].strip("\n")
C1 = K.KIT + "\n" + K9.TFIDF + "\nimport math, statistics as st\nR = {}\nCH = build_chunks(D, chunk_headings); bh = BM25([c[\"text\"] for c in CH])\n" + \
     part(L65REF, 'CH = build_chunks(D, chunk_headings); bh = BM25([c["text"] for c in CH])       # the second source: the same lessons cut by heading\n', "# how well does the best evaluator score") + \
     '\nprint("passage evaluator and sentence evaluator trained, leaving each question out")'
C2 = part(REF, 'sys.argv = ["x"]; exec(src)\n', 'R2 = {}') + '''
print("a right candidate exists for", sum(any(c["right"] for c in cs) for cs in CAND), "of 60")
print("first passage's candidate:", sum(bool(cs) and cs[0]["right"] for cs in CAND))
for w in [(1.0, 1.0, 0.5), (0, 2, 0), (2, 0, 0), (0, 0, 1), (0, 0, 0)]:
    print("weights IsRel, IsSup, IsUse =", w, "->", sum(bool(p) and p["right"] for p in (pick(cs, *w) for cs in CAND)), "right")'''
C3 = '''WT = [t["text"] for t in T if t["kind"] != "search"]; CQ = [q["question"] for q in Q]
texts = WT + CQ; lab = np.array([0] * len(WT) + [1] * len(CQ), float)
vocab = sorted({w for t in texts for w in tokens(t)}); ix = {w: i for i, w in enumerate(vocab)}
Xb = np.zeros((len(texts), len(vocab)))
for i, t in enumerate(texts):
    for w in tokens(t): Xb[i, ix[w]] = 1
hits = 0
for i in range(len(texts)):
    m = np.ones(len(texts), bool); m[i] = False; w = fit(Xb[m], lab[m], steps=500)
    hits += (prob(w, Xb[i]) >= 0.5) == (lab[i] == 1)
print("Retrieve decision from question words:", int(hits), "of", len(texts), "right")'''
C4 = part(L65REF, "asked by the program)\n", "def run_check(") + "\n" + part(REF, "from collections import Counter as Cn\n", "world.use_search(C, bm); TT = make_tasks(Q)") + '''
from collections import Counter as Cn
for p in (0.10, 0.20):
    for n in (1, 3, 5):
        m = StandIn(p_slip=p, seed=651); crit = vote = tot = 0
        for t in T:
            for _ in range(40):
                cs = [one(t, m) for _ in range(n)]
                ok = [a for a, r in cs if supported(t, a, r)]; crit += correct(t, ok[0] if ok else cs[0][0])
                vote += correct(t, Cn(str(a) for a, _ in cs).most_common(1)[0][0]); tot += 1
        print(f"slip {p:.2f}, {n} candidates: kept by the critic {crit / tot:.3f}, majority vote {vote / tot:.3f}")'''

NOTEBOOK = [
 ("md", "## 1. The course, the workshop, and Lesson 65's two evaluators"),
 ("code", C1),
 ("md", "## 2. Candidates for course questions, chosen by weak critics"),
 ("code", C2),
 ("md", "## 3. The Retrieve decision"),
 ("code", C3),
 ("md", "## 4. Candidates on the workshop, chosen by an exact critic"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Take two candidates from each of the top five passages. Does a right one exist more often, and do the weights start to matter?\n- Make the critic accept only numbers, and see what happens to comparison tasks.\n- Use 10 candidates at slip 0.40. Where does voting fail and the critic still work?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "p65_yt.py"))

LESSON = dict(
    num=65, slug="self-rag", stage=10, stage_name="Single agents: loops, tools and memory", concept="reflection",
    title="Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (2023)", short="Self-RAG",
    lede="The 2023 paper that trained one model to decide when to search and to judge, as it writes, its passages and its own answer. Read it section by section, then test its core idea, candidates chosen by critics, on the course and the workshop.",
    minutes=25, needs="read after Lesson 65",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-self-rag.ipynb",
    nb_note="This notebook is plain Python and NumPy, so it runs in the browser lab or anywhere else; it fetches the course text on first run.",
    nb_intro="Re-test the paper's idea at toy size: candidates scored with critique scores, a Retrieve decision, and candidates chosen by an exact critic against a majority vote.",
    keyterms=[("reflection", "reflection"), ("retrieval-evaluator", "retrieval evaluator")],
    prev=None,
    next=("Lesson 65 · Reflection, Self-RAG and CRAG", "Back to the lesson this paper belongs to.", "../../lessons/65-reflection/"),
    next_text="Back to Lesson 65, or on to the CRAG walk-through, which puts the judge outside the model.",
    read=f'Asai, Wu, Wang, Sil and Hajishirzi, <a href="{URL}">Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection</a> (arXiv 2310.11511). Free to read.',
)
TERMS = []
