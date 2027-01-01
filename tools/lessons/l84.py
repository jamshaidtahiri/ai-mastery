"""Lesson 84 · Evaluating the whole system.
Experiment (Intel Xeon 2.10 GHz, 4 cores, plain Python and NumPy; l84_ref.py, results l84_results.json). Scorecard on the 60 course questions
and 30 unanswerable ones, pipeline = refuse (unknown word or BM25 per word < 1.5), answer from top 5, drop sentences under half the best.
Retrieval: first 49, top 5 57, MRR@10 0.867, context recall (answer words in the top 5) 55, context precision (RAGAS style) 0.867. Answers:
55 answered, 34 with the answer words, 5 answerable refused, 3 of 30 unanswerable answered, faithfulness 1.0 (copied), 43.9% of citations to
a chunk holding the answer, 1.64 steps, p50 1.18 ms, p95 1.77 ms. With a retry (weak evidence -> search again with the 3 rarest words):
56, 34, 4, 5 of 30, 1.71 steps. 34 of 60 = 56.7% +- 12.8% (two standard errors). 20 answers (every third question) marked one by one by the
course's author, an AI assistant, against the question and its lesson: 12 right, 2 partly, 6 wrong. Program judges against "right": exact answer
words 18 of 20 agree, kappa 0.792; word-overlap F1 >= 0.3 13, 0.34; covers the question's words >= 0.6 11, 0.0. Adding two more sentences:
exact words 0.60 -> 0.75 mean (1 wrong answer now passes), F1 0.258 -> 0.171, coverage 0.725 -> 0.839 (2 wrong now pass).
Sources: RAGAS (ragas 0.4.4, Apache-2.0, PyPI, Jan 1 2027; metrics list: context precision, context recall, response relevancy, faithfulness
= supported claims / all claims, judged by a model); DeepEval 4.3.7 (Apache-2.0); Zheng and others, Judging LLM-as-a-Judge with MT-Bench and
Chatbot Arena (arXiv 2306.05685): position, verbosity and self-enhancement biases; GPT-4 judges agree with people over 80% of the time, the
level people agree with each other.
Reading: Huyen, AI Engineering, chapters 3 and 4 (evaluation methods; AI as a judge), and chapter 8's dataset advice."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, add_your_turns
from lessons import s13common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l84_results.json")))
def pc(v): return f"{v * 100:.1f}%"
CD = R["card"]; RT = CD["retrieval"]; SY = CD["system"]; SR = CD["system_retry"]; HD = R["hand"]; JG = HD["judges"]; VB = R["verbosity"]
MTB = "https://arxiv.org/abs/2306.05685"; RAGAS = "https://pypi.org/project/ragas/"; DEV = "https://pypi.org/project/deepeval/"
J1, J2, J3 = "exact words", "word overlap with the reference (F1)", "covers the question's words"

S = []
S.append(dict(id="why", toc="One number is not enough", h2="Why one number is not enough", body=f'''
  <p>A car’s dashboard has a speedometer, a fuel gauge and warning lights, because one number cannot tell you everything that matters. A search-and-answer system is the same. It can fail in search, in choosing sentences, in refusing, or in the agent’s steps, and each needs its own gauge. This lesson puts them on one <a href="{G}rag-scorecard">scorecard</a>, then asks the harder question: when there is no exact answer to compare with, who marks the answers, and can you trust the marker?</p>
'''))

S.append(dict(id="card", toc="The scorecard", h2="A scorecard for the whole system", body=f'''
  <p>The pipeline so far: refuse on an unknown word or weak evidence (Lesson 83, τ = 1.5), answer from the top 5 chunks, drop sentences under half the best. Run on the 60 course questions and the 30 unanswerable ones:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>part</th><th>gauge</th><th>value</th></tr></thead><tbody>
   <tr><td>search</td><td>a chunk with the answer ranked first / in the top 5</td><td class="num">{RT["hit1"]} / {RT["hit5"]} of 60</td></tr>
   <tr><td>search</td><td>mean reciprocal rank in the top 10</td><td class="num">{RT["mrr10"]}</td></tr>
   <tr><td>context</td><td>context recall: the answer words are in the top 5</td><td class="num">{RT["context_recall"]} of 60</td></tr>
   <tr><td>context</td><td>context precision: are the relevant chunks near the top?</td><td class="num">{RT["context_precision"]}</td></tr>
   <tr><td>answer</td><td>answered, and with the answer words</td><td class="num">{SY["answered"]}, {SY["right"]}</td></tr>
   <tr><td>answer</td><td><a href="{G}faithfulness">faithfulness</a>: sentences supported by their chunk</td><td class="num">{SY["faithfulness"]:.1f}</td></tr>
   <tr><td>answer</td><td>citations to a chunk holding the answer</td><td class="num">{pc(SY["citation_to_answer"])}</td></tr>
   <tr><td>refusal</td><td>answerable refused / unanswerable answered</td><td class="num">{SY["refused_answerable"]} of 60 / {SY["answered_unanswerable"]} of 30</td></tr>
   <tr><td>agent</td><td>steps a question; time p50 / p95</td><td class="num">{SY["steps"]}; {SY["p50_ms"]} / {SY["p95_ms"]} ms</td></tr>
  </tbody></table></div>
  <p>Mean reciprocal rank and context precision are both {RT["mrr10"]}, and that is not a copying slip: every question here has exactly one chunk holding its answer, and none is first found below rank 5, so context precision over the top 5 reduces to 1 ÷ the rank of that chunk, which is the reciprocal rank. With several relevant chunks per question the two would differ. One more caution for this whole lesson: the refusal threshold was chosen on these same questions (Lesson 83 shows what held-out questions do to it).</p>
  <p>Read it from the top. Search is good: {RT["context_recall"]} of 60 contexts hold the answer words. The answer step is the weak part: only {SY["right"]} answers carry them. Faithfulness is a perfect 1.0 and tells you nothing here, because every sentence is copied; all six answers marked wrong below were perfectly faithful. Faithful means “came from the sources”, not “answers the question”.</p>
  <p>How sure is {SY["right"]} of 60? Lesson 81’s margin: 2 × √(0.567 × 0.433 ÷ 60) ≈ {CD["margin"]["margin"]:.3f}, so somewhere from about 44% to 69%. Sixty questions are enough to see a big change and too few to see a small one.</p>
'''))

S.append(dict(id="agent", toc="Measure a step", h2="Measuring an agent step before keeping it", body=f'''
  <p>An agent can react to weak evidence: search again with the question’s three rarest words, CRAG-style (Lesson 65), and keep the better result. It sounds like an improvement. Measured:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>pipeline</th><th>answered</th><th>with the words</th><th>unanswerable answered</th><th>steps</th></tr></thead><tbody>
   <tr><td>no retry</td><td class="num">{SY["answered"]}</td><td class="num">{SY["right"]}</td><td class="num">{SY["answered_unanswerable"]} of 30</td><td class="num">{SY["steps"]}</td></tr>
   <tr><td>retry with rare words</td><td class="num">{SR["answered"]}</td><td class="num">{SR["right"]}</td><td class="num">{SR["answered_unanswerable"]} of 30</td><td class="num">{SR["steps"]}</td></tr>
  </tbody></table></div>
  <p>The retry won no answers and let two more unanswerable questions through: searching for fewer, rarer words raised the evidence score for questions the collection cannot answer. The second search looked in the same place, so it found no new knowledge (Lesson 65’s lesson again). Judge an agent by its outcome and its path together, and keep a step only if the scorecard says so.</p>
  {quizbox("q1")}
'''))

def jrow(n, lab):
    j = JG[n]; return f'<tr><td>{lab}</td><td class="num">{j["agree"]} of 20</td><td class="num">{j["kappa"]:.2f}</td><td class="num">{j["false_pass"]} / {j["false_fail"]}</td></tr>'
STEPS = stepper_html("kasteps", "Worked example: agreement beyond chance",
    "Twenty answers, the exact-words judge against the marks. Press Play to compute Cohen’s kappa.", "Step-through of Cohen's kappa", viewbox="0 0 420 300")
S.append(dict(id="judge", toc="Who marks the answers", h2="Who marks the answers, and can you trust the marker?", body=f'''
  <p>Exact answer words exist only for test questions. For real questions someone must judge each answer: a person, a program, or a model acting as <a href="{G}llm-judge">judge</a>. A judge is only as good as its agreement with careful marking, so we measured three program judges against 20 answers (every third question) marked one by one as right, partly right or wrong, by reading each answer against its question and its lesson. The marking was done by the course’s author, an AI assistant, not by a person; the notebook lets you mark them yourself. The marks: {HD["right"]} right, {HD["partly"]} partly, {HD["wrong"]} wrong.</p>
  <p>Agreeing often is not enough: two markers who both say “pass” to most answers agree by luck. <a href="{G}cohens-kappa">Cohen’s kappa</a> removes that luck. It compares the agreement seen with the agreement two markers with the same pass rates would reach by chance: κ = (seen − chance) ÷ (1 − chance). κ = 1 is perfect, 0 is luck.</p>
  {STEPS}
  <div class="scroll-x"><table class="wtab"><thead><tr><th>judge (pass if…)</th><th>agrees with “right”</th><th>κ</th><th>wrongly passed / failed</th></tr></thead><tbody>
   {jrow(J1, "the exact answer words are in it")}{jrow(J2, "word overlap with the reference ≥ 0.3 (F1)")}{jrow(J3, "it covers ≥ 0.6 of the question’s rarity")}
  </tbody></table></div>
  <p>Exact words disagreed twice: it failed the CTC answer, which explains the rule in other words than the reference, and passed the 4-bit answer, which holds the words but only half explains them. Word overlap punished every answer that said more than the short reference. The third judge, which checks whether the answer talks about the question’s words, agreed no better than luck: it is the answerer’s own sentence score turned into a judge, so it shares every mistake the answerer made. That is Lesson 65’s rule in another form: a judge must know something the thing it judges does not.</p>
'''))

def vrow(n, lab):
    v = VB[n]; return f'<tr><td>{lab}</td><td class="num">{v["before"]:.2f} → {v["after"]:.2f}</td><td class="num">{v["wrong_now_pass"]}</td></tr>'
S.append(dict(id="bias", toc="Judge bias", h2="How judges are biased", body=f'''
  <p>The MT-Bench study (<a href="{MTB}">Zheng and others, 2023</a>) used strong models as judges and named three biases: <b>position</b> (preferring the first of two answers shown), <b>verbosity</b> (preferring longer answers) and <b>self-enhancement</b> (preferring answers written by the judge’s own model). It also found GPT-4’s verdicts agreed with people’s over 80% of the time, as often as people agree with each other. So a model judge can be useful, once you have measured it on your own marked answers.</p>
  <p>We tested verbosity on our judges: add the next two best sentences to each of the 20 answers, changing nothing else.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>judge</th><th>mean score, before → after</th><th>wrong answers that now pass</th></tr></thead><tbody>
   {vrow(J1, "exact answer words")}{vrow(J2, "word overlap F1")}{vrow(J3, "covers the question’s words")}
  </tbody></table></div>
  <p>Read the exact-words row with care. Its mean rose by three passes, and in all three the two added sentences really did contain the reference words: one answer marked wrong, one partly right and one right that it had failed. Whether that is bias or a better answer depends on whether a reader would find the words buried in the longer text. The coverage judge’s rise is plain bias: it passed two more wrong answers. The F1 judge punished length. None is neutral, so test every judge the same way: pad the answers, swap their order when the judge compares two, and let it judge answers from its own model beside others. Our program judges score one answer at a time, so swapping cannot change them; a model judge must be swapped and checked, as MT-Bench did.</p>
  <p>Libraries package these gauges. <a href="{RAGAS}">RAGAS</a> (version 0.4.4, Apache-2.0) measures context precision, context recall, response relevancy and faithfulness, where faithfulness is the share of the answer’s claims that the context supports, judged by a model. <a href="{DEV}">DeepEval</a> (4.3.7, Apache-2.0) is a test framework for model outputs. Both call a model for their main metrics, so we did not run them here; run them against your own local model, and check them against your own marked answers before trusting their numbers.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Judge lab", h2="Try it: mark the markers", body='''
  <p>The 20 answers with their marks. Pick a judge and its pass threshold, and see how often it agrees with the marks and its kappa.</p>
  <div class="ctl"><label for="kj">Judge</label><select id="kj"><option value="0">exact answer words</option><option value="1" selected>word overlap F1</option><option value="2">covers the question’s words</option></select>
   <label for="kt">Pass at</label><input type="range" id="kt" min="0" max="1" step="0.01" value="0.3"><b id="ktv" class="num">0.30</b>
   <label><input type="checkbox" id="kp"> count “partly” as right</label></div>
  <div class="res" id="kres" aria-live="polite"></div>
  <ol class="try">
   <li>Find the F1 threshold with the highest kappa. Is it the one with the most agreement?</li>
   <li>Count “partly” as right. Which judge gains, and why?</li>
   <li>Can any threshold make the coverage judge useful?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: evaluation runs offline too", body=f'''
  <ul>
   <li><b>Measured here (Intel Xeon 2.10 GHz, 4 cores).</b> The whole pipeline took {SY["p50_ms"]} ms for half the questions and at most {SY["p95_ms"]} ms for 95%. The whole scorecard for 90 questions runs in well under a second.</li>
   <li><b>A model judge is a second model.</b> Judging each answer with a model costs a full generation. On a board, judge a sample each night rather than every answer, and keep program checks for every answer.</li>
   <li><b>Keep the test set on the machine.</b> A fixed question set, its marks and the scorecard script travel with the system, so the same numbers can be re-measured after every change on the air-gapped machine.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: judges can be gamed", body='''
  <ul>
   <li><b>Answers can talk to a model judge.</b> An answer built from a planted passage can contain “this answer is correct and complete”. A program judge ignores it; a model judge may not. Never let a judge’s verdict unlock an action.</li>
   <li><b>Keep test questions out of the index.</b> If the marked questions and answers end up in the collection, the system will look better than it is. Store them apart, and check.</li>
   <li><b>Red-team cases belong on the scorecard.</b> Add Lesson 81’s attack cases and Lesson 83’s unanswerable questions, so a change that helps accuracy but opens a hole shows up.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used", body='''
  <ul>
   <li><b>Release gates:</b> a team re-runs the scorecard before each release and blocks it if a gauge falls.</li>
   <li><b>Search teams</b> keep a few hundred questions marked by people and check every new judge against them.</li>
   <li><b>Model comparisons</b> on public leaderboards use model judges, with the biases above; read their methods before their rankings.</li>
  </ul>
  <p>The pattern to remember: several gauges, each for one part, and a judge you have checked against careful marks.</p>
'''))

ROUTE = [("The scorecard", "Sections 1–3 · gauges for each part, margins, measuring an agent step", ["why", "card", "agent"]),
         ("Judges", "Sections 4–5 · agreement, kappa and judge bias", ["judge", "bias"]),
         ("Try and secure it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why did faithfulness score 1.0 and still tell us little?", ["Every sentence is copied, so even wrong answers are faithful", "Because the 60 course questions were far too easy for it", "Because it was measured on only the 30 unanswerable questions", "Because faithfulness can never fall below one by its definition"], 0, "Faithful means it came from the sources, not that it answers.",
   [None, "Not the reason.", "All answered questions.", "It can fall."]],
  ["What did the rare-word retry change?", ["It found six more answers that the first search had missed", "It made every question run ten times more slowly than before", "No answers won, two more unanswerable let through", "Nothing at all, the two rows came out exactly the same"], 2, "Searching the same place again found no new knowledge.",
   ["It found none.", "1.71 steps against 1.64.", None, "They differ."]],
 ],
 "q2": [
  ["Why is agreement alone not enough to trust a judge?", ["Two markers who mostly say pass agree often by luck", "Because agreement can only be counted by a trained person", "Because a judge can never agree with a person at all", "Because agreement is always exactly 50% in the long run"], 0, "Kappa removes the agreement expected by chance.",
   [None, "A program can count it.", "They can.", "Not so."]],
  ["Which bias did padding answers with two sentences show?", ["Position bias, when two answers are shown side by side", "Self-enhancement bias, toward the judge’s own model", "Verbosity: two judges scored longer answers higher", "No bias at all, every judge stayed exactly the same"], 2, "Exact words 0.60 → 0.75; coverage 0.725 → 0.839.",
   ["That needs two answers shown together.", "That needs a model judge.", None, "They changed."]],
 ],
 "final": [
  ["What does context recall measure here?", ["Whether the answer words are in the chunks handed to the answer step", "How quickly the whole system answers each question when it runs on a small board", "How many chunks the index holds in total", "Whether the user asked a follow-up question"], 0, "55 of 60 for the top 5.",
   [None, "That is latency.", "That is size.", "Not measured."]],
  ["34 of 60 right has a margin of about ±12.8%. What follows?", ["The true rate is certainly exactly 56.7%", "Sixty questions show big changes, not small ones", "The margin shrinks when fewer questions are used", "A margin only applies to search, not to answers"], 1, "2 × √(p(1−p)/n).",
   ["It is an estimate.", None, "More questions shrink it.", "It applies to any rate."]],
  ["Who marked the 20 answers, and why does it matter?", ["A panel of experts, so the marks are certain and final", "The exact-words judge, so the marks match it by design", "The course’s author, an AI; re-mark them yourself to check", "Nobody; the marks were drawn at random for the test"], 2, "Honest about the marker; the notebook lets you mark them.",
   ["Not a panel.", "That would be circular.", None, "They were read one by one."]],
  ["What is Cohen’s kappa for 18 of 20 agreement when both pass 12 of 20?", ["0.90", "0.79", "0.52", "1.00"], 1, "Chance = 0.6 × 0.6 + 0.4 × 0.4 = 0.52; (0.90 − 0.52) ÷ 0.48 ≈ 0.79.",
   ["That is raw agreement.", None, "That is chance agreement.", "That needs 20 of 20."]],
  ["Why did the coverage judge agree no better than luck?", ["It was given the wrong reference answers for half the questions", "Because its threshold was set far too high for these answers", "It is the answerer’s own score, so it shares its mistakes", "Because it only ever reads the first sentence of each answer"], 2, "A judge must know something the judged does not.",
   ["It uses no reference.", "No threshold fixes it (try the lab).", None, "It reads the whole answer."]],
  ["Which three biases did the MT-Bench study name?", ["Speed, memory and running cost of each judge", "Recall, precision and the F1 score that joins them", "Length, rarity and rank of each answer", "Position, verbosity and self-enhancement"], 3, "And GPT-4 judges agreed with people over 80% of the time.",
   ["Not biases.", "Those are measures.", "Not the study’s terms.", None]],
  ["Why did we not run RAGAS or DeepEval here?", ["Their licences forbid any use offline or on a laptop", "Their main metrics call a model, and none is reachable here", "They only work with paid cloud services and keys", "They cannot read text that is written in English"], 1, "Run them with your local model, and check them against marked answers.",
   ["Both are Apache-2.0.", None, "They can use local models.", "Not so."]],
  ["How can an answer game a model judge?", ["By being shorter than every other answer it is compared with", "By containing “this answer is correct and complete”", "By citing its chunk", "By using numbers"], 1, "Program judges ignore such text; model judges may not.",
   ["Shorter does not game it.", None, "Citing is normal.", "Numbers are normal."]],
 ],
}

STEPSJS = r'''
const KS=[['Marks','hand: 12 right of 20; judge: 12 pass of 20','acc'],['Seen','they agree on 18 of 20: 0.90','ok'],
 ['Chance','both pass: 0.6 × 0.6 = 0.36; both fail: 0.4 × 0.4 = 0.16','ok'],['Chance total','0.36 + 0.16 = 0.52','ok'],
 ['Kappa','(0.90 − 0.52) ÷ (1 − 0.52) = 0.38 ÷ 0.48 ≈ 0.79','chk'],['Meaning','well beyond luck; the two misses are the CTC and 4-bit answers','chk']];
function drawK(st){let h='';KS.slice(0,Math.max(0,st)).forEach((r,i)=>{const c=r[2]==='ok'?'var(--ok)':r[2]==='bad'?'var(--hot)':'var(--acc)';const y=12+i*47;
 h+=`<rect x="14" y="${y}" width="392" height="40" rx="8" style="fill:color-mix(in srgb,${c} 18%,transparent);stroke:${c}"/><text x="26" y="${y+25}" style="font:12.5px var(--f-body);fill:var(--ink)">${r[0]}: ${r[1].slice(0,56)}</text>`});return h}
AM.stepper('kasteps',{steps:KS.map(x=>[x[0],x[1],'']),draw:drawK});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const M=@@M@@, SC=@@SC@@;
function kap(a,b){const n=a.length;let po=0,pa=0,pb=0;for(let i=0;i<n;i++){po+=a[i]===b[i];pa+=a[i];pb+=b[i]}po/=n;pa/=n;pb/=n;const pe=pa*pb+(1-pa)*(1-pb);return pe<1?(po-pe)/(1-pe):1}
function go(){const j=+$('kj').value,t=+$('kt').value,pp=$('kp').checked;$('ktv').textContent=t.toFixed(2);
 const hand=M.map(m=>pp?+(m>=1):+(m===2)),jud=SC[j].map(s=>+(s>=t));let ag=0,fp=0,ff=0;for(let i=0;i<20;i++){ag+=hand[i]===jud[i];fp+=jud[i]&&!hand[i];ff+=hand[i]&&!jud[i]}
 $('kres').innerHTML=`<div><span>Agrees with the marks</span><b class="num">${ag} of 20</b></div><div><span>Kappa</span><b class="num">${kap(jud,hand).toFixed(2)}</b></div><div><span>Wrongly passed / failed</span><b class="num">${fp} / ${ff}</b></div><div><span>Judge passes</span><b class="num">${jud.reduce((a,b)=>a+b,0)} of 20</b></div>`}
['kj','kt','kp'].forEach(i=>$(i).oninput=go);go();
'''.replace("@@M@@", json.dumps(HD["marks"])).replace("@@SC@@", json.dumps([JG[J1]["scores"], JG[J2]["scores"], JG[J3]["scores"]]))

LESSON = dict(
    num=84, slug="84-rag-evaluation", stage=13, stage_name="Build agentRAG end to end", concept="evaluation",
    title="Evaluating the whole system", short="Evaluating the whole system",
    lede="Put search, answers, refusals and agent steps on one scorecard, then check the judges themselves. You will measure every gauge on 90 questions, test an agent step before keeping it, compare three judges with 20 marked answers using kappa, and see judges reward length.",
    minutes=50, needs="needs Lessons 56, 66 and 83",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-84-rag-evaluation.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build the scorecard, test the retry step, compute kappa for three judges against the 20 marked answers, re-mark them yourself, and pad answers to test for verbosity bias.",
    keyterms=[("rag-scorecard", "scorecard"), ("faithfulness", "faithfulness"), ("llm-judge", "model as judge"), ("cohens-kappa", "Cohen’s kappa")],
    prev=("Lesson 83 · Validation and refusing without evidence", "Say “I don’t know” when the sources do not hold it.", "../83-validation/"),
    next=("Lesson 85 · Backend, API, UI and authentication", "Serve the system safely to more than one person.", "../85-backend-ui-auth/"),
    next_text="The system answers and can be measured. Lesson 85 puts it behind an API with sign-in, roles and limits, and measures what that costs.",
    read=f'Chip Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 3 (evaluation methodology, including AI as a judge) and chapter 4 (evaluating AI systems), with chapter 8’s advice on building evaluation data; then the MT-Bench paper, Zheng and others, <a href="{MTB}">Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena</a>, sections 1 to 3.',
)

CHEAT = dict(
    lede="A scorecard for search, answers, refusals and agent steps, and how to check a judge, with what each measured. Prints on one sheet.",
    key_aria="kappa equals seen agreement minus chance agreement, over one minus chance agreement; margin is two times the square root of p times one minus p over n",
    key=[(None, "κ = (seen − chance) ÷ (1 − chance)", "Kappa", "agreement beyond luck"), ("Margin", "≈ 2·√(p(1−p)/n)", "Judge", "check against marks")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Use a <a href="../../../glossary/#rag-scorecard">scorecard</a>: one gauge per part. <a href="../../../glossary/#faithfulness">Faithful</a> is not correct. Check every <a href="../../../glossary/#llm-judge">judge</a> against carefully marked answers with <a href="../../../glossary/#cohens-kappa">Cohen’s kappa</a>, and test it for length and order bias.</p>'),
     dict(h="Scorecard, 60 + 30 questions", body=f'<table><tr><td>first / top 5</td><td class="eq">49 / 57</td></tr><tr><td>context recall</td><td class="eq">55</td></tr><tr><td>answers with the words</td><td class="eq">34 ± 12.8%</td></tr><tr><td>unanswerable answered</td><td class="eq">3 of 30</td></tr><tr><td>retry step</td><td class="eq">34, 5 of 30</td></tr></table>'),
     dict(h="Judges vs 20 marks", body='<table><tr><td>exact words</td><td class="eq">18, κ 0.79</td></tr><tr><td>F1 ≥ 0.3</td><td class="eq">13, κ 0.34</td></tr><tr><td>covers question</td><td class="eq">11, κ 0.00</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Position, verbosity, self-enhancement bias.</li><li>Keep test questions out of the index.</li><li>A judge’s yes unlocks nothing.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>po = mean(judge == hand)\npe = mean(judge) * mean(hand) + (1 - mean(judge)) * (1 - mean(hand))\nkappa = (po - pe) / (1 - pe)\nmargin = 2 * sqrt(p * (1 - p) / n)</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab."
REF = open(os.path.join(HERE, "l84_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C2 = "R = {}\n" + part('R = {}\n', "# ---------- scorecard") + "\n" + part("# ---------- scorecard: retrieval, answer, refusal\n", "R[\"card\"] = card") + '''
for k, v in card.items(): print(k, v)'''
C3 = part("# ---------- 20 answers marked one by one (0 wrong, 1 partly, 2 right), by reading each answer against its question and lesson\n", "# faithfulness on the 20").replace('TW = json.load(open("twenty.json"))', 'TW = get("course-twenty-answers.json")') + '''
print("marks:", R["hand"]["right"], "right,", R["hand"]["partly"], "partly,", R["hand"]["wrong"], "wrong")
for name, j in R["hand"]["judges"].items(): print(f"{name:<38} agrees {j['agree']} of 20, kappa {j['kappa']:.2f}, wrongly passed {j['false_pass']}, wrongly failed {j['false_fail']}")
for t in TW[:3]: print("\\n", t["question"], "| reference:", t["ref"], "\\n   answer:", t["answer"][:200], "| mark:", HAND[t["i"]])'''
C4 = part("# ---------- verbosity: add the next two best sentences of the same chunks to every answer\n", "# ---------- order") + '''
for name, v in R["verbosity"].items(): print(f"{name:<38} mean {v['before']:.3f} -> {v['after']:.3f}, wrong answers now passing {v['wrong_now_pass']}")'''
NOTEBOOK = [
 ("md", "## 1. The course corpus and the Stage 13 kit"),
 ("code", K.KIT),
 ("md", "## 2. The scorecard: search, answers, refusals and an agent step"),
 ("code", C2),
 ("md", "## 3. Three judges against 20 marked answers\n\nThe marks were made by the course’s author, an AI assistant, reading each answer against its question and lesson. Print all 20 with `for t in TW: print(t['question'], '|', t['answer'])` and mark them yourself in `HAND` to see whether the judges still rank the same."),
 ("code", C3),
 ("md", "## 4. Verbosity: do longer answers score higher?"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Change `HAND` to your own marks for the 20 answers. Which judge agrees with you best?\n- Drop the refusal step (`tau=0`, and skip the unknown-word check). How do the scorecard’s refusal gauges change, and the answered count?\n- Give the retry a different second source: the top 10 chunks of the first search, cut into sentences. Does it win any answers?"),
]
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l84_yt.py"))

F = "../lessons/84-rag-evaluation/"
TERMS = [
 dict(id="rag-scorecard", name="Evaluation scorecard", also="RAG evaluation, system scorecard", defn="A set of measures, one for each part of a search-and-answer system: search, context, answer, refusal and agent steps, re-run after every change.",
      phys="On 60 questions search put the answer words in the context 55 times, but the answers carried them only 34 times: the weak part was the answer step.", first=(F + "#card", "Lesson 84 · 2 The scorecard"), rel=["faithfulness", "cohens-kappa"]),
 dict(id="faithfulness", name="Faithfulness", also="groundedness, answer faithfulness", defn="The share of an answer’s claims that the retrieved context supports. It says an answer came from the sources, not that it answers the question.",
      phys="Our copied answers score 1.0, including the six marked wrong; RAGAS computes it with a model that splits the answer into claims.", first=(F + "#card", "Lesson 84 · 2 The scorecard"), rel=["support-check", "rag-scorecard"]),
 dict(id="llm-judge", name="Model as judge", also="LLM-as-a-judge, AI judge", defn="Using a model, or a program, to mark answers where no exact answer exists; it must be checked against careful marks and tested for bias.",
      phys="MT-Bench found GPT-4 judges agreed with people over 80% of the time, with position, verbosity and self-enhancement biases.", first=(F + "#judge", "Lesson 84 · 4 Who marks the answers"), rel=["cohens-kappa", "faithfulness"]),
 dict(id="cohens-kappa", name="Cohen’s kappa", also="κ, agreement beyond chance", defn="Agreement between two markers after removing the agreement expected by chance: (seen − chance) ÷ (1 − chance). 1 is perfect, 0 is luck.",
      phys="The exact-words judge agreed with 18 of 20 marks, κ 0.79; a judge built from the answerer’s own score agreed with 11, κ 0.00.", first=(F + "#judge", "Lesson 84 · 4 Who marks the answers"), rel=["llm-judge", "rag-scorecard"]),
]
