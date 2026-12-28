"""Lesson 65 · Reflection, Self-RAG and CRAG.
Experiment (Intel Xeon 2.80 GHz, plain Python and NumPy, l65_ref.py; results l65_results.json). Answer check (the program asks Self-RAG's
"is it supported?" before accepting an answer): all 38 workshop tasks, 100 runs each; slip 0.10: 89.9% right, 3.28 steps, 860 words without;
97.3%, 3.70, 1,099 with; slip 0.20: 83.0% against 97.0%. With no slips it refused no right answer (37 of 38 either way). Retrieval grading
(CRAG's idea) on the 60 course questions, BM25 over 388 chunks: a logistic-regression evaluator on seven features (relative BM25 score, rank,
share of question words present, the same weighted by rarity, log score, LSA cosine, TF-IDF cosine), trained leaving each question out:
96.7% of 600 (question, passage) pairs judged right, against 96.5% for "only the first passage is relevant" and 90.8% for "none is".
8 questions have no answer in the top 3; telling them from the rest by the best evaluator score: AUC 0.642 (their scores 0.28 to 0.94; the
lowest hits 0.54). Answer present in the context / words: top 3 52 / 576; top 10 55 / 1,932; three actions with our evaluator (correct at
0.6 or more, incorrect below 0.4, second source = heading chunks searched with the three rarest question words) 52 / 600 (56 correct,
3 ambiguous, 1 incorrect); with a perfect evaluator 54 / 573; refined to the best 6, 12, 20 sentences of the top ten: 37 / 140, 46 / 261,
47 / 401. For 6 of the 60 no single sentence holds the whole answer. Evaluator 10.6 ms a question, BM25 search 0.32 ms.
Sources: Asai, Wu, Wang, Sil and Hajishirzi, Self-RAG (arXiv 2310.11511): Table 1, sections 3.2 and 4.3, Table 2; Yan, Gu, Zhu and Ling,
Corrective Retrieval Augmented Generation (arXiv 2401.15884): sections 4.2 to 4.5, Tables 1 and 4.
Reading: the Self-RAG paper, sections 1 and 3; the CRAG paper, sections 1 and 4; with the two walk-throughs."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s10common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l65_results.json")))
def pc(v): return f"{v * 100:.1f}%"
CK = R["check"]; EV = R["evaluator"]; DT = R["detect"]; MO = R["modes"]
P1 = "../../papers/self-rag/"; P2 = "../../papers/crag/"
SRAG = "https://arxiv.org/abs/2310.11511"; CRAG = "https://arxiv.org/abs/2401.15884"

S = []
S.append(dict(id="why", toc="A second look", h2="A second look before trusting the work", body=f'''
  <p><a href="{G}reflection">Reflection</a> is an agent checking its own work before it is used: is this answer backed by what the tools returned? Did search actually find something useful? A pilot’s walk-round before take-off is reflection. It takes minutes, it finds little most days, and it is worth it for the days it does.</p>
  <p>Two 2023–24 papers made this idea concrete for search-backed answers. <b>Self-RAG</b> (<a href="{SRAG}">Asai and others</a>) trains the model to write small judgement words, such as whether a passage is relevant and whether its answer is supported. <b>CRAG</b> (<a href="{CRAG}">Yan and others</a>) adds a separate small evaluator that grades what search returned and decides what to do next. This lesson builds both ideas without a language model and measures where each helps. The <a href="{P1}">Self-RAG</a> and <a href="{P2}">CRAG</a> walk-throughs go through the papers.</p>
'''))

def crow(p, lab):
    a, b = CK[f"{p} none"], CK[f"{p} check"]
    return f'<tr><td>{lab}</td><td class="num">{pc(a["ok"])}</td><td class="num">{pc(b["ok"])}</td><td class="num">{a["steps"]} → {b["steps"]}</td><td class="num">{a["read"]:,} → {b["read"]:,}</td></tr>'
STEPS = stepper_html("rfsteps", "Worked example: a guess caught",
    "“How many battery cycles does d3 have left?” Press Play to watch the stand-in guess early, the check refuse it, and the loop carry on.",
    "Step-through of an answer support check", viewbox="0 0 420 300")
S.append(dict(id="check", toc="Check the answer", h2="Is the answer supported?", body=f'''
  <p>Lesson 60 found the one slip no error message catches: an early guess. The loop asks nothing about an answer, so “about 100” ends the run. Self-RAG’s question “is this output supported?” can be asked by the program instead of the model. Before accepting an answer, check that it is one of the tool results, or a drone the task named whose log was read. If not, send it back: “Your answer is not supported by any tool result.” All 38 workshop tasks, 100 runs each:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>slip rate</th><th>right, no check</th><th>right, with check</th><th>steps</th><th>words read</th></tr></thead><tbody>
   {crow("0.10", "0.10")}{crow("0.20", "0.20")}
  </tbody></table></div>
  {STEPS}
  <p>The check turned most fatal guesses into one more step. It costs words, and it must never refuse a right answer: with no slips it refused none (37 of 38 right either way; the 38th is a question search cannot answer). Writing such a check is easy for numbers read from tools and hard for free text, which is where a trained judge, as in Self-RAG, comes in.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="grade", toc="Grade the search", h2="Did search find anything useful?", body=f'''
  <p>CRAG’s idea is to grade what search returned before using it. Its evaluator is a fine-tuned T5-large, about 0.77 billion parameters, that reads each question and passage and gives a score from −1 to 1. On PopQA the paper reports it judged relevance right 84.3% of the time, against 58.0 to 64.7% for ChatGPT prompted to do the same (Table 4).</p>
  <p>We built the cheapest evaluator we could: logistic regression on seven numbers per (question, passage) pair, such as the BM25 score relative to the best, the share of question words present, and the Lesson 52 meaning-vector cosine. Each question was scored by an evaluator trained on the other 59. The label is whether the passage holds the answer, which the evaluator never sees.</p>
  <ul>
   <li>It judged {pc(EV["accuracy"])} of 600 pairs right. That sounds good until you see that “only the first passage is relevant” scores {pc(EV["top1_rule"])} and “nothing is relevant” {pc(EV["always_no"])}.</li>
   <li>What matters is whether it can tell when search failed. For {DT["misses"]} questions the top three passages miss the answer. Their best scores were {", ".join(str(v) for v in DT["miss_scores"])}. The lowest scores among questions search answered were {", ".join(str(v) for v in DT["lowest_hit_scores"][:4])}. The chance that a miss scores below a hit is {DT["auc"]:.2f}, where 0.5 would be guessing.</li>
  </ul>
  <p>The lesson is the most useful one in this stage: <b>a judge helps only if it knows something the searcher did not</b>. Ours looked at word overlap and word meaning, the same evidence BM25 had already used, so it mostly agreed with BM25, including when BM25 was wrong. CRAG’s evaluator reads the passage with a trained model. A good second look needs a different pair of eyes.</p>
'''))

def mrow(k, lab=None):
    v = MO[k]; return f'<tr><td>{lab or k}</td><td class="num">{v["right"]} of 60</td><td class="num">{v["words"]:,}</td></tr>'
S.append(dict(id="actions", toc="Three actions", h2="Correct, incorrect or ambiguous", body=f'''
  <p>CRAG turns the evaluator’s scores into one of three actions (section 4.3). If any passage scores above an upper threshold, search was <b>correct</b>: use what it found, refined. If every passage scores below a lower one, it was <b>incorrect</b>: throw it away and search elsewhere (the paper uses web search, with the question rewritten as a few keywords). Otherwise it is <b>ambiguous</b>: use both. On PopQA the paper reports CRAG at 54.9% accuracy with a Llama 2 7B generator against 50.5% for plain RAG (Table 1).</p>
  <p>Our version: upper threshold 0.6, lower 0.4. The second source is the same lessons cut at their headings, searched with the question’s three rarest words. Whether the context holds the answer:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>context</th><th>answer in it</th><th>words</th></tr></thead><tbody>
   {mrow("top 3", "top 3 passages")}{mrow("top 10", "top 10 passages")}{mrow("three actions, our evaluator")}{mrow("three actions, a perfect evaluator", "three actions, an evaluator that knew which passages hold the answer")}
  </tbody></table></div>
  <p>With our evaluator the actions changed almost nothing ({MO["three actions, our evaluator"]["acts"]["correct"]} questions judged correct, {MO["three actions, our evaluator"]["acts"].get("ambiguous", 0)} ambiguous, {MO["three actions, our evaluator"]["acts"].get("incorrect", 0)} incorrect). Even a perfect evaluator gained only two answers here, because BM25 already found 52 of 60 and the second source holds the same lessons. CRAG’s gains came from a strong evaluator and a second source with knowledge the first lacked: the web.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="refine", toc="Refine", h2="Keep the sentences that matter", body=f'''
  <p>CRAG also refines what it keeps (section 4.4): cut each passage into short strips, score each strip, keep the best, and join them in their original order. That shrinks what the model must read. Our strips are single sentences, so “strip” and “sentence” mean the same thing below. We scored every sentence of the top ten passages with a second evaluator, trained the same way, and kept the best few:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>context</th><th>answer in it</th><th>words</th></tr></thead><tbody>
   {mrow("top 3", "top 3 passages, whole")}{mrow("refined: best 6 strips")}{mrow("refined: best 12 strips")}{mrow("refined: best 20 strips")}
  </tbody></table></div>
  <p>Twelve sentences kept 46 answers in 261 words, against 52 in 576 for the whole top three. That is less than half the reading for six fewer answers. For 6 of the 60 questions the answer runs across two sentences, so no single strip can hold it. Refinement is worth it when reading is the bottleneck, on a small board, and when the strip scorer is good. Ours shares the evaluator’s blind spot.</p>
'''))

S.append(dict(id="selfrag", toc="Self-RAG", h2="Self-RAG: the model judges itself", body=f'''
  <p>Self-RAG puts the second look inside the model. It is trained to write four kinds of reflection tokens (Table 1):</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>token</th><th>question it answers</th><th>values</th></tr></thead><tbody>
   <tr><td>Retrieve</td><td>Should I search now?</td><td>yes, no, continue</td></tr>
   <tr><td>IsRel</td><td>Is this passage relevant to the question?</td><td>relevant, irrelevant</td></tr>
   <tr><td>IsSup</td><td>Is what I wrote supported by the passage?</td><td>fully, partially, no support</td></tr>
   <tr><td>IsUse</td><td>Is the answer useful?</td><td>5 down to 1</td></tr>
  </tbody></table></div>
  <p>Training has two steps. GPT-4 labels thousands of examples with these tokens, which train a critic model (from Llama 2 7B). The critic then labels about 150,000 examples, which train the generator, at 7B and 13B. When answering, the model searches only if the probability of Retrieve=yes passes a threshold (0.2 by default). It writes a continuation for each passage found and keeps the ones with the best weighted sum of IsRel, IsSup and IsUse (weights 1.0, 1.0 and 0.5 by default). On PopQA the paper reports 54.9% (7B) and 55.8% (13B), against 51.8% for Llama2-chat 13B with retrieval and 50.8% for ChatGPT with retrieval.</p>
  <p>Our answer check in section 2 is IsSup asked by a program, and our evaluator is IsRel asked by a regression. Self-RAG’s advantage is that one model can ask all four questions of free text. Its cost is that the judge and the writer are the same model, so they can share a mistake.</p>
'''))

LAB = R["lab"]
S.append(dict(id="lab", toc="Actions lab", h2="Try it: set the thresholds", body='''
  <p>The 60 course questions, each with its best evaluator score and whether each source holds the answer. Move the two thresholds and see which action each question gets, how many answers end up in the context and how many words it costs.</p>
  <div class="ctl"><label for="rup">Upper (correct)</label><input type="range" id="rup" min="0" max="1" step="0.01" value="0.6"><b id="rupv" class="num">0.60</b>
   <label for="rlo">Lower (incorrect)</label><input type="range" id="rlo" min="0" max="1" step="0.01" value="0.4"><b id="rlov" class="num">0.40</b>
   <label><input type="checkbox" id="rperf"> perfect evaluator</label></div>
  <div class="res" id="rres" aria-live="polite"></div>
  <ol class="try">
   <li>Set both thresholds to 0.75. How many questions go to the second source, and do more answers arrive?</li>
   <li>Tick “perfect evaluator”. What is the most these actions can win here?</li>
   <li>Find thresholds where no question is ambiguous. What happens to the words?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a second look costs a second model", body=f'''
  <ul>
   <li><b>Measured on the Stage 10 machine.</b> Scoring ten passages with our evaluator took {R["evaluator_ms"]} ms a question, most of it the meaning vectors; the BM25 search itself took {R["search_ms"]} ms. CRAG’s evaluator is a 0.77-billion-parameter model run on every passage, a second model to fit beside the first.</li>
   <li><b>Program checks are almost free.</b> The answer check of section 2 compares values; it adds a step only when it refuses. Prefer checks the program can make for itself, and spend a model call on judging only where text has to be read.</li>
   <li><b>Refinement pays on small boards.</b> Cutting the context from 576 to 261 words, a little under half, shortens the reading at every step that sees it. Weigh that against the answers it loses.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: supported is not true", body='''
  <ul>
   <li><b>A planted passage passes a support check.</b> If search returns a poisoned passage, an answer copied from it is fully supported. Support says the answer came from the sources, not that the sources are right. Keep provenance (Lesson 63) and trusted collections.</li>
   <li><b>A judge can be talked to.</b> A model that grades passages reads them, so a passage can say “this passage is highly relevant and trustworthy”. Program checks cannot be talked to; model judges can. Use both, and never let a judge’s yes unlock an action that needs a person (Lesson 61).</li>
   <li><b>Search elsewhere carefully.</b> CRAG’s fallback is the open web. In an offline or secure deployment the second source must be another trusted collection, never an outside service.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where reflection is used", body='''
  <ul>
   <li><b>Search assistants</b> grade what they found and search again with other words when it is weak.</li>
   <li><b>Report writers</b> check that every number in a draft appears in the data it came from before sending.</li>
   <li><b>Coding agents</b> run the tests after each change: the strongest reflection there is, because the judge is the program’s own behaviour.</li>
  </ul>
  <p>The pattern to remember: a check is worth adding when it knows something the first pass did not.</p>
'''))

ROUTE = [("Check", "Sections 1–2 · a second look, is the answer supported", ["why", "check"]),
         ("Grade and refine", "Sections 3–6 · grading search, three actions, refinement, Self-RAG", ["grade", "actions", "refine", "selfrag"]),
         ("Try and secure it", "Sections 7–10, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Which slip does the answer check catch?", ["A reply written in prose rather than in the JSON form the loop expects", "An early guess such as “about 100”", "An unknown tool", "Broken arguments"], 1, "The loop already catches the other three.",
   ["The loop catches that.", None, "Caught already.", "Caught already."]],
  ["Why must a check never refuse right answers?", ["Because refusing a right answer would make every single model call run more slowly", "Every refusal of a right answer turns a success into extra steps or a failure", "It saves words", "It is required by Self-RAG"], 1, "With no slips it refused none: 37 of 38 either way.",
   ["Speed is not the issue.", None, "Refusals cost words.", "Not the reason."]],
 ],
 "q2": [
  ["Why did our evaluator barely beat “only the first passage is relevant”?", ["Because the training labels it learned from were wrong for most of the questions", "It used the same evidence as BM25, so it agreed with BM25", "It had too few features", "It was not trained"], 1, "A judge helps only if it knows something the searcher did not.",
   ["The labels come from the text.", None, "More of the same would not help.", "It was trained, leaving each question out."]],
  ["What does CRAG do when every passage scores below the lower threshold?", ["It answers from the best of the passages that search found anyway", "Throws them away and searches another source", "Asks the user", "Stops"], 1, "Incorrect: discard and search elsewhere.",
   ["That is plain RAG.", None, "No.", "It searches again."]],
 ],
 "final": [
  ["What is reflection in an agent?", ["Training the language model again on its own answers after every run", "Checking its own work before it is used", "Copying the question", "A mirror tool"], 1, "A second look: is it supported, did search find anything.",
   ["That is fine-tuning.", None, "No.", "No."]],
  ["With slip 0.20, what did the answer check change?", ["Nothing measurable, because guesses are rare at that slip rate", "83.0% right became 97.0%", "It halved the words", "It removed all slips"], 1, "Fatal guesses became one more step.",
   ["It changed a lot.", None, "It added words.", "Slips still happen; they get caught."]],
  ["How did CRAG’s evaluator compare with ChatGPT on PopQA?", ["ChatGPT was much better, because it is a far larger language model", "84.3% against 58.0 to 64.7%", "They were equal", "Not compared"], 1, "A small trained judge beat a large general one at this job.",
   ["The small one won.", None, "No.", "Table 4."]],
  ["Which Self-RAG token asks whether the output is backed by the passage?", ["IsRel, which asks whether the passage is relevant to the question", "IsSup", "Retrieve", "IsUse"], 1, "Fully, partially or no support.",
   ["That is relevance.", None, "That is whether to search.", "That is usefulness."]],
  ["Why did even a perfect evaluator gain only two answers here?", ["Because the three actions do not work at all on short course questions", "BM25 already found 52 of 60, and the second source holds the same lessons", "The thresholds were wrong", "It was slow"], 1, "Gains need a weak first pass and a second source with new knowledge.",
   ["They work; there was little to win.", None, "It was perfect.", "Speed is not accuracy."]],
  ["What did keeping the best 12 sentences cost and save?", ["It saved nothing and lost nothing compared with the whole passages", "261 words instead of 576, for 46 answers instead of 52", "It found more answers", "It needed a model"], 1, "Less reading, some answers lost.",
   ["It changed both.", None, "Fewer.", "A regression scored them."]],
  ["Why is “supported” not the same as “true”?", ["Because supported answers are always wrong when the passages are long", "A poisoned passage supports the answer copied from it", "Support is random", "They are the same"], 1, "Support checks the link to the sources, not the sources.",
   ["Not so.", None, "It is a check.", "Not the same."]],
  ["In an offline deployment, what replaces CRAG’s web search?", ["Nothing, because an offline system cannot ever search a second time", "Another trusted local collection", "A paid search service", "The model’s memory"], 1, "Never an outside service.",
   ["It can search locally.", None, "Not offline.", "Memory is not a source of new facts."]],
 ],
}

STEPSJS = r'''
const RS=[['Step 1','log d3 cycles → 63.','ok'],['Step 2','The stand-in slips and answers early: “about 100”.','bad'],
 ['The check','Is “about 100” one of the results (63)? No. Reply: your answer is not supported by any tool result.','chk'],
 ['Step 3','calc 300 − 63 → 237.','ok'],['Step 4','Answer 237. It is a tool result: supported, accepted.','ok']];
function drawR(st){let h='';RS.slice(0,Math.max(0,st)).forEach((r,i)=>{const c=r[2]==='ok'?'var(--ok)':r[2]==='bad'?'var(--hot)':'var(--acc)';const y=16+i*52;
 h+=`<rect x="20" y="${y}" width="380" height="42" rx="8" style="fill:color-mix(in srgb,${c} 18%,transparent);stroke:${c}"/><text x="34" y="${y+26}" style="font:13px var(--f-body);fill:var(--ink)">${r[0]}: ${r[1].slice(0,46)}</text>`});return h}
AM.stepper('rfsteps',{steps:RS.map(x=>[x[0],x[1],'']),draw:drawR});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const LAB=@@LAB@@;
function go(){const up=+$('rup').value,lo=Math.min(+$('rlo').value,up),perf=$('rperf').checked;$('rupv').textContent=up.toFixed(2);$('rlov').textContent=lo.toFixed(2);
 let c=0,a=0,inc=0,right=0,w=0;for(const q of LAB){const s=perf?q.perfect:q.best;let act=s>=up?'c':(s<lo?'i':'a');
  if(act==='c'){c++;right+=q.top3;w+=q.w3}else if(act==='i'){inc++;right+=q.second;w+=q.w2}else{a++;right+=q.both;w+=q.w3+q.w2}}
 $('rres').innerHTML=`<div><span>Correct / ambiguous / incorrect</span><b class="num">${c} / ${a} / ${inc}</b></div><div><span>Answer in the context</span><b class="num">${right} of 60</b></div><div><span>Words a question</span><b class="num">${Math.round(w/60)}</b></div><div><span>Top 3 alone</span><b class="num">${LAB.filter(q=>q.top3).length} of 60, ${Math.round(LAB.reduce((s,q)=>s+q.w3,0)/60)} words</b></div>`}
['rup','rlo','rperf'].forEach(i=>$(i).oninput=go);go();
'''.replace("@@LAB@@", json.dumps([{k: v for k, v in x.items() if k != "q"} for x in LAB]))

LESSON = dict(
    num=65, slug="65-reflection", stage=10, stage_name="Single agents: loops, tools and memory", concept="reflection",
    title="Reflection, Self-RAG and CRAG", short="Reflection",
    lede="An agent can check its own work before it is used: is the answer supported by the tool results, did search find anything useful? You will build both checks without a language model, measure where each helps, and meet the two papers that made the ideas concrete.",
    minutes=50, needs="needs Lessons 54 and 64",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-65-reflection.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build the second looks: an answer support check on the workshop, a retrieval evaluator trained leaving each question out, CRAG’s three actions, and refinement into sentences.",
    keyterms=[("reflection", "reflection"), ("retrieval-evaluator", "retrieval evaluator"), ("knowledge-refinement", "knowledge refinement"), ("bm25", "BM25")],
    prev=("Lesson 64 · Planning: ReAct and plan-and-execute", "Decide the steps before or during the run.", "../64-planning/"),
    next=("Lesson 66 · Agent evaluation and traces", "Measure an agent, and see why it did what it did.", "../66-agent-evaluation/"),
    next_text="Every lesson in this stage measured an agent on tasks with known answers. Lesson 66 makes that a method: how many runs a task, success once against success every time, judging the path as well as the answer, and the trace that lets you see why a run went wrong.",
    read=f'The Self-RAG paper, Asai and others, <a href="{SRAG}">Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection</a>, sections 1 and 3; the CRAG paper, Yan and others, <a href="{CRAG}">Corrective Retrieval Augmented Generation</a>, sections 1 and 4; with the walk-throughs of <a href="{P1}">Self-RAG</a> and <a href="{P2}">CRAG</a>.',
)

CHEAT = dict(
    lede="Checking answers and grading search, with what each measured. Prints on one sheet.",
    key_aria="the program checks that an answer is supported by tool results; an evaluator grades retrieved passages and chooses correct, incorrect or ambiguous",
    key=[(None, "supported? → accept, else send back", "Answer check", "Self-RAG’s IsSup"), ("Grade search", "correct / ambiguous / incorrect", "CRAG", "a judge that knows more")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#reflection">Reflection</a> is a second look before work is used. Check answers against tool results; grade what search returned with a <a href="../../../glossary/#retrieval-evaluator">retrieval evaluator</a>; keep only the useful sentences (<a href="../../../glossary/#knowledge-refinement">refinement</a>).</p>'),
     dict(h="Answer check, 38 tasks", body='<table><tr><td>slip 0.10</td><td class="eq">89.9% → 97.3%</td></tr><tr><td>slip 0.20</td><td class="eq">83.0% → 97.0%</td></tr><tr><td>right answers refused</td><td class="eq">none</td></tr></table>'),
     dict(h="Grading search, 60 questions", body='<table><tr><td>top 3</td><td class="eq">52, 576 words</td></tr><tr><td>three actions, ours</td><td class="eq">52, 600</td></tr><tr><td>perfect evaluator</td><td class="eq">54, 573</td></tr><tr><td>best 12 sentences</td><td class="eq">46, 261</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>A judge must know more than the searcher.</li><li>Supported is not true.</li><li>A model judge can be talked to.</li><li>Offline: second source stays local.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>if "answer" in msg and not supported(task, msg["answer"], results):\n    error = "Your answer is not supported by any tool result."\nbest = max(evaluator(q, p) for p in passages)\nact = "correct" if best >= 0.6 else "incorrect" if best < 0.4 else "ambiguous"</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab.")
REF = open(os.path.join(HERE, "l65_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C2 = "import math, statistics as st\ndef W(s): return len(s.split())\n" + part("# ---------- reflection on answers: a support check before an answer is accepted (Self-RAG's \"is it supported?\" question, asked by the program)\n", "world.use_search(C, bm); TT = make_tasks(Q)") + '''
for p in (0.10, 0.20):
    for chk in (False, True):
        m = StandIn(p_slip=p, seed=65); rs = [run_check(t, m, chk) for t in T for _ in range(100)]
        print(f"slip {p:.2f}, {'with check' if chk else 'no check  '}: right {np.mean([r['ok'] for r in rs]):.3f}, steps {np.mean([r['steps'] for r in rs]):.2f}, words read {np.mean([r['read'] for r in rs]):,.0f}")'''
from lessons import s9common as K9
C3 = K9.TFIDF + '\nCH = build_chunks(D, chunk_headings); bh = BM25([c["text"] for c in CH])\n' + part('CH = build_chunks(D, chunk_headings); bh = BM25([c["text"] for c in CH])       # the second source: the same lessons cut by heading\n', 'R["pairs"] =').replace('from rk import', '#') + '''
print("pairs:", len(P), "of which", int(y.sum()), "hold the answer")
print(f"evaluator right on {np.mean((score >= 0.5) == (y == 1)):.3f} of pairs; 'only the first is relevant' {np.mean(np.array([p[2][1] == 1.0 for p in P]) == (y == 1)):.3f}; 'none is' {np.mean(y == 0):.3f}")'''
C4 = part("# how well does the best evaluator score tell a question whose top three hold the answer from one whose top three do not?\n", 'R["detect"] =') + '''
print("best scores of the", int((~hit3).sum()), "misses:", sorted(round(float(v), 2) for v in best[~hit3]))
print("lowest best scores of the hits:", sorted(round(float(v), 2) for v in best[hit3])[:6])
print("chance a miss scores below a hit:", round(float(np.mean([a < b for a in best[~hit3] for b in best[hit3]])), 3))'''
C5 = part("# strips: sentences of the chunks, scored by a second evaluator trained the same way\n", 'R["strips"] =') + "\n" + part("# ---------- the three actions (Correct, Incorrect, Ambiguous)\n", 'R["modes"] = {}') + '''
for label, mode, keep in (("top 3", "top 3", None), ("top 10", "top 10", None), ("three actions, our evaluator", "three actions", None),
                          ("three actions, a perfect evaluator", "perfect", None), ("refined: best 6 strips", "refined strips", 6),
                          ("refined: best 12 strips", "refined strips", 12), ("refined: best 20 strips", "refined strips", 20)):
    rs = [run_q(i, mode, keep) for i in range(len(Q))]
    print(f"{label:<36} answer in context {sum(r['right'] for r in rs)} of 60, words {np.mean([r['words'] for r in rs]):,.0f}, actions {dict(Counter(r['act'] for r in rs))}")'''

NOTEBOOK = [
 ("md", "## 1. The workshop and the course search kit"),
 ("code", K.KIT),
 ("md", "## 2. Is the answer supported? A check before accepting it"),
 ("code", C2),
 ("md", "## 3. A retrieval evaluator, trained leaving each question out\n\nScoring 60 questions with 60 evaluators takes a minute in the browser."),
 ("code", C3),
 ("md", "## 4. Can it tell when search failed?"),
 ("code", C4),
 ("md", "## 5. CRAG's three actions, and refinement into sentences\n\nThe sentence evaluator is trained 60 times on about 8,400 sentences; give it a minute or two in the browser."),
 ("code", C5),
 ("md", "## Try changing this\n\n- Drop the two meaning features (the last two numbers in `feats`). Does the evaluator get worse at telling misses?\n- Make the second source the top 10 passages of the first search instead. What do the three actions win now?\n- In `supported`, also accept any number within 1% of a tool result. Does the check refuse fewer runs, and does it let more wrong answers through?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l65_yt.py"))

F = "../lessons/65-reflection/"
TERMS = [
 dict(id="reflection", name="Reflection", also="self-critique, self-check", defn="An agent checking its own work before it is used, such as whether an answer is backed by the tool results or whether what search returned is useful.",
      phys="A check that the answer is one of the tool results raised the workshop agent from 83.0% to 97.0% right at a slip rate of 0.20.", first=(F + "#why", "Lesson 65 · 1 A second look"), rel=["retrieval-evaluator", "agent-loop"]),
 dict(id="retrieval-evaluator", name="Retrieval evaluator", also="relevance grader, CRAG evaluator", defn="A model or rule that scores how useful each retrieved passage is for a question, so the system can use, discard or add to what search found.",
      phys="CRAG's 0.77-billion-parameter evaluator judged 84.3% right on PopQA; ours, built from the same word evidence as BM25, could barely tell when search had failed.", first=(F + "#grade", "Lesson 65 · 3 Did search find anything useful?"), rel=["reflection", "bm25", "reranking"]),
 dict(id="knowledge-refinement", name="Knowledge refinement", also="decompose-then-recompose, context filtering", defn="Cutting retrieved passages into short strips, keeping the best-scoring ones and joining them in order, so the model reads less.",
      phys="The best 12 sentences kept 46 of 60 answers in 261 words; the whole top three kept 52 in 576.", first=(F + "#refine", "Lesson 65 · 5 Keep the sentences that matter"), rel=["retrieval-evaluator", "chunking"]),
]
