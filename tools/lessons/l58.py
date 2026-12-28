"""Lesson 58 · Information extraction and entity linking.
Experiment (course machine, NumPy, l58_ref.py run on notebooks/data; results l58_results.json):
- Knowledge base: the course glossary as exported for Stage 9 (322 entries with name, other names, definition, physical meaning).
- Gold 1: the 331 links Lessons 1 to 50 already make from words to glossary entries (303 entries), in course-links.json.
- Gold 2: every mention of bias (24), filter (51), gain (14), adapter (23) in Lessons 1 to 50, 112 in all, labelled by hand (18 fit no entry).
- Dictionary of 1,631 names (with plurals), longest first: 4,767 mentions in about 0.7 s; detects 92.7% of the lessons' own links; 24 names
  point to more than one entry.
- Linking the 112: always first 51.8%, most common 53.6%, nearest lesson 73.2%, context with definition only 67.0%, context with definition
  and physical meaning 75.9%, plus "none" below 0.1: 87.5%, longer name first then context: 92.0%. Threshold chosen on one half and tested on
  the other: 89.3% and 91.1%.
- 160 is-a facts from 322 definitions; 9 from the lessons' sentences with a simple pattern, most of them wrong.
Sources: spaCy LICENSE (MIT); en_core_web_sm model card (MIT, 18 entity labels). Reading: SLP3 (draft of August 19, 2026) chapter 18
Sequence Labeling for Parts of Speech and Named Entities, chapter 21 Information Extraction: Relations, Events, and Time, chapter 24
Coreference Resolution and Entity Linking (titles checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s9common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l58_results.json")))
LAB = json.load(open(os.path.join(HERE, "l58_lab.json")))
A = R["L58"]
def pc(v): return f"{v * 100:.1f}%"

S = []
S.append(dict(id="why", toc="Why extract", h2="From text to facts", body=f'''
  <p>Lesson 57 typed its triples by hand. Nobody does that for a library. <a href="{G}information-extraction">Information extraction</a> reads text and pulls out structured facts: which things it mentions (named entity recognition), which entry in your knowledge base each mention means (<a href="{G}entity-linking">entity linking</a>), and how the things relate (relation extraction). It is the step that turns the course’s 72,705 words into the graph Lesson 59 searches.</p>
  <p>Think of an engineer reading old maintenance logs with a parts catalogue open: underline each part named, look up its catalogue number, note “motor 3 replaced after bearing noise”. Each step can go wrong, and the second is the hardest: “the filter” in one log is the fuel filter, in another the software one.</p>
  <p>We measure it on the course itself, because the answers are known: the lesson pages already link 331 words to glossary entries, and for four tricky words we labelled every one of their 112 mentions by hand.</p>
'''))

S.append(dict(id="detect", toc="Finding mentions", h2="Step 1: finding the mentions", body=f'''
  <p>The simplest detector is a dictionary: every entry’s name and other names, with plurals, {R["names"]:,} in all. Search the text for them, <b>longest first</b>, so “gradient descent” is taken whole before “gradient” alone can match (shortest first, the course’s 12 mentions of gradient descent all come out as plain “gradient”). On Lessons 1 to 50 it found {R["mentions"]:,} mentions in {R["ms"] / 1000:.1f} s and detected {pc(R["detect"])} of the links the lessons make themselves.</p>
  <p>The misses teach the most: the lessons link “Pythagoras”, “RAG system”, “normal (Gaussian) distribution”, words that are not exactly a glossary name. People vary their words; a dictionary does not. Statistical detectors (named entity recognisers, SLP3 chapter 18) learn from labelled text to spot mentions by their shape and context instead, including names they have never seen. The open spaCy library (MIT licence) ships a small English model, also MIT, that tags 18 kinds of entity, such as people, organisations, dates and quantities. Its kinds are general, not ours, which is why a dictionary of your own terms is still the usual first step in a specialist domain.</p>
'''))

STEPS = stepper_html("elsteps", "Worked example: linking one mention",
    "“Each neuron adds a bias to the weighted sum” (Lesson 19). Three entries are called bias. Press Play, or use Back and Next.",
    "Step-through scoring the context of one mention against three candidate entries", viewbox="0 0 420 300")

S.append(dict(id="link", toc="Linking", h2="Step 2: which bias is this?", body=f'''
  <p>{R["amb"]} names in the dictionary point to more than one entry. “Bias” is the number a neuron adds (Lesson 2), the assumption built into a model (inductive bias, Lesson 36), or a sensor’s constant offset (Lesson 47). “Filter” is a convolution filter, a Kalman filter or an extended one. “Adapter” is LoRA or a vision projector. Of the 112 mentions we labelled, {R["nil"]} fit no entry at all: “filter” meaning a coffee filter, “gain” meaning to get more.</p>
  <p>Ways to choose, scored on the 112:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>method</th><th>right</th></tr></thead><tbody>
   {"".join(f'<tr><td>{k}</td><td class="num">{pc(v)}</td></tr>' for k, v in A.items())}
  </tbody></table></div>
  <ul>
   <li><b>Always first or most common</b> ignore the text: about a coin toss.</li>
   <li><b>Context:</b> compare the 600 characters around the mention with each candidate’s entry, as TF-IDF vectors (Lesson 52), and take the closest. With the definition alone, {pc(A["context, definition only"])}; adding the entry’s physical-meaning line, {pc(A["context"])}. More description gives the linker more to match.</li>
   <li><b>None below a threshold:</b> if no candidate is similar enough, answer “none”, the NIL link. This caught most of the coffee filters and raised the overall score to {pc(A["context, none below 0.1"])}.</li>
   <li><b>Longer name first:</b> if the words just before are “Kalman” or “inductive”, the mention is part of a longer name: {pc(A["longer name first, then context"])}.</li>
  </ul>
  {STEPS}
  {quizbox("q1")}
'''))

S.append(dict(id="honest", toc="Honest numbers", h2="A threshold chosen on the test is a thumb on the scale", body=f'''
  <p>The threshold 0.1 was picked as the best of eight values on the same 112 mentions it was scored on: exactly the mistake Lesson 9 warned about. To check, split the mentions into two halves, choose the threshold on one, score on the other, and swap. The thresholds chosen were {R["test"][0][0]} and {R["test"][1][0]}, and the scores on the unseen halves {pc(R["test"][0][1])} and {pc(R["test"][1][1])}, an average of {pc((R["test"][0][1] + R["test"][1][1]) / 2)}. Close to the 92.0%, so the result holds, but now we know rather than hope.</p>
  <p>The remaining errors are worth reading. Seven of the neuron’s 24 “bias” mentions, in Lessons 19 to 27, were linked to <i>sensor</i> bias or to none: the course explains neurons with drone examples, take-off charge and wind, so the context looks like a sensor lesson. A linker learns the habits of the text it reads, including your own.</p>
'''))

S.append(dict(id="relations", toc="Relations", h2="Step 3: relations between things", body=f'''
  <p>With entities linked, relation extraction finds the facts between them. The oldest method is patterns, first written for “X such as Y” and “Y is a kind of X” (Hearst patterns). Our glossary is friendly text: each definition opens “A … that …”, so one pattern pulls an is-a fact from {R["n_isa"]} of 322 definitions: adam is an optimiser, a decision tree is a model, a spectrogram is a picture. In a random 30 we read by hand, 20 named the right kind cleanly, 6 had the right word plus extras (“number the model learns”), and 4 were vague or wrong (“three roles”, “family”).</p>
  <p>Running prose is harder. The same kind of pattern over the lessons’ own sentences found only {len(R["text_facts"])} facts, and most are nonsense out of context: “a model is a set”, “a fix is a shape”, “an output is a picture”. Real relation extractors learn from labelled examples or use a language model with a fixed list of allowed relations (SLP3 chapter 21); either way, measure them on facts you know, as we did, before trusting the graph they build.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Linking lab", h2="Try it: link a mention yourself", body='''
  <p>Type a sentence containing bias, filter, gain or adapter. The lab compares it with each candidate entry the way the notebook does, word by word with TF-IDF weights from the course.</p>
  <div class="ctl"><label for="lex">Example</label><select id="lex">
   <option>Each neuron adds a bias to the weighted sum.</option>
   <option>On the ground the barometer reads 3 m: a constant bias in the sensor.</option>
   <option>The Kalman filter blends the gyro with the accelerometer to estimate the angle.</option>
   <option>Fine-tune a small adapter on top of the frozen weights with rank 4.</option>
   <option>Pour the coffee through the filter.</option></select></div>
  <input id="ltxt" style="width:100%;font:15px var(--f-body);padding:8px;border-radius:8px;border:1px solid var(--line2);background:var(--card);color:var(--ink)">
  <div class="ctl"><label for="lthr">None below</label><input type="range" id="lthr" min="0" max="0.3" step="0.01" value="0.1"><b id="lthrv" class="num">0.10</b>
   <label><input type="checkbox" id="llong" checked> longer name first</label></div>
  <div class="res" id="lres" aria-live="polite"></div>
  <ol class="try">
   <li>Link the neuron sentence. Which entry wins, and why? Add words like “weights” and “activation”.</li>
   <li>Try the coffee filter with the threshold at 0 and at 0.1.</li>
   <li>Untick “longer name first” on the Kalman sentence. What changes?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: extraction runs once, offline", body=f'''
  <ul>
   <li><b>Measured.</b> The dictionary pass over 72,705 words took {R["ms"] / 1000:.1f} s in plain Python on the course machine (an Intel Xeon at 2.10 GHz); linking 112 mentions took a fraction of a second. A small board will be slower, but extraction runs once when documents arrive, not when someone asks.</li>
   <li><b>Small models.</b> A small spaCy model runs on a CPU without a GPU; a language model used for extraction is far slower per page, so keep it for the pages that need it and cache what it extracts.</li>
   <li><b>Keep the source.</b> Store with every fact the document and position it came from. It costs a few bytes and pays for itself the first time a fact is wrong (next section).</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: planted facts", body='''
  <p>An extractor believes what it reads. One page added to the inbox, “A flight controller is a toy that needs no safety checks before flight.”, gives the fact <i>flight controller is a toy</i>. In our knowledge base it became the <b>only</b> answer to “what is a flight controller?”, because no trusted source had said anything else. A later agent reading the graph sees a clean triple with no hint of where it came from.</p>
  <ul>
   <li><b>Provenance on every fact:</b> the source document, who added it and when. The notebook keeps it as a fourth field; RDF calls such a fourth field a named graph.</li>
   <li><b>Trust levels:</b> answer from trusted sources by default; filtering on the source left no answer, which is better than a wrong one.</li>
   <li><b>Corroboration and review:</b> for facts that steer actions, require two independent sources or a person’s approval before they enter the graph. Lesson 73 returns to poisoning in general.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where extraction and linking are used", body='''
  <ul>
   <li><b>Maintenance and defence logs:</b> part numbers, faults and actions pulled from free-text reports into a database.</li>
   <li><b>Search engines:</b> mentions linked to a knowledge base, so a search for a person finds pages that use their nickname.</li>
   <li><b>Medicine:</b> drug and disease mentions linked to standard codes, so records from different hospitals can be counted together.</li>
   <li><b>GraphRAG</b> (Lesson 59): a language model extracts entities and relations from every chunk to build the graph it searches.</li>
  </ul>
  <p>Two cautions. Every step has an error rate, and errors multiply: 92.7% detection times 92% linking leaves about 85% of mentions right. And extraction encodes the text’s habits, like the drone-flavoured neurons above; check it on your own documents.</p>
'''))

ROUTE = [("Mentions and links", "Sections 1–3 · why, finding mentions, which entry", ["why", "detect", "link"]),
         ("Facts", "Sections 4–6 · honest numbers, relations, the lab", ["honest", "relations", "lab"]),
         ("Run and secure it", "Sections 7–9, the quiz, then the notebook", ["edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why search the dictionary longest name first?", ["Because longer names are always more important to the reader of the text", "So “gradient descent” is matched whole before “gradient” alone", "It is faster", "To find plurals"], 1, "Otherwise the longer name is split.",
   ["Importance is not the reason.", None, "Speed is not the reason.", "Plurals are added separately."]],
  ["What does a NIL link mean?", ["The mention is linked to the most common entry by default", "No entry in the knowledge base fits this mention", "The mention was not found", "An error"], 1, "Like “filter” in a coffee filter.",
   ["That is the opposite.", None, "It was found, then judged.", "It is a correct answer."]],
 ],
 "q2": [
  ["Adding each entry’s physical-meaning line raised context linking from 67.0% to 75.9%. Why?", ["Because the physical meanings were written by the people who also labelled the test", "More descriptive text gives the context more words to match", "It made the entries shorter", "Chance"], 1, "More words in common with the right context.",
   ["The labels are of the text, not the entries.", None, "It made them longer.", "Nearly 9 points on 112 mentions."]],
  ["The same is-a pattern worked on 160 definitions but gave nonsense on running prose. Why?", ["Because the lessons contain fewer than ten real facts in total", "Definitions follow a fixed shape; prose does not", "Prose is shorter", "A bug"], 1, "“A model is a set” is a sentence fragment out of context.",
   ["They hold many.", None, "It is longer.", "The pattern did what it says."]],
 ],
 "final": [
  ["What is entity linking?", ["Finding the sentences in a text that are about the very same subject", "Deciding which knowledge-base entry a mention refers to", "Drawing a graph", "Translating names"], 1, "Mention → entry, or none.",
   ["That is closer to topic segmentation.", None, "No.", "No."]],
  ["What share of the lessons’ own links did the dictionary detect?", ["50.0%", "92.7%", "100%", "75.0%"], 1, "Misses were wordings not in the glossary.",
   ["Far more.", None, "Some were missed.", "More."]],
  ["Which simple method scored about a coin toss on the 112 mentions?", ["Comparing the context with each entry using TF-IDF vectors", "Always choosing the first entry", "Longer name first", "Context with a threshold"], 1, "51.8%.",
   ["That reached 75.9%.", None, "92.0%.", "87.5%."]],
  ["Why split the mentions in two halves to test the threshold?", ["Because a threshold can only ever be applied to half of the data", "Choosing it on the test data flatters the score", "To make it faster", "Halves are easier to label"], 1, "Choose on one half, score on the other: 89.3% and 91.1%.",
   ["It applies to all.", None, "Not the reason.", "Not the reason."]],
  ["Why did neuron “bias” get linked to sensor bias?", ["Because the two kinds of bias are really just the same idea underneath, so either answer is right", "The course explains neurons with drone examples, so the context looked like a sensor lesson", "The dictionary was wrong", "Random"], 1, "A linker learns the habits of the text.",
   ["They are different entries with different meanings.", None, "The dictionary found the right word.", "It is systematic."]],
  ["What is a Hearst pattern?", ["A neural network that has been trained to find the relations in text", "A text pattern such as “X such as Y” that signals an is-a relation", "A graph layout", "A hash"], 1, "The oldest relation-extraction method.",
   ["Patterns are written by hand.", None, "No.", "No."]],
  ["A planted page says a flight controller is a toy. What protects the graph?", ["Extracting more facts from the same page so the wrong one is outvoted", "Keeping each fact’s source and answering from trusted sources", "Longer names first", "A bigger dictionary"], 1, "Provenance, trust levels and corroboration.",
   ["They would come from the same page.", None, "Unrelated.", "Unrelated."]],
  ["Detection is 92.7% and linking 92%. About how many mentions end up right?", ["93%", "85%", "92%", "99%"], 1, "Errors multiply: 0.927 × 0.92 ≈ 0.85.",
   ["Linking loses some.", None, "Detection loses some.", "Lower, not higher."]],
 ],
}

STEPSJS = r'''
const ES=[['The mention','“Each neuron adds a bias to the weighted sum.” Three entries are called bias.',''],
 ['Candidates','bias (the number a neuron adds), inductive bias (a model’s built-in assumption), sensor bias (a constant sensor offset).','3 candidates'],
 ['Context vector','Turn the words around the mention into a TF-IDF vector, and each entry’s name, definition and physical meaning into another.','cos(context, entry)'],
 ['Scores','Neuron 0.107, inductive 0.083, sensor 0.133 for this one sentence: sensor wins, wrongly. “Adds” and “sum” appear in the sensor entry too.','argmax = sensor bias ✗'],
 ['More context','The notebook uses 600 characters, not one sentence, and a “longer name first” rule. Still, 7 of the neuron biases in Lessons 19 to 27 went wrong: the drone examples look like a sensor lesson.','92.0% overall']];
function drawE(st){let h='';const C=[['bias','neuron',0.107],['inductive-bias','inductive',0.083],['sensor-bias','sensor',0.133]];
 h+=`<rect x="20" y="20" width="380" height="40" rx="8" style="fill:var(--card);stroke:var(--line2)"/><text x="210" y="45" text-anchor="middle" style="font:13px var(--f-body);fill:var(--ink)">Each neuron adds a <tspan style="font-weight:700;fill:var(--acc)">bias</tspan> to the weighted sum.</text>`;
 if(st>=1)C.forEach(([id,l,s],i)=>{const y=110+i*60;h+=`<rect x="20" y="${y}" width="140" height="34" rx="17" style="fill:var(--card);stroke:var(--acc)"/><text x="90" y="${y+22}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink)">${l} bias</text>`;
  if(st>=2)h+=`<line x1="210" y1="62" x2="160" y2="${y+17}" style="stroke:var(--line2)"/>`;
  if(st>=3){const w=s*1400;h+=`<rect x="180" y="${y+6}" width="${w}" height="22" rx="4" style="fill:${i===2?'var(--hot)':'var(--acc)'};opacity:.7"/><text x="${186+w}" y="${y+22}" style="font:12px var(--f-mono);fill:var(--ink)">${s.toFixed(3)}${i===2?'  chosen ✗':''}${i===0?'  right':''}</text>`}});
 return h}
AM.stepper('elsteps',{steps:ES,draw:drawE});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const K=@@LAB@@;
const STOP=new Set("a an the of to and or in on at for by with from as is are was were be been it its this that these those which who what how why when where do does did can could would should will not no so than then there their they them we you your our i he she his her into about over under also just only very more most such each per via".split(" "));
function toks(t){return (t.toLowerCase().replace(/’/g,"'").match(/[a-z0-9]+(?:[.'][a-z0-9]+)*/g)||[]).filter(w=>!STOP.has(w))}
function vec(t){const c={};toks(t).forEach(w=>{if(w in K.idf)c[w]=(c[w]||0)+1});const v={};let n=0;for(const w in c){v[w]=(1+Math.log(c[w]))*K.idf[w];n+=v[w]**2}n=Math.sqrt(n)||1;for(const w in v)v[w]/=n;return v}
function run(){const t=$('ltxt').value,lo=t.toLowerCase(),thr=+$('lthr').value;$('lthrv').textContent=thr.toFixed(2);let out='';
 for(const w in K.cand){const re=new RegExp('(?<![a-z])'+w+'(?![a-z])','g');let m;while((m=re.exec(lo))){const before=lo.slice(Math.max(0,m.index-20),m.index);let pick=null,why='';
   const v=vec(t),sc=K.cand[w].map(c=>{let s=0;for(const x in v)s+=v[x]*(K.ents[c].v[x]||0);return[c,s]});
   if($('llong').checked){if(w==='filter'&&before.endsWith('extended kalman ')){pick='extended-kalman-filter';why='longer name'}else if(before.endsWith('kalman ')){pick=w==='filter'?'kalman-filter':'kalman-gain';why='longer name'}else if(w==='gain'&&before.endsWith('information ')){pick='information-gain';why='longer name'}else if(w==='bias'&&before.endsWith('inductive ')){pick='inductive-bias';why='longer name'}}
   if(!pick){const b=sc.reduce((a,c)=>c[1]>a[1]?c:a);pick=b[1]>=thr?b[0]:null;why=pick?'closest context':'nothing close enough'}
   out+=`<div><span>“${w}”</span><b>${pick?K.ents[pick].name:'none (NIL)'}</b> <small>${why} · ${sc.map(([c,s])=>K.ents[c].name+' '+s.toFixed(3)).join(', ')}</small></div>`}}
 $('lres').innerHTML=out||'<div><span>Mentions</span><b>none of bias, filter, gain or adapter in the sentence</b></div>'}
$('lex').oninput=()=>{$('ltxt').value=$('lex').value;run()};['ltxt','lthr','llong'].forEach(i=>$(i).oninput=run);$('ltxt').value=$('lex').value;run();
'''.replace("@@LAB@@", json.dumps(LAB, separators=(",", ":")))

LESSON = dict(
    num=58, slug="58-information-extraction", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="ie",
    title="Information extraction and entity linking", short="Information extraction",
    lede="Turn text into facts. You will find the course’s terms in 72,705 words with a dictionary, decide which of three “bias” entries each mention means, test the threshold honestly, pull is-a facts from definitions, and see how one planted page becomes the only answer.",
    minutes=45, needs="needs Lessons 31 and 57",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-58-information-extraction.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: a longest-first dictionary matcher, detection scored against the lessons’ own links, six ways to link 112 ambiguous mentions, an honest threshold, and is-a facts with their sources.",
    keyterms=[("information-extraction", "information extraction"), ("entity-linking", "entity linking"), ("named-entity-recognition", "named entity recognition"), ("provenance", "provenance")],
    prev=("Lesson 57 · Ontologies and graph queries", "Classes, relations and rules as triples.", "../57-ontologies/"),
    next=("Lesson 59 · Knowledge graphs and GraphRAG", "Search that follows links, and summaries of whole topics.", "../59-knowledge-graphs/"),
    next_text="Now the pieces join. Lesson 59 builds a graph of the course from the glossary’s links and the mentions found here, finds its communities, answers questions that need two hops, and compares that with plain search, honestly.",
    read='Jurafsky and Martin, <a href="https://web.stanford.edu/~jurafsky/slp3/"><i>Speech and Language Processing</i></a> (3rd edition draft): chapter 18, Sequence Labeling for Parts of Speech and Named Entities (the named-entity half); chapter 21, Information Extraction: Relations, Events, and Time (relations); chapter 24, Coreference Resolution and Entity Linking (the entity-linking sections).',
)

CHEAT = dict(
    lede="Mentions, linking, honest thresholds, relations and provenance. Prints on one sheet.",
    key_aria="a mention is linked to the entry whose description is most similar to its context, or to none below a threshold",
    key=[(None, "link = argmax cos(context, entry) if ≥ θ else NIL", "Linking", "92.0% on 112 mentions"), ("Errors multiply", "0.927 × 0.92 ≈ 0.85", "Pipeline", "detect × link")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#information-extraction">Information extraction</a> finds mentions, <a href="../../../glossary/#entity-linking">links</a> each to an entry or to none, and pulls relations between them. Measure each step on facts you know, choose thresholds on held-out data, and keep every fact’s <a href="../../../glossary/#provenance">source</a>.</p>'),
     dict(h="Linking 112 mentions", body='<table><tr><td>always first</td><td class="eq">51.8%</td></tr><tr><td>context (definition)</td><td class="eq">67.0%</td></tr><tr><td>+ physical meaning</td><td class="eq">75.9%</td></tr><tr><td>+ NIL below 0.1</td><td class="eq">87.5%</td></tr><tr><td>+ longer name first</td><td class="eq">92.0%</td></tr></table>'),
     dict(h="Course numbers", body='<table><tr><td>names</td><td class="eq">1,631</td></tr><tr><td>mentions</td><td class="eq">4,767</td></tr><tr><td>links detected</td><td class="eq">92.7%</td></tr><tr><td>ambiguous names</td><td class="eq">24</td></tr><tr><td>is-a from definitions</td><td class="eq">160</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Tune thresholds on held-out data.</li><li>Patterns fail on prose.</li><li>A linker learns the text’s habits.</li><li>One planted page can be the only answer.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>pat = re.compile("|".join(sorted(names, key=len, reverse=True)))        # longest first\nscore = {c: ent[c] @ tf.vec(context) for c in candidates}\nlink = max(score, key=score.get) if max(score.values()) >= 0.1 else None</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab.")
REF = open(os.path.join(HERE, "l58_ref.py"), encoding="utf-8").read()
def part(n):
    a = REF.index(f"# ---- C{n}"); b = REF.find("# ---- C", a + 5); s = REF[a:b if b > 0 else None]
    return s.split("\n", 1)[1].rstrip()
C1 = K.LOAD + "\n" + K.TOKENS + "\n" + K.TFIDF + "\n" + part(1)
NOTEBOOK = [
 ("md", "## 1. The course, its glossary and the answers we know"),
 ("code", C1),
 ("md", "## 2. Finding mentions with a dictionary, longest first"),
 ("code", part(2)),
 ("md", "## 3. Linking 112 ambiguous mentions, six ways"),
 ("code", part(3)),
 ("md", "## 4. An honest threshold: choose on one half, test on the other"),
 ("code", part(4)),
 ("md", "## 5. Is-a facts, from definitions and from prose, with their sources"),
 ("code", part(5) + "\n\n" + part(6)),
 ("md", "## Try changing this\n\n- Widen the context from 300 to 1,000 characters each side. Does linking improve?\n- Add “offset” to the ambiguous words: its candidates are bias, sensor bias and steady-state error. Label ten mentions yourself.\n- On your own computer, run spaCy's small English model over a lesson and compare its entities with the glossary's."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l58_yt.py"))

F = "../lessons/58-information-extraction/"
TERMS = [
 dict(id="information-extraction", name="Information extraction", also="IE", defn="Turning text into structured facts: finding the things it mentions, linking them to known entries and extracting the relations between them.",
      phys="Reading maintenance logs with a parts catalogue open and writing down which part, which fault, which action.", first=(F + "#why", "Lesson 58 · 1 From text to facts"), rel=["entity-linking", "named-entity-recognition", "knowledge-graph"]),
 dict(id="entity-linking", name="Entity linking", also="disambiguation, NIL link", defn="Deciding which entry in a knowledge base a mention in text refers to, or that none does.",
      phys="Telling the neuron’s bias from a sensor’s bias by the words around it: 92.0% right on 112 course mentions.", first=(F + "#link", "Lesson 58 · 3 Which bias is this?"), rel=["information-extraction", "named-entity-recognition"]),
 dict(id="named-entity-recognition", name="Named entity recognition", also="NER, mention detection", defn="Finding the spans of text that name things, such as people, places, organisations or domain terms, and tagging their kind.",
      phys="A dictionary of 1,631 course terms found 92.7% of the words the lessons link to the glossary.", first=(F + "#detect", "Lesson 58 · 2 Finding the mentions"), rel=["information-extraction", "entity-linking"]),
 dict(id="provenance", name="Provenance", also="source tracking, named graph", defn="A record, kept with each fact, of where it came from: the document, who added it and when.",
      phys="Keeping the source with “flight controller is a toy” shows at once that only an untrusted page said it.", first=(F + "#security", "Lesson 58 · 8 Planted facts"), rel=["information-extraction", "knowledge-graph"]),
]
