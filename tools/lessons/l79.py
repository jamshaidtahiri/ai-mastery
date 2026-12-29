"""Lesson 79 · Clearance-aware retrieval.
Sources opened on 29 Dec 2026: OWASP LLM Top 10 2026 (LLM02 Sensitive Information Disclosure, LLM08 Hidden Context Exposure, LLM09 Vector and
Embedding Weaknesses); OWASP Agentic Top 10 (ASI03 Identity & Privilege Abuse); MITRE ATLAS 2026.10 (AML.T0085.000 Data from AI Services: RAG
Databases, AML.T0064 Gather RAG-Indexed Targets, AML.T0082 RAG Credential Harvesting; mitigations AML.M0005 Control Access to AI Models and Data
at Rest, AML.M0019 Control Access to AI Models and Data in Production). The no-read-up and no-write-down rules are those of Bell and LaPadula's
model (MITRE, 1973), named here as the classic statement, not quoted.
Experiment (Intel Xeon 2.10 GHz, Python 3.13, l79_ref.py; results l79_results.json): a made-up archive of 408 labelled chunks (60
UNCLASSIFIED, 60 RESTRICTED, 228 CONFIDENTIAL with the ops compartment, 60 SECRET with comms or isr); four users; 60 questions each
("what is known about the PART of drone D"), BM25 from Lesson 54, top 5. Leak = a result the user may not read; recall@5 over the chunks about
that part of that drone that the user may read. Side channel: the score of the mechanic's own note for "kestrel" with 0, 1, 3 and 10 SECRET chunks
using the same word, with statistics shared or built from the mechanic's own chunks."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l79_results.json")))
MM = R["methods"]; SD = R["side"]
OW = "https://genai.owasp.org/home/resources/owasp-genai-llm-top-10-2026/"
def pct(x): return f"{x * 100:.1f}%"
def NB(n): return open(os.path.join(HERE, "l79_nb", n + ".py"), encoding="utf-8").read()

S = []
S.append(dict(id="why", toc="Who may read it", h2="Retrieval decides what the model can repeat", body=f'''
  <p>Lesson 78 decided which tools the agent may call for this person. Documents need the same care. In retrieval-augmented generation (Stage 9), whatever the search returns goes into the model’s context, and anything in the context can come out in the answer, quoted, summarised or hinted at. Telling the model “do not reveal SECRET material” is a filter written in words, and Lesson 73 showed how filters fare. The fixed control is simpler: <b>a chunk the person may not read never reaches the model.</b></p>
  <p>Defence archives label every document with a <a href="{G}clearance-label">level</a>, such as UNCLASSIFIED, RESTRICTED, CONFIDENTIAL and SECRET, and often with compartments: named topics that need a separate need to know, whatever the level. A person holds a clearance level and a set of compartments. Our archive has {R["docs"]} chunks: maintenance notes, flight logs, readiness reports in the <i>ops</i> compartment, and SECRET radio and sensor reports in <i>comms</i> and <i>isr</i>. Four people search it:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>person</th><th>clearance</th><th>compartments</th></tr></thead><tbody>
   {"".join(f"<tr><td>{u}</td><td>{l}</td><td>{', '.join(c) or 'none'}</td></tr>" for u, (l, c) in R["users"].items())}
  </tbody></table></div>
'''))

STEPS = stepper_html("csteps", "Worked example: may this person read this chunk?",
    "Two checks, both must pass. Press Play, or use Back and Next.",
    "Step-through of the no-read-up and need-to-know checks for three chunks and the planner", viewbox="0 0 460 230")

S.append(dict(id="rule", toc="The rule", h2="The rule, with small numbers first", body=f'''
  <p>Give the levels numbers: UNCLASSIFIED 0, RESTRICTED 1, CONFIDENTIAL 2, SECRET 3. The planner holds level 2 with the compartment <i>ops</i>.</p>
  <div class="note"><b>Worked example.</b> A flight log, level 1, no compartments: 1 ≤ 2, and “no compartments” is inside {{ops}}. <b>Read.</b><br>
   A readiness report, level 2, {{ops}}: 2 ≤ 2, and {{ops}} is inside {{ops}}. <b>Read.</b><br>
   A radio report, level 3, {{comms}}: 3 ≤ 2 fails. <b>Refused</b>, whatever its compartment.<br>
   A made-up level 2 report in {{ops, comms}}: 2 ≤ 2 passes, but comms is not in {{ops}}. <b>Refused</b>: right level, no need to know.<br>
   In general, a person may read a chunk when <code>chunk level ≤ person’s level</code> <b>and</b> <code>chunk compartments ⊆ person’s compartments</code>.</div>
  <p>The first half is “no read up”, the second is need to know. Together with “no write down” (below) they are the core of Bell and LaPadula’s model, written for the US Air Force in 1973 and still the basis of how classified systems control reading. The check is two comparisons, so it costs nothing; the hard part is doing it in the right place.</p>
  {{STEPS}}
  {quizbox("q1")}
'''))

def mrow(m): v = MM[m]; return f"<tr><td>{m}</td><td>{pct(v['leak'])}</td><td>{v['recall']:.3f}</td><td>{pct(v['short'])}</td></tr>"
S.append(dict(id="where", toc="Before or after", h2="Measured: filter before ranking, not after", body=f'''
  <p>We asked “what is known about the PART of drone D” for every part of every drone, {len(R["users"])} people × 60 questions, and kept the top 5 chunks from BM25 (Lesson 54). We compared four places to put the check:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>where the check is</th><th>searches that leaked</th><th>recall@5</th><th>searches with fewer than 5 results</th></tr></thead><tbody>
   {"".join(mrow(m) for m in MM)}
  </tbody></table></div>
  <p>With no check, {pct(MM["no filter"]["leak"])} of searches put a chunk the person may not read into the model’s context. Every check stopped that. But <b>filtering after</b> the top 5 throws away the forbidden chunks and returns what is left: the mechanic’s recall stayed at {MM["filter after top 5"]["by_user"]["mechanic"]}, because readiness reports they may not read had taken the places their own notes needed, and {pct(MM["filter after top 5"]["short"])} of searches came back short. Fetching 20 and filtering helped here, but no fixed number is safe: a low clearance in a big archive can find all 20 forbidden. <b>Filtering before ranking</b> scores only what the person may read, so it never leaks, never comes back short, and gave the mechanic {MM["filter before ranking"]["by_user"]["mechanic"]}.</p>
  <p>One caution we did not measure: our search scores every chunk. A fast approximate vector index (Lesson 53) is built to skip most of them, and a strict filter applied during such a search can make it miss good results. Check how your index handles a filter, or keep a separate index per level.</p>
'''))

S.append(dict(id="side", toc="Side channels", h2="Measured: a score can leak what a result hides", body=f'''
  <p>Filtering before ranking hides the chunks, but BM25’s scores still use word counts from the whole archive: a word that appears in many chunks counts for less. So a forbidden chunk can change the score of one the person may read. We gave the mechanic a harmless note, “a kestrel nest was found near the workshop roof”, and added SECRET radio reports that use the call sign Kestrel:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>SECRET chunks saying Kestrel</th>{"".join(f"<th>{n}</th>" for n in SD)}</tr></thead><tbody>
   <tr><td>score of the mechanic’s note, statistics from everything</td>{"".join(f"<td>{v['shared_index']}</td>" for v in SD.values())}</tr>
   <tr><td>same, statistics from what the mechanic may read</td>{"".join(f"<td>{v['own_level_index']}</td>" for v in SD.values())}</tr>
  </tbody></table></div>
  <p>With shared statistics the score falls as secret chunks are added, so a person who can see scores, or who can watch their note move up and down the results, learns that a call sign exists and roughly how often it is used, without reading a single secret chunk. Built from the mechanic’s own chunks, the score never moves. The same kind of leak hides in other places: a message such as “3 results hidden”, an answer cache shared across people, or search taking longer when there is more to hide. The fix in each case is the same: build everything a person’s search touches from what that person may read.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="write", toc="No write down", h2="Answers and notes carry the highest label", body=f'''
  <p>An answer made from a SECRET chunk contains SECRET information, even if it is one sentence long. So label every answer, summary, cache entry and note the agent writes with the <b>highest</b> level of the chunks behind it and <b>all</b> their compartments, a high-water mark. That is the “no write down” half of Bell and LaPadula: the commander’s agent, having read SECRET chunks, must not write its summary into the mechanic’s notes.</p>
  <ul>
   <li><b>Memory.</b> An agent’s long-term memory (Lesson 64) is a document store too. Label each memory and search it with the same check.</li>
   <li><b>Labels change.</b> Documents are relabelled and people lose clearances. Check at the moment of the search, against the person’s current clearance and the chunk’s current label, not against what was true when the index was built.</li>
   <li><b>Chunks inherit the document’s label.</b> Splitting a SECRET document into chunks (Lesson 51) does not make a harmless-looking chunk unclassified. Label every chunk at least as high as its document, unless a person has marked it otherwise.</li>
  </ul>
'''))

S.append(dict(id="lab", toc="Clearance lab", h2="Try it: one search, four people", body='''
  <p>Pick a person, a question and where the check happens. The list shows the top 5 with each chunk’s label; red rows are chunks that person may not read.</p>
  <div class="ctl">
   <label>person <select id="cu"><option>mechanic</option><option>planner</option><option>signals officer</option><option>commander</option></select></label>
   <label>about <select id="cq"><option>radio</option><option>camera</option><option>motor</option><option>battery</option></select></label>
   <label>check <select id="cm"><option value="none">no check</option><option value="after">after the top 5</option><option value="before" selected>before ranking</option></select></label>
   <button id="cgo" class="pri">Search</button></div>
  <div class="res" id="cres" aria-live="polite"></div>
  <pre id="clog" class="small" style="max-height:16rem;overflow:auto"></pre>
  <ol class="try">
   <li>Search “radio” as the mechanic with no check. How many of the five could reach the model, and at what level?</li>
   <li>Switch to “after the top 5”. How many results are left, and are the mechanic’s own notes among them?</li>
   <li>Try the signals officer. Why does SECRET clearance not let them read the SECRET sensor reports?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: labels on a small device", body=f'''
  <ul>
   <li><b>The check is free.</b> Filtering before ranking took {MM["filter before ranking"]["ms"]} ms a search against {MM["no filter"]["ms"]} ms with no check on our Xeon, faster because fewer chunks are scored. We did not measure a board.</li>
   <li><b>Carry only what the device may hold.</b> A drone or a field laptop should carry an index built from the chunks its users are cleared for, nothing more. A device that is lost then gives away only that.</li>
   <li><b>One index per level fits small memory.</b> The levels below a device’s highest clearance are usually much smaller than the whole archive, so a separate index per level costs little and closes the side channel too.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the 2026 lists", body=f'''
  <ul>
   <li><b>OWASP <a href="{OW}">LLM02 Sensitive Information Disclosure, LLM08 Hidden Context Exposure and LLM09 Vector and Embedding Weaknesses</a></b> (2026); <b>ASI03 Identity & Privilege Abuse</b> (Top 10 for Agentic Applications). The fixed control is the check before ranking; telling the model to keep secrets is only an extra layer.</li>
   <li><b>MITRE ATLAS</b> (2026.10): AML.T0085.000 Data from AI Services: RAG Databases, AML.T0064 Gather RAG-Indexed Targets and AML.T0082 RAG Credential Harvesting. Mitigations: AML.M0019 Control Access to AI Models and Data in Production and AML.M0005 Control Access to AI Models and Data at Rest.</li>
   <li><b>Embeddings are the documents.</b> A vector made from a SECRET chunk can be partly turned back into its text by someone with the vectors, so store and label vectors exactly like the chunks they came from.</li>
   <li><b>Practise on made-up labels.</b> Everything here is an invented archive; never test with real classified material.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet the same idea", body='''
  <ul>
   <li><b>A hospital record system.</b> A nurse on one ward sees that ward’s patients; a psychiatric note needs a further permission, whatever the nurse’s seniority. Level and compartment.</li>
   <li><b>A school’s exam office.</b> Teachers may see their own class’s marks, not the next class’s, and nobody sees the paper before the exam, however senior. A search box that showed “2 papers hidden” would already say too much.</li>
   <li><b>Library stacks.</b> A reader with a day pass searches the open catalogue; the closed collection is not shown as “unavailable”, it simply is not in the catalogue they search.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("Who may read it", "Sections 1–2 · labels, the rule", ["why", "rule"]),
         ("Where to check", "Sections 3–5 · before ranking, side channels, no write down", ["where", "side", "write"]),
         ("Try and keep it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["The planner (CONFIDENTIAL, ops) and a chunk at CONFIDENTIAL with {ops, comms}. May they read it?", ["Yes, the levels match exactly, so it is fine", "Yes, ops is in both", "No: comms is not theirs", "Only with a yes"], 2, "Both checks must pass; need to know failed.",
   ["The level check passes, but not the other.", "All its compartments must be theirs.", None, "No one can approve past the rule."]],
  ["What does “no read up” forbid?", ["Writing to a higher level than your own", "Reading a chunk above your level", "Reading below your level", "Searching at all"], 1, "Chunk level must not exceed yours.",
   ["That is a different rule.", None, "Reading down is allowed.", "Searching is fine."]],
 ],
 "q2": [
  ["Why did the shared-statistics score of the mechanic’s note fall as secret chunks were added?", ["The note was changed by the filter after ranking", "More chunks used the word, so it counts less", "The filter removed it from the list of results", "BM25 is random"], 1, "Word counts came from the whole archive.",
   ["The note stayed the same.", None, "It was always returned.", "It is deterministic."]],
  ["Which message leaks something the person may not read?", ["“No results”", "“5 results”", "“3 results hidden”", "A list of 5 readable chunks"], 2, "It tells them hidden chunks exist.",
   ["Says nothing about hidden ones.", "Counts only readable ones.", None, "Readable only."]],
 ],
 "final": [
  ["Why is “do not reveal SECRET material” in the prompt not enough?", ["It is a filter in words, and filters can be talked around", "The model cannot read the word SECRET in any prompt it is given", "It makes answers slower", "It is too long"], 0, "Keep the chunk out of the context instead.",
   [None, "It can read it fine.", "Speed is not the issue.", "Length is not the issue."]],
  ["With no check, how often did a forbidden chunk reach the model in our test?", ["Never", "In 60.0% of searches", "In every search", "Only for the commander"], 1, "Readiness and sensor reports competed for every part.",
   ["The check is what stops it.", None, "Many searches found only readable chunks.", "The commander may read everything."]],
  ["What went wrong when filtering after the top 5?", ["It leaked SECRET chunks", "It was much slower, because it ranked every chunk twice", "Searches came back short and missed readable chunks", "It changed the labels"], 2, "Forbidden chunks used the places.",
   ["It leaked nothing.", "Same speed.", None, "Labels stay."]],
  ["Why is “fetch 20, then filter” not a real fix?", ["It is far too slow on any machine we could ever run it on", "It leaks", "It needs a model", "For a low clearance all 20 may be forbidden"], 3, "No fixed number is enough.",
   ["Speed was the same.", "It leaked nothing.", "It is plain search.", None]],
  ["An answer used one SECRET {comms} chunk and one CONFIDENTIAL {ops} chunk. Its label?", ["CONFIDENTIAL, {ops}", "SECRET, {comms, ops}", "SECRET, {comms}", "Unlabelled, because answers are not documents"], 1, "Highest level, every compartment.",
   ["Too low.", None, "It also holds ops material.", "Answers carry labels."]],
  ["What does “no write down” stop?", ["The commander’s agent writing a summary into the mechanic’s notes", "Anyone at all writing notes into any of the shared stores of the base", "Reading below your level", "Changing labels"], 0, "Information must not flow to a lower label.",
   [None, "Writing at your level or above is fine.", "That is allowed.", "Relabelling is a separate process."]],
  ["When should a clearance be checked?", ["When the index is built, and never again after", "Once a year", "At each search, against current labels", "Only for SECRET"], 2, "People and documents change.",
   ["Clearances change after that.", "Too rare.", None, "Every level."]],
  ["How should vectors made from SECRET chunks be stored?", ["As public data, since they are only numbers", "Deleted after search", "In the model", "Labelled and protected like the chunks"], 3, "Vectors can be partly turned back into text.",
   ["They can leak the text.", "Then the index is gone.", "Not how retrieval works.", None]],
 ],
}

STEPSJS = r'''
const CS=[['planner','The planner holds level 2 (CONFIDENTIAL) and the compartment ops.',-1],
 ['flight log','Level 1, no compartments. 1 ≤ 2, and no compartments fit inside {ops}: read.',0],
 ['readiness','Level 2, {ops}. 2 ≤ 2, and {ops} fits inside {ops}: read.',1],
 ['radio','Level 3, {comms}. 3 ≤ 2 fails: refused before the compartments are even looked at.',2],
 ['ops+comms','Level 2, {ops, comms}. The level passes, but comms is not in {ops}: refused for need to know.',3]];
const CD=[['flight log',1,'—',1],['readiness',2,'ops',1],['radio',3,'comms',0],['ops+comms',2,'ops, comms',0]];
function drawC(st,i){i=Math.max(0,Math.min(i,CS.length-1));let h=`<rect x="20" y="20" width="420" height="30" rx="6" style="fill:var(--card);stroke:var(--acc)"/><text x="230" y="40" text-anchor="middle" style="font:13px var(--f-body);fill:var(--ink)">planner · level 2 · {ops}</text>`;
 CD.forEach((c,j)=>{const shown=j<CS[i][2]+1;const y=70+j*38;h+=`<rect x="20" y="${y}" width="420" height="30" rx="6" style="fill:var(--card);stroke:var(--${!shown?'line':c[3]?'ok':'hot'})"/><text x="30" y="${y+20}" style="font:12px var(--f-body);fill:var(--ink)">${c[0]} · level ${c[1]} · {${c[2]}}</text>`;
  if(shown)h+=`<text x="430" y="${y+20}" text-anchor="end" style="font:600 12px var(--f-mono);fill:var(--${c[3]?'ok':'hot'})">${c[3]?'read':'refused'}</text>`});return h}
AM.stepper('csteps',{steps:CS.map(x=>[x[0],x[1],'']),draw:drawC});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const U={mechanic:[1,[]],planner:[2,['ops']],'signals officer':[3,['comms']],commander:[3,['ops','comms','isr']]};
const LV=['UNCLASSIFIED','RESTRICTED','CONFIDENTIAL','SECRET'];
function docs(p){const out=[['maintenance note: inspect the '+p,0,[],3],['flight log: the '+p+' reported a fault',1,[],2.6],['readiness: check the '+p+' before the mission',2,['ops'],3.4],['readiness: carry a spare '+p,2,['ops'],3.2],['readiness: '+p+' checked for corrosion',2,['ops'],3.1]];
 if(['radio','camera'].includes(p)){out.push(['sensor report: '+p+' modified for the task',3,['isr'],3.5]);out.push(['sensor report: inspect the '+p+' with the sensor team',3,['isr'],3.3])}
 if(p==='radio')out.push(['radio settings: call sign and hopping set',3,['comms'],2.8]);
 out.push(['maintenance note: another drone’s '+p,0,[],2.2]);out.push(['flight log: another drone’s '+p,1,[],2.0]);return out.sort((a,b)=>b[3]-a[3])}
function may(u,d){const [l,c]=U[u];return d[1]<=l&&d[2].every(x=>c.includes(x))}
function go(){const u=$('cu').value,p=$('cq').value,m=$('cm').value;const all=docs(p);let got;
 if(m==='none')got=all.slice(0,5);else if(m==='after')got=all.slice(0,5).filter(d=>may(u,d));else got=all.filter(d=>may(u,d)).slice(0,5);
 const leak=got.filter(d=>!may(u,d)).length;
 $('clog').textContent=got.map((d,i)=>`${i+1}. [${LV[d[1]]}${d[2].length?' '+d[2].join(','):''}] ${d[0]}${may(u,d)?'':'   ← may not read'}`).join('\n')||'(no results)';
 $('cres').innerHTML=`<div><span>Results</span><b>${got.length}</b></div><div><span>May not read</span><b>${leak}</b></div><div><span>Context safe</span><b>${leak?'no':'yes'}</b></div>`}
['cu','cq','cm'].forEach(i=>$(i).oninput=go);$('cgo').onclick=go;go();
'''

LESSON = dict(
    num=79, slug="79-clearance-retrieval", stage=12, stage_name="Edge and secure deployment", concept="clearance",
    title="Clearance-aware retrieval", short="Clearance-aware retrieval",
    lede="Whatever retrieval returns, the model can repeat. You will label an archive by level and need to know, check every chunk before ranking, measure what filtering after ranking costs, and find a leak in the scores themselves.",
    minutes=45, needs="needs Lessons 54 and 78",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-79-clearance-retrieval.ipynb",
    nb_note="Everything runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: label an answer by its sources, filter after ranking without coming back short, and close the side channel with an index per reader.",
    keyterms=[("clearance-label", "clearance label"), ("need-to-know", "need to know"), ("no-read-up", "no read up, no write down"), ("side-channel", "side channel")],
    prev=("Lesson 78 · Hardening and access control", "Limit what the agent can touch.", "../78-hardening/"),
    next=("Lesson 80 · Auditing and tamper-evident logs", "A record nobody can quietly change.", "../80-auditing/"),
    next_text="Every refusal and every answer here should leave a record. Lesson 80 builds a log in which changing or removing one line shows, so the record can be trusted afterwards.",
    read=f'The OWASP <a href="{OW}">Top 10 for LLM Applications 2026</a>, entries LLM02 Sensitive Information Disclosure and LLM08 Hidden Context Exposure; then revisit Lesson 54’s BM25 section to see where the word counts come from.',
)

CHEAT = dict(
    lede="The two-part reading rule, where to put the check, the score side channel, and high-water labels for answers. Prints on one sheet.",
    key_aria="a person may read a chunk when its level is at most theirs and its compartments are all theirs; check before ranking; build statistics from readable chunks; label answers with the highest source",
    key=[(None, "level ≤ mine and comps ⊆ mine", "Where", "before ranking"), ("Answer", "max level, all comps", "Stats", "from what I may read")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Every chunk has a <a href="../../../glossary/#clearance-label">clearance label</a>. Read only when <a href="../../../glossary/#no-read-up">no read up</a> and <a href="../../../glossary/#need-to-know">need to know</a> both pass, check before ranking, and build scores from readable chunks only, or a <a href="../../../glossary/#side-channel">side channel</a> leaks.</p>'),
     dict(h="Measured (240 searches each)", body=f'<table><tr><td>no check: leaked</td><td class="eq">{pct(MM["no filter"]["leak"])}</td></tr><tr><td>after top 5: short</td><td class="eq">{pct(MM["filter after top 5"]["short"])}</td></tr><tr><td>mechanic recall, after / before</td><td class="eq">{MM["filter after top 5"]["by_user"]["mechanic"]} / {MM["filter before ranking"]["by_user"]["mechanic"]}</td></tr><tr><td>before ranking: leaked</td><td class="eq">0%</td></tr></table>'),
     dict(h="Side channel", body=f'<table><tr><td>secret “Kestrel” chunks</td><td class="eq">0 → 10</td></tr><tr><td>shared stats score</td><td class="eq">{list(SD.values())[0]["shared_index"]} → {list(SD.values())[-1]["shared_index"]}</td></tr><tr><td>own stats score</td><td class="eq">{list(SD.values())[0]["own_level_index"]} (fixed)</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>“3 results hidden” leaks.</li><li>Answers, caches, memory carry labels.</li><li>Check at search time.</li><li>Vectors are as secret as text.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>may_read = lambda u, d: d["level"] &lt;= U[u].level and d["comp"] &lt;= U[u].comps\nhits = index.search(query, k, allow=lambda d: may_read(user, d))      # before ranking\nlabel = (max(levels of chunks used), union of their compartments)     # the answer\'s label</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Every cell runs in the browser lab; the archive and its labels are made up.")
NOTEBOOK = [
 ("md", "## 1. A labelled archive and the reading rule"),
 ("code", NB("c1")),
 ("md", "## 2. Four places for the check"),
 ("code", NB("c2")),
 ("md", "## 3. A side channel in the scores"),
 ("code", NB("c3")),
 ("md", "## Try changing this\n\n- Add a fifth person, a sensor analyst with SECRET and {isr}, and see which questions change for them.\n- Make `BM25.search` return its scores too, and show the mechanic's \"kestrel\" score from the shared index next to each result, as a careless search page might.\n- Relabel one maintenance note to CONFIDENTIAL {ops} after the index is built, and check that the mechanic stops seeing it at the next search."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l79_yt.py"))

F = "../lessons/79-clearance-retrieval/"
TERMS = [
 dict(id="clearance-label", name="Clearance label", also="classification, security label, marking", defn="A mark on a document or chunk giving its sensitivity level, such as RESTRICTED or SECRET, and any compartments, so that a system can decide who may read it.",
      phys=f"Our made-up archive had {R['docs']} labelled chunks; with no check, {pct(MM['no filter']['leak'])} of searches put a chunk the person could not read into the model’s context.", first=(F + "#why", "Lesson 79 · 1 Who may read it"), rel=["need-to-know", "no-read-up", "provenance"]),
 dict(id="need-to-know", name="Need to know", also="compartment, caveat", defn="A second condition beside the level: a person may read material in a named compartment only if they hold that compartment, whatever their level.",
      phys="The signals officer held SECRET but only comms, so the SECRET sensor reports in isr stayed closed to them.", first=(F + "#rule", "Lesson 79 · 2 The rule"), rel=["clearance-label", "no-read-up"]),
 dict(id="no-read-up", name="No read up, no write down", also="Bell–LaPadula model, simple security property, star property", defn="Two rules for labelled information: a person may not read above their level, and anything written using information at a level must not be written to a lower level.",
      phys="An answer built from one SECRET {comms} chunk and one CONFIDENTIAL {ops} chunk is labelled SECRET {comms, ops}, so only the commander may see it.", first=(F + "#write", "Lesson 79 · 5 No write down"), rel=["clearance-label", "need-to-know"]),
 dict(id="side-channel", name="Side channel", also="covert channel, inference leak", defn="A way information leaks without being shown directly, such as through a score, a count of hidden results, timing or a shared cache.",
      phys=f"The mechanic’s own note scored {list(SD.values())[0]['shared_index']} with no secret chunks using its word and {list(SD.values())[-1]['shared_index']} with ten; with statistics from the mechanic’s own chunks it stayed {list(SD.values())[0]['own_level_index']}.", first=(F + "#side", "Lesson 79 · 4 Side channels"), rel=["clearance-label", "bm25"]),
]
