"""Lesson 57 · Ontologies and graph queries.
Experiment (course machine, plain Python, /home/user/s9/l57/exp2.py = l57_ref.py with onto.py = l57_onto_ref.py): a small drone ontology of
78 triples (20 classes and their subclass links, 6 properties with domain and range, one quadcopter's parts and facts), five inference rules
(subclass is transitive, instances inherit classes, domain, range, subproperty, transitive part-of) run to a fixed point: 105 new triples in 4
rounds, 7.1 ms. Before inference no instance is typed Sensor; after, baro1, cam1, imu1 (baro1 only through the domain of "measures").
Parts of x500: 7 stated, 18 after inference. Faulty part on x500: motor3 (bearingWear). Query 0.115 ms. Mistake: with partOf's range written as
Drone, the arms, motors and flight controller are all inferred to be drones (10 "drones"). Injection: pasting the user's text into the query
text returns 1 triple for "bearingWear" and all 183 for "?f . ?s ?p ?o"; allowing only a plain name refuses the attack.
Sources: rdflib LICENSE (BSD 3-Clause). Reading: Hogan et al., Knowledge Graphs (arXiv 2003.02320), sections 2 Data Graphs, 3 Schema,
Identity, Context and 4 Deductive Knowledge; Poole and Mackworth, Artificial Intelligence (3rd edition, free online), chapter 16, Knowledge
Graphs and Ontologies (titles checked)."""
import sys, os, json, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l57_results.json")))
spec = importlib.util.spec_from_file_location("onto57", os.path.join(HERE, "l57_onto_ref.py")); ONTO = importlib.util.module_from_spec(spec); spec.loader.exec_module(ONTO)
TRIPLES = sorted(ONTO.T)

S = []
S.append(dict(id="why", toc="Why structure", h2="Facts that search cannot give you", body=f'''
  <p>Search finds passages that mention a motor. It cannot answer “which parts of this drone are actuators, and which of them has a fault?”, because that needs facts joined together: motor3 is a Motor, a Motor is an Actuator, motor3 is mounted on arm3, arm3 is part of the drone, motor3 has bearing wear. An <a href="{G}ontology">ontology</a> writes such knowledge down in a form a program can reason over: the kinds of things (classes), how kinds relate (a Motor is a kind of Actuator), the relations allowed between things, and the facts about particular things.</p>
  <p>It is the difference between a stack of maintenance notes and a parts catalogue with an exploded diagram. The notes have more words; the catalogue can be followed, counted and checked.</p>
'''))

S.append(dict(id="triples", toc="Triples", h2="Everything is a triple", body=f'''
  <p>The standard way (the W3C’s RDF) writes every fact as a <a href="{G}triple">triple</a>: subject, predicate, object.</p>
  <ul>
   <li><code>motor3 type Motor</code> · <code>Motor subClassOf Actuator</code> · <code>motor3 mountedOn arm3</code> · <code>arm3 partOf x500</code> · <code>motor3 hasFault bearingWear</code></li>
  </ul>
  <p>A set of triples is a graph: things are nodes, predicates are labelled arrows. Our drone ontology has {R["base"]} triples: 21 classes joined by 20 subclass links (Barometer, IMU, Camera are Sensors; Motor is an Actuator; Battery a PowerSource; all are Components), six properties with rules about what they connect (partOf, mountedOn, measures, runs, poweredBy, hasFault), and one quadcopter, x500, with its arms, motors, propellers, battery, flight controller and companion computer. In real systems each name is a web address (an IRI), so that two organisations’ “Motor” can be told apart or deliberately joined.</p>
'''))

S.append(dict(id="query", toc="Graph queries", h2="Querying with patterns", body=f'''
  <p>A query is a pattern of triples with blanks, written as variables starting with ?, and the answer is every way of filling the blanks so that all the triples exist. The standard language is SPARQL; our notebook’s twenty-line matcher does the core of it:</p>
  <p class="eq">?c hasFault ?f . ?c partOf x500</p>
  <p>reads “some ?c has some fault ?f, and that same ?c is part of x500”. The matcher tries each triple for the first pattern, keeps the bindings that fit, and carries them into the next pattern, a join, exactly what a database does. Answer: ?c = {R["faulty"][0]["?c"]}, ?f = {R["faulty"][0]["?f"]}, in {R["query_ms"]} ms. In SPARQL the same question is <code>SELECT ?c ?f WHERE {{ ?c :hasFault ?f . ?c :partOf :x500 }}</code>, and the open rdflib library (BSD licence) runs it offline in Python.</p>
  <p>But look closely: motor3 is <i>mounted on</i> arm3, and nothing says it is part of x500. The query only works because of the next section.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("onsteps", "Worked example: rules add facts",
    "Four rule applications on our drone. Press Play, or use Back and Next.",
    "Step-through of inference: subproperty, transitive part-of, subclass, and domain rules adding new triples", viewbox="0 0 420 300")

S.append(dict(id="infer", toc="Inference", h2="Rules that add facts", body=f'''
  <p>The ontology also holds rules about its own vocabulary, and <a href="{G}inference-rule">inference</a> applies them until nothing new appears:</p>
  <ul>
   <li><b>Subclass:</b> if X is a Motor and Motor is a subclass of Actuator, X is an Actuator.</li>
   <li><b>Subproperty:</b> mountedOn is a kind of partOf, so motor3 mountedOn arm3 gives motor3 partOf arm3.</li>
   <li><b>Transitive:</b> partOf is transitive, so motor3 partOf arm3 and arm3 partOf x500 give motor3 partOf x500.</li>
   <li><b>Domain and range:</b> whoever “measures” something is a Sensor; whatever something “runs” is Software.</li>
  </ul>
  {STEPS}
  <p>On our ontology, {R["rounds"]} rounds of the rules added {R["inferred"]} triples to the {R["base"]} stated, in {R["infer_ms"]} ms. Before inference, asking for every Sensor returns nothing, because no part was stated to be one; after, it returns {", ".join(R["sensors_inf"])}. baro1 was never typed at all: it is a Sensor only because it measures height, and the domain rule says whatever measures is a Sensor. The parts of x500 go from {R["parts_raw"]} stated to {R["parts_inf"]}.</p>
'''))

S.append(dict(id="mistake", toc="A wrong rule", h2="One wrong rule, many wrong facts", body=f'''
  <p>Rules apply literally and everywhere. In a first draft of this ontology, partOf’s range said its object is a <b>Drone</b>: “a component is part of a drone”. It sounds right. But propellers are part of motors, and motors are part of arms. With that one rule the reasoner concluded that {len(R["mistake_drones"]) - 1} things besides x500 are drones: {", ".join(x for x in R["mistake_drones"] if x != "x500")}.</p>
  <p>Nothing crashed and no warning appeared. The fix was to give partOf a broader range, an Assembly, of which both Component and Drone are kinds; after it only x500 is a Drone. The lesson for every knowledge base: test inferred facts as you would test code, with queries whose answers you know (“how many drones are there?”), and rerun them after every change to the rules.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Ontology lab", h2="Try it: query with and without inference", body='''
  <p>The same 78 triples in your browser. Write up to three patterns, one per line; words starting with ? are variables.</p>
  <div class="ctl"><label for="oex">Example</label><select id="oex">
   <option value="?x type Sensor">every sensor</option>
   <option value="?c hasFault ?f&#10;?c partOf x500">faulty parts of x500</option>
   <option value="?x partOf arm1">everything on arm1</option>
   <option value="?m poweredBy battery1&#10;?m type Actuator">actuators the battery feeds</option>
   <option value="?x type Drone">every drone</option></select>
   <label><input type="checkbox" id="oinf" checked> infer first</label>
   <label><input type="checkbox" id="obad"> partOf range = Drone (the mistake)</label></div>
  <textarea id="oq" rows="3" style="width:100%;font:14px var(--f-mono);padding:8px;border-radius:8px;border:1px solid var(--line2);background:var(--card);color:var(--ink)"></textarea>
  <div class="ctl"><button id="ogo" class="pri">Run</button></div>
  <div class="res" id="ores" aria-live="polite"></div>
  <ol class="try">
   <li>Ask for every sensor with and without inference. Where do the answers come from?</li>
   <li>Tick the mistake and ask for every drone. Which rule made each wrong answer?</li>
   <li>Write a query for “which software runs on a computer that is part of x500?”.</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: small, exact and offline", body=f'''
  <ul>
   <li><b>Tiny and fast.</b> {R["total"]} triples after inference, a few kilobytes; inference took {R["infer_ms"]} ms and a two-pattern query {R["query_ms"]} ms in plain Python on the course machine (an Intel Xeon at 2.10 GHz). A whole aircraft’s parts catalogue as triples fits on a small board and answers in milliseconds, with no model and no network.</li>
   <li><b>Exact answers.</b> Unlike search, a graph query returns all and only what matches. For “which parts on this airframe need inspection?” that matters more than speed.</li>
   <li><b>Where it costs.</b> Our rules loop over every triple each round; for millions of triples use an engine with indexes (rdflib for small graphs, dedicated triple stores beyond), and run inference once when the data changes rather than at every query.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: query injection", body=f'''
  <p>A maintenance app asks the user which fault to look up and builds the query by pasting the answer into text: <code>"?c hasFault " + answer</code>. Typed normally, “bearingWear”, it returns {R["unsafe_normal"]} result. Typed as <code>?f . ?s ?p ?o</code>, it turns the query into “anything with any fault, and also every triple there is”, and returned all {R["unsafe_attack"]} triples, including whatever the user was never meant to see. It is SQL injection under another name, and it happens the moment a language model writes the user’s words into a query too.</p>
  <p>The fix is the same as for SQL: never build query text from user input. Pass the user’s value as a parameter that can only ever be a constant (SPARQL engines and rdflib accept bound values for variables), or check it against what is allowed (here, a plain name, which refused the attack). When an agent generates queries (Stage 10), run them with an account that can only read the parts of the graph that user may see, so a bad query cannot reach more than a good one.</p>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where ontologies and graph queries are used", body='''
  <ul>
   <li><b>Engineering and maintenance:</b> parts, assemblies and fault codes as a graph; “what else is affected if this pump fails?” is a path query.</li>
   <li><b>Medicine:</b> large open ontologies of diseases, drugs and anatomy, so that records from different hospitals mean the same thing.</li>
   <li><b>Search engines and assistants:</b> knowledge graphs behind the fact panels; Lesson 59 builds one from text.</li>
   <li><b>Agents:</b> a graph of tools, permissions and data gives an agent exact facts to plan with, where retrieved text would only be a guess.</li>
  </ul>
  <p>Two cautions. An ontology is a model of the world, and its rules can be wrong in ways that spread silently (section 5); test it. And it only knows what was put in; joining it with search over text (Lesson 59) covers what nobody wrote as triples.</p>
'''))

ROUTE = [("Knowledge as triples", "Sections 1–3 · why, triples, graph queries", ["why", "triples", "query"]),
         ("Reasoning", "Sections 4–6 · inference, a wrong rule, the lab", ["infer", "mistake", "lab"]),
         ("Size and safety", "Sections 7–9, the quiz, then the notebook", ["edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What does “?c hasFault ?f . ?c partOf x500” ask for?", ["Every fault that could possibly happen to any drone anywhere", "Each part of x500 that has a fault, with the fault", "The number of parts", "Whether x500 is a drone"], 1, "The same ?c must fit both patterns: a join.",
   ["Only stated faults on x500’s parts.", None, "It returns bindings, not a count.", "That would be ?x type Drone."]],
  ["Why did that query need inference to find motor3?", ["Because motor3 was missing from the triples that were written down", "Only “motor3 mountedOn arm3” was stated, not “partOf x500”", "Faults need inference", "The query was wrong"], 1, "Subproperty and transitive rules give motor3 partOf x500.",
   ["It is there.", None, "Faults were stated.", "It was right."]],
 ],
 "q2": [
  ["How did baro1 become a Sensor?", ["Someone wrote “baro1 type Sensor” in the list of triples", "It measures something, and whatever measures is a Sensor", "It is part of fc1", "By search"], 1, "The domain rule of “measures”.",
   ["It was never typed.", None, "Being part of something does not make it a sensor.", "No search."]],
  ["With partOf’s range set to Drone, why were motors called drones?", ["Because motors are drawn on the drone in every picture", "Props are part of motors, so the range rule made motors drones", "A bug in the Python code that runs the inference rules over the triples", "Motors spin propellers, so they count as flying things"], 1, "Rules apply literally and everywhere.",
   ["Pictures are not triples.", None, "The code did what the rule said.", "No."]],
 ],
 "final": [
  ["What is an ontology?", ["A large collection of documents written about one single subject", "Classes, relations and rules describing a domain, with facts", "A neural network", "A search index"], 1, "Knowledge in a form a program can reason over.",
   ["That is a corpus.", None, "No.", "No."]],
  ["How is “motor3 is mounted on arm3” written as a triple?", ["arm3 · motor3 · mounted", "motor3 · mountedOn · arm3", "mountedOn · motor3 · arm3", "motor3 · arm3"], 1, "Subject, predicate, object.",
   ["Order matters.", None, "Predicate goes in the middle.", "Three parts."]],
  ["What does a variable such as ?x do in a pattern?", ["It marks the end of the query so that the engine knows when it should stop", "It stands for any value; the answer lists every value that fits", "It names a class", "It deletes triples"], 1, "Bindings that satisfy all patterns.",
   ["No.", None, "Classes are names.", "Queries only read."]],
  ["Which rule turns “motor3 partOf arm3” and “arm3 partOf x500” into a new fact?", ["Subclass, because arm3 is a kind of x500", "Transitivity of partOf", "Domain of partOf", "Range of partOf"], 1, "motor3 partOf x500.",
   ["That is about classes.", None, "That types subjects.", "That types objects."]],
  ["How many triples did inference add to the 78 stated?", ["5", "105", "1,000", "None"], 1, "In 4 rounds, 7.1 ms.",
   ["Far more.", None, "Far fewer.", "Many."]],
  ["How should you catch a wrong rule like the range mistake?", ["Hope that the users of the system notice it after a while", "Queries with known answers, rerun after every change", "Delete inferred triples", "Use a bigger model"], 1, "“How many drones are there?” would have caught it.",
   ["Too late.", None, "Then the good ones go too.", "No model involved."]],
  ["A user types “?f . ?s ?p ?o” and gets every triple. What went wrong?", ["The triple store was corrupted by too many users at once", "User text was pasted into the query text: injection", "Inference ran twice", "The query was too short"], 1, "Pass values as parameters, or allow only plain names.",
   ["It was intact.", None, "Unrelated.", "Length was not the problem."]],
  ["Why is a graph query sometimes better than search?", ["Because graph queries can read documents nobody has written down", "It returns all and only what matches, exactly", "It is fuzzier", "It needs no data"], 1, "Exact joins over stated and inferred facts.",
   ["It only knows the triples.", None, "Exactness is the point.", "It needs triples."]],
 ],
}

TRJ = json.dumps([list(t) for t in TRIPLES])
STEPSJS = r'''
const OS=[['Stated','motor3 mountedOn arm3 · arm3 partOf x500 · motor3 type Motor · baro1 measures height.',''],
 ['Subproperty','mountedOn is a kind of partOf.','motor3 partOf arm3'],
 ['Transitive','partOf chains.','motor3 partOf x500'],
 ['Subclass','Motor subClassOf Actuator.','motor3 type Actuator'],
 ['Domain','measures has domain Sensor.','baro1 type Sensor']];
function drawO(st){let h='';const N={motor3:[90,150],arm3:[230,90],x500:[360,150],Motor:[90,260],Actuator:[230,260],baro1:[360,40],Sensor:[360,260]};
 const E=[['motor3','arm3','mountedOn',0],['arm3','x500','partOf',0],['motor3','Motor','type',0],['motor3','arm3','partOf',1],['motor3','x500','partOf',2],['motor3','Actuator','type',3],['baro1','Sensor','type',4]];
 E.forEach(([a,b,l,s])=>{if(s>st)return;const p=N[a],q=N[b],off=(a==='motor3'&&b==='arm3'&&l==='partOf')?14:0;h+=`<line x1="${p[0]}" y1="${p[1]+off}" x2="${q[0]}" y2="${q[1]+off}" style="stroke:${s?'var(--hot)':'var(--mute)'};stroke-width:${s===st&&s?3:1.6};${s?'stroke-dasharray:6 4':''}"/><text x="${(p[0]+q[0])/2}" y="${(p[1]+q[1])/2+off-6}" text-anchor="middle" style="font:11px var(--f-mono);fill:${s?'var(--hot)':'var(--mute)'}">${l}</text>`});
 Object.entries(N).forEach(([k,[x,y]])=>{if((k==='Actuator'&&st<3)||(k==='Sensor'&&st<4))return;const cls=/^[A-Z]/.test(k);h+=`<rect x="${x-38}" y="${y-14}" width="76" height="28" rx="${cls?14:6}" style="fill:var(--card);stroke:${cls?'var(--acc)':'var(--line2)'}"/><text x="${x}" y="${y+5}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink)">${k}</text>`});return h}
AM.stepper('onsteps',{steps:OS,draw:drawO});
'''

LABJS = r'''
const $=id=>document.getElementById(id);const BASE=@@T@@;
function infer(T){T=new Set(T.map(t=>t.join('|')));const arr=()=>[...T].map(s=>s.split('|'));let r=0;
 while(true){const A=arr(),sub=A.filter(t=>t[1]==='subClassOf'),tr=new Set(A.filter(t=>t[1]==='type'&&t[2]==='TransitiveProperty').map(t=>t[0])),nw=new Set();
  for(const[a,,b]of sub)for(const[b2,,c]of sub)if(b===b2)nw.add([a,'subClassOf',c].join('|'));
  for(const[s,p,o]of A){if(p==='type')for(const[a,,b]of sub)if(a===o)nw.add([s,'type',b].join('|'));
   for(const[q,rr,x]of A){if(q===p&&rr==='domain')nw.add([s,'type',x].join('|'));if(q===p&&rr==='range')nw.add([o,'type',x].join('|'));if(q===p&&rr==='subPropertyOf')nw.add([s,x,o].join('|'))}}
  for(const[s,p,o]of A)if(tr.has(p))for(const[s2,p2,o2]of A)if(p2===p&&s2===o)nw.add([s,p,o2].join('|'));
  let added=0;for(const x of nw)if(!T.has(x)){T.add(x);added++}r++;if(!added)return arr()}}
function match(T,pats,b={}){if(!pats.length)return[{...b}];const[pt,...rest]=pats;let out=[];for(const t of T){const nb={...b};let ok=true;for(let i=0;i<3;i++){const x=pt[i],v=t[i];if(x.startsWith('?')){if(x in nb&&nb[x]!==v){ok=false;break}nb[x]=v}else if(x!==v){ok=false;break}}if(ok)out=out.concat(match(T,rest,nb))}return out}
function run(){let T=BASE.map(t=>t.slice());if($('obad').checked){T=T.filter(t=>!(t[0]==='partOf'&&t[1]==='range')&&!(t[1]==='subClassOf'&&t[2]==='Assembly'));T.push(['partOf','range','Drone'])}
 const TI=$('oinf').checked?infer(T):T;const pats=$('oq').value.split('\n').map(l=>l.trim().split(/\s+/)).filter(p=>p.length===3).slice(0,3);
 if(!pats.length){$('ores').innerHTML='<div><span>Query</span><b>write patterns of three words, one per line</b></div>';return}
 const M=match(TI,pats),seen=new Set(),rows=[];for(const m of M){const k=JSON.stringify(m);if(!seen.has(k)){seen.add(k);rows.push(m)}}
 $('ores').innerHTML=`<div><span>Triples</span><b class="num">${T.length} stated${$('oinf').checked?', '+TI.length+' after inference':''}</b></div><div><span>Answers</span><b>${rows.length?rows.slice(0,24).map(m=>Object.entries(m).map(([k,v])=>k+' = '+v).join(', ')).join(' · '):'none'}</b></div>`}
$('oex').oninput=()=>{$('oq').value=$('oex').value;run()};['oinf','obad'].forEach(i=>$(i).oninput=run);$('ogo').onclick=run;$('oq').value=$('oex').value;run();
'''.replace("@@T@@", TRJ)

LESSON = dict(
    num=57, slug="57-ontologies", stage=9, stage_name="Knowledge representation, ingestion and retrieval", concept="ontology",
    title="Ontologies and graph queries", short="Ontologies",
    lede="Write knowledge down so a program can reason over it. You will describe a drone as triples, query it with patterns, let rules infer the facts nobody wrote, watch one wrong rule turn every motor into a drone, and close the door on query injection.",
    minutes=45, needs="needs Lesson 14",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-57-ontologies.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build it yourself: the drone ontology as triples, a pattern matcher with joins, five inference rules run to a fixed point, the range mistake, and query injection with its fix.",
    keyterms=[("ontology", "ontology"), ("triple", "triple"), ("inference-rule", "inference"), ("knowledge-graph", "knowledge graph")],
    prev=("Lesson 56 · Retrieval evaluation", "How much a search score means.", "../56-retrieval-evaluation/"),
    next=("Lesson 58 · Information extraction and entity linking", "Find the things in text and tie them to entries.", "../58-information-extraction/"),
    next_text="Nobody types triples for a whole library. Lesson 58 finds the things a text talks about and ties each mention to the right entry, measured against 331 links the course already makes and 112 mentions labelled by hand.",
    read='Hogan and others, <a href="https://arxiv.org/abs/2003.02320"><i>Knowledge Graphs</i></a> (free on arXiv), sections 2 Data Graphs, 3 Schema, Identity, Context and 4 Deductive Knowledge; then Poole and Mackworth, <a href="https://artint.info/3e/html/ArtInt3e.Ch16.html"><i>Artificial Intelligence</i></a> (3rd edition, free online), chapter 16, Knowledge Graphs and Ontologies.',
)

CHEAT = dict(
    lede="Triples, patterns, inference rules, a wrong rule and injection. Prints on one sheet.",
    key_aria="a fact is a triple of subject, predicate and object; a query is a pattern of triples with variables",
    key=[(None, "subject · predicate · object", "Triple", "motor3 mountedOn arm3"), ("Query", "?c hasFault ?f . ?c partOf x500", "Pattern", "→ motor3, bearingWear")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An <a href="../../../glossary/#ontology">ontology</a> writes classes, relations, rules and facts as <a href="../../../glossary/#triple">triples</a>. Queries are patterns joined on shared variables; <a href="../../../glossary/#inference-rule">inference</a> adds what the rules imply. Answers are exact, and rules apply literally.</p>'),
     dict(h="Rules", body='<table><tr><td>subclass</td><td class="eq">Motor ⊂ Actuator</td></tr><tr><td>subproperty</td><td class="eq">mountedOn ⊂ partOf</td></tr><tr><td>transitive</td><td class="eq">partOf chains</td></tr><tr><td>domain / range</td><td class="eq">measures → Sensor</td></tr></table>'),
     dict(h="Our drone", body='<table><tr><td>stated</td><td class="eq">78 triples</td></tr><tr><td>inferred</td><td class="eq">+105 in 4 rounds</td></tr><tr><td>sensors</td><td class="eq">0 → 3</td></tr><tr><td>parts of x500</td><td class="eq">7 → 18</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>One wrong range made 9 parts “drones”.</li><li>Test with queries whose answers you know.</li><li>Never paste user text into queries.</li><li>Query with a read-only account.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def match(T, pats, b={}):\n    if not pats: yield b; return\n    for t in T:\n        nb = bind(pats[0], t, b)          # fail on a clash with an earlier binding\n        if nb is not None: yield from match(T, pats[1:], nb)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python, so all of it runs in the browser lab.")
ON = open(os.path.join(HERE, "l57_onto_ref.py"), encoding="utf-8").read()
RF = open(os.path.join(HERE, "l57_ref.py"), encoding="utf-8").read()
C1 = "import itertools, time, re, json\n" + ON[ON.index("T = set()"):ON.index("def infer")].rstrip() + '''
print(BASE, "triples stated; for example:", sorted(T)[:4])'''
C2 = ON[ON.index("def match"):].rstrip() + '''

print("sensors, stated only:", sorted(b["?x"] for b in match(T, [("?x", "type", "Sensor")])))
print("faulty parts of x500, stated only:", [dict(b) for b in match(T, [("?c", "hasFault", "?f"), ("?c", "partOf", "x500")])])'''
C3 = ON[ON.index("def infer"):ON.index("def match")].rstrip() + '''

t = time.perf_counter(); TI, rounds = infer(T); print(f"inferred {len(TI) - BASE} new triples in {rounds} rounds, {(time.perf_counter() - t) * 1000:.1f} ms")
print("sensors:", sorted(b["?x"] for b in match(TI, [("?x", "type", "Sensor")])))
print("parts of x500:", len(list(match(TI, [("?x", "partOf", "x500")]))), "  faulty:", [dict(b) for b in match(TI, [("?c", "hasFault", "?f"), ("?c", "partOf", "x500")])])
TB = {t for t in T if t not in {("partOf", "range", "Assembly"), ("Component", "subClassOf", "Assembly"), ("Drone", "subClassOf", "Assembly")}} | {("partOf", "range", "Drone")}
print("with partOf's range = Drone, the drones are:", sorted(b["?x"] for b in match(infer(TB)[0], [("?x", "type", "Drone")])))'''
C4 = RF[RF.index("def unsafe"):RF.index("# the mistake")].replace('R["unsafe_normal"] = len(unsafe("bearingWear")); R["unsafe_attack"] = len(unsafe("?f . ?s ?p ?o")); R["safe_normal"] = len(safe("bearingWear")); R["safe_attack"] = "refused" if safe("?f . ?s ?p ?o") is None else len(safe("?f . ?s ?p ?o"))', '').rstrip() + '''

print("pasted, normal:", len(unsafe("bearingWear")), "   pasted, attack:", len(unsafe("?f . ?s ?p ?o")))
print("checked, normal:", len(safe("bearingWear")), "   checked, attack:", "refused" if safe("?f . ?s ?p ?o") is None else "let through")'''

NOTEBOOK = [
 ("md", "## 1. The drone as triples"),
 ("code", C1),
 ("md", "## 2. Pattern queries with joins"),
 ("code", C2),
 ("md", "## 3. Inference to a fixed point, and a wrong rule"),
 ("code", C3),
 ("md", "## 4. Security corner: query injection"),
 ("code", C4),
 ("md", "## Try changing this\n\n- Add a second drone with its own parts. Does every query still answer for the right one?\n- Add `poweredBy` as transitive. Which new facts appear, and are they right?\n- Write the faulty-parts query in SPARQL and run it with rdflib on your own computer."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l57_yt.py"))

F = "../lessons/57-ontologies/"
TERMS = [
 dict(id="ontology", name="Ontology", also="schema, vocabulary", defn="A formal description of a domain: its classes, how they relate, the relations allowed between things and rules about them, usually written as triples.",
      phys="A drone ontology says a Motor is an Actuator, mountedOn is a kind of partOf, and whatever measures is a Sensor.", first=(F + "#why", "Lesson 57 · 1 Facts that search cannot give you"), rel=["triple", "inference-rule", "knowledge-graph"]),
 dict(id="triple", name="Triple", also="RDF triple, subject–predicate–object", defn="One fact written as subject, predicate and object; a set of triples forms a graph.",
      phys="“motor3 mountedOn arm3” is one triple; the drone ontology starts with 78.", first=(F + "#triples", "Lesson 57 · 2 Everything is a triple"), rel=["ontology", "knowledge-graph"]),
 dict(id="inference-rule", name="Inference", also="reasoning, rule application", defn="Deriving new facts from stated ones by applying rules (subclass, subproperty, transitivity, domain and range) until nothing new appears.",
      phys="Four rounds of rules added 105 facts to the drone’s 78, and found three sensors nobody had typed.", first=(F + "#infer", "Lesson 57 · 4 Rules that add facts"), rel=["ontology"]),
 dict(id="knowledge-graph", name="Knowledge graph", also="KG", defn="A graph of entities and the typed relations between them, often with an ontology on top, used to answer questions by following and joining edges.",
      phys="The course’s glossary terms and their links form a graph of 322 nodes that Lesson 59 searches.", first=(F + "#triples", "Lesson 57 · 2 Everything is a triple"), rel=["ontology", "triple"]),
]
