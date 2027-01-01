"""Lesson 86 · Observability without a cloud.
Experiment (Intel Xeon 2.10 GHz, 4 cores, Python 3.13; a small tracer in l86_tracer_ref.py, the instrumented workflow in l86_pipeline_ref.py,
measurements in l86_ref.py with opentelemetry-sdk and -api 1.46.2 and opentelemetry-semantic-conventions 0.67b2 (Apache-2.0); results
l86_results.json). 90 questions x 5: per request p50 / p95 microseconds: no tracing 1,214 / 1,632; small tracer in memory 1,216 / 1,631; to a
file 1,292 / 1,722; OpenTelemetry SDK with the simple processor to a local file 1,905 / 2,346; with the batch processor 1,473 / 1,912. Bytes
a trace: 1,649 small tracer, 3,518 SDK. Steps (p50 / p95 us, share of step time): unknown-word check 7.4 / 10.0, 0.9%; retrieval 151 / 367,
13.9%; evidence check 7.9 / 12.2, 0.6%; extracting the answer 988 / 1,129, 71.6%; support check 201 / 252, 12.9%. Planted fault (every 10th
support check waits 20 ms): 17 of 270 requests over 10 ms, p50 1.26 ms, p95 21.4 ms; the longest child of all 17 was the support check.
Sampling 270 traces: keep all 270 (17 slow); 1 in 10 at random 25 (1 slow); 1 in 10 plus every trace over 10 ms 41 (17 slow).
Sources: OpenTelemetry GenAI semantic conventions v0.1.0 (status Development; github.com/open-telemetry/semantic-conventions-genai, read
Jan 1 2027): invoke_agent when a model drives the control flow, invoke_workflow when the application does; span name "{operation} {agent
name}"; retrieval span "retrieval" with gen_ai.retrieval.top_k (recommended), query text and documents opt-in; execute_tool span
"execute_tool {gen_ai.tool.name}", tool name required; all span kinds INTERNAL.
Reading: Huyen, AI Engineering, chapter 10 (AI engineering architecture and user feedback), the monitoring and observability part."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, add_your_turns
from lessons import s13common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l86_results.json")))
OV = R["overhead_us"]; ST = R["steps_us"]; SL = R["slow"]; SM = R["sampling"]; V = R["versions"]
SEMC = "https://github.com/open-telemetry/semantic-conventions-genai/releases/tag/v0.1.0"; SDK = "https://pypi.org/project/opentelemetry-sdk/"
BASE = OV["no tracing"]["p50"]

S = []
S.append(dict(id="why", toc="Seeing inside", h2="Seeing inside a request", body=f'''
  <p>Lesson 85’s service answers in about a millisecond. One day a user says it was slow, or gave a strange answer. Which step was it? <a href="{G}observability">Observability</a> means the system records enough about each request that you can answer that afterwards, without having been watching. A flight recorder is the picture: it does not fly the plane, but after a bad landing it tells you what each system did and when.</p>
  <p>The main record is a trace. A trace is one request; inside it, each step is a <a href="{G}span">span</a>, with a start time, an end time, a parent (the step that called it) and a few named facts, its attributes. Spans nest like the calls in the code, so the trace draws as a set of bars, one under another.</p>
'''))

S.append(dict(id="names", toc="Standard names", h2="Names everyone agrees on", body=f'''
  <p>A trace is only useful if tools and people can read it, so the names matter. <a href="{G}opentelemetry">OpenTelemetry</a> is the open standard for traces, metrics and logs, and its <a href="{SEMC}">semantic conventions for generative AI</a> name the steps of model and agent systems. We pin version 0.1.0, the first release after they moved to their own repository; its status is still “Development”, so names can change. Our workflow’s spans:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>step</th><th>span name</th><th>key attributes</th></tr></thead><tbody>
   <tr><td>the whole request</td><td><code>invoke_workflow agentRAG</code></td><td><code>gen_ai.operation.name = invoke_workflow</code>, <code>gen_ai.agent.name = agentRAG</code></td></tr>
   <tr><td>unknown-word check, evidence check, support check</td><td><code>execute_tool unknown_words</code>, …</td><td><code>gen_ai.tool.name</code> (required), <code>gen_ai.tool.type = function</code></td></tr>
   <tr><td>the search</td><td><code>retrieval</code></td><td><code>gen_ai.retrieval.top_k = 5</code>, <code>gen_ai.data_source.id</code></td></tr>
   <tr><td>choosing sentences</td><td><code>extract_answer</code></td><td>our own <code>agentrag.*</code> attributes</td></tr>
  </tbody></table></div>
  <p>One choice is worth noticing. The conventions say <code>invoke_agent</code> when a model drives the control flow through tool calls, and <code>invoke_workflow</code> when the application decides the steps. Ours is a workflow: the program, not a model, decides what runs next. Choosing sentences is not a model call, so it gets a plain span with our own attribute names rather than borrowing a GenAI operation it is not. The conventions make the query text and the retrieved documents opt-in: not recorded unless you switch them on.</p>
'''))

STEPS = stepper_html("trsteps", "Worked example: one traced request",
    "“How well does a flashlight point at its target?” Press Play to watch its spans open and close.", "Step-through of a trace with nested spans", viewbox="0 0 420 300")
def orow(k, lab=None):
    v = OV[k]; extra = v["p50"] - BASE
    return f'<tr><td>{lab or k}</td><td class="num">{v["p50"]:,.0f}</td><td class="num">{v["p95"]:,.0f}</td><td class="num">{"+" if extra >= 0 else ""}{extra:,.0f}</td></tr>'
S.append(dict(id="cost", toc="What tracing costs", h2="What tracing costs", body=f'''
  <p>We traced the workflow two ways: a small tracer of about 40 lines that writes one JSON line per span (the notebook builds it), and the <a href="{SDK}">OpenTelemetry SDK</a> {V["opentelemetry-sdk"]} writing to a local file through a ten-line exporter, with no collector and no network. 90 questions, five times each, in microseconds a request:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>tracing</th><th>p50</th><th>p95</th><th>added at p50</th></tr></thead><tbody>
   {orow("no tracing")}{orow("small tracer, in memory")}{orow("small tracer, to a file")}{orow("OpenTelemetry SDK, simple processor, to a file", "OpenTelemetry SDK, writing each span at once")}{orow("OpenTelemetry SDK, batch processor, to a file", "OpenTelemetry SDK, writing spans in batches")}
  </tbody></table></div>
  {STEPS}
  <p>The SDK writing each span as it ends added {OV["OpenTelemetry SDK, simple processor, to a file"]["p50"] - BASE:,.0f} µs, over half of this very fast request; batching moved the writing to a background thread and cut it to {OV["OpenTelemetry SDK, batch processor, to a file"]["p50"] - BASE:,.0f} µs. With a real model, where one answer takes seconds, either is lost in the noise. A trace took {R["bytes_per_trace"]["small tracer"]:,} bytes with the small tracer and {R["bytes_per_trace"]["OpenTelemetry SDK"]:,} with the SDK, which also records the service’s resource details and span kinds: at 10,000 requests a day, about 35 MB a day for the SDK.</p>
  {quizbox("q1")}
'''))

def srow(k, lab):
    v = ST[k]; return f'<tr><td>{lab}</td><td class="num">{v["p50"]:,.1f}</td><td class="num">{v["p95"]:,.1f}</td><td class="num">{v["share"] * 100:.1f}%</td></tr>'
S.append(dict(id="slow", toc="Find the slow step", h2="Finding the slow step", body=f'''
  <p>With every request traced, the time of each step is a query over the spans. Three rounds of the 90 questions:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>step</th><th>p50 (µs)</th><th>p95 (µs)</th><th>share of step time</th></tr></thead><tbody>
   {srow("execute_tool unknown_words", "unknown-word check")}{srow("retrieval", "retrieval (BM25, 388 chunks)")}{srow("execute_tool evidence_check", "evidence check")}{srow("extract_answer", "choosing sentences")}{srow("execute_tool support_check", "support check")}
  </tbody></table></div>
  <p>The surprise is the first finding traces usually give: the search is not the slow part. Choosing sentences took {ST["extract_answer"]["share"] * 100:.0f}% of the time, because it splits five chunks into sentences and scores every one ({R["example"][4]["attributes"]["agentrag.sentences_scored"]} for the flashlight question). Without the trace you would have optimised the search first.</p>
  <p>Then we planted a fault: every tenth support check waits 20 ms. Only {ST["execute_tool support_check"]["n"]} of the 270 requests reach the support check, because refused questions stop earlier, so every tenth check made {SL["slow"]} slow requests, not 27. The median request stayed at {SL["p50_ms"]} ms, but the p95 jumped to {SL["p95_ms"]} ms. An average would hide this; a percentile shows it, and the trace shows where. In all {SL["slow"]} slow requests, the longest child span was the support check. That is how traces are used: sort by duration, open the slowest, read down the bars.</p>
'''))

def mrow(k):
    v = SM[k]; return f'<tr><td>{k}</td><td class="num">{v["traces"]}</td><td class="num">{v["slow_kept"]} of {R["slow_total"]}</td><td class="num">{v["spans"]:,}</td></tr>'
S.append(dict(id="sampling", toc="Keep the right traces", h2="Keeping the right traces", body=f'''
  <p>Busy systems cannot keep every trace, so they keep a sample. Which sample matters. With the fault planted, 270 requests:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>rule</th><th>traces kept</th><th>slow traces kept</th><th>spans stored</th></tr></thead><tbody>
   {mrow("keep all")}{mrow("keep 1 in 10 at random")}{mrow("1 in 10, plus every trace over 10 ms")}
  </tbody></table></div>
  <p>Deciding at random when a request starts (head sampling) kept one slow trace of {R["slow_total"]}: the ones you need are rare, so a random tenth mostly misses them. Deciding when the trace ends (<a href="{G}trace-sampling">tail sampling</a>), keeping every slow or failed one plus a random tenth, kept all {R["slow_total"]} for {SM["1 in 10, plus every trace over 10 ms"]["spans"]} spans instead of {SM["keep all"]["spans"]:,}. Tail sampling needs the whole trace in memory until it ends, which is easy in one process like ours.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="audit", toc="Traces and the audit log", h2="Traces are not the audit log", body='''
  <p>Lesson 80 built a tamper-evident audit log. It and the traces both record requests, but they answer different questions and follow different rules:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>traces</th><th>audit log</th></tr></thead><tbody>
   <tr><td>question</td><td>why was it slow or wrong?</td><td>who did what, and when?</td></tr>
   <tr><td>kept</td><td>a sample, for days</td><td>every action, for as long as the rules say</td></tr>
   <tr><td>content</td><td>timings and counts; text only if switched on</td><td>the user, the action and its result</td></tr>
   <tr><td>changes</td><td>can be dropped or rewritten</td><td>hash-chained and signed, so changes show</td></tr>
  </tbody></table></div>
  <p>Never sample the audit log, and never rely on traces as evidence. Link them instead: put the trace id in the audit entry, so an investigator can go from “who asked” to “what happened inside”.</p>
'''))

S.append(dict(id="lab", toc="Trace lab", h2="Try it: read a trace", body='''
  <p>Real spans from the experiment, drawn as bars. Pick a question, switch the planted fault on or off, and read which step took the time.</p>
  <div class="ctl"><label for="tq">Request</label><select id="tq"></select><label><input type="checkbox" id="tf"> planted slow support check</label></div>
  <svg id="tsvg" class="fig2" viewBox="0 0 640 230" role="img" aria-label="Trace bars for one request"></svg>
  <div class="res" id="tres" aria-live="polite"></div>
  <ol class="try">
   <li>Which step is longest in an answered request, and which is missing in a refused one?</li>
   <li>Switch on the fault. How would you find this request among 270 without looking at all of them?</li>
   <li>Why does a refused request have fewer spans, and why is that useful?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: traces on a board", body=f'''
  <ul>
   <li><b>Measured here (Intel Xeon 2.10 GHz, 4 cores).</b> The small tracer writing to a file added about {OV["small tracer, to a file"]["p50"] - BASE:,.0f} µs a request; the SDK with batching about {OV["OpenTelemetry SDK, batch processor, to a file"]["p50"] - BASE:,.0f} µs.</li>
   <li><b>Watch the disk, not the CPU.</b> At {R["bytes_per_trace"]["OpenTelemetry SDK"]:,} bytes a trace, a busy board fills an SD card over months. Rotate trace files daily, keep a week, and tail-sample.</li>
   <li><b>No collector needed.</b> A file exporter keeps everything on the machine; copy the files off by hand for analysis, the same way as the audit log.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: traces leak what they record", body='''
  <ul>
   <li><b>Content is opt-in for a reason.</b> Query text and retrieved passages can hold restricted information (Lesson 85). Leave them off, or record them only in a trace file with the same clearance as the documents.</li>
   <li><b>Never record secrets.</b> No passwords, tokens or keys in attributes; a trace file is read by more people than the service.</li>
   <li><b>Protect the files.</b> Trace files go in a directory only the service and its operators can read, and off-machine copies follow the rules for the data they may contain.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used", body='''
  <ul>
   <li><b>Every large web service</b> traces requests across its parts and keeps slow and failed ones.</li>
   <li><b>Agent frameworks</b> emit spans for each model call and tool call, so a long agent run can be read step by step.</li>
   <li><b>Aircraft and vehicles</b> keep flight and data recorders, the physical version of the same idea.</li>
  </ul>
  <p>The pattern to remember: a span for each step with standard names, percentiles not averages, keep the slow traces, and keep content out unless you need it.</p>
'''))

ROUTE = [("Traces", "Sections 1–3 · spans, standard names, what tracing costs", ["why", "names", "cost"]),
         ("Use them", "Sections 4–6 · finding the slow step, sampling, traces and the audit log", ["slow", "sampling", "audit"]),
         ("Try and secure it", "Sections 7–10, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why is our whole request named invoke_workflow and not invoke_agent?", ["The program decides the steps, not a model", "Because the conventions do not allow the word agent anywhere", "Because invoke_agent is only for remote services on another machine", "Because our search step has no tools that it can call"], 0, "invoke_agent is for a model driving the control flow through tool calls.",
   [None, "They use it.", "There is a separate client span for remote agents.", "It has three tool spans."]],
  ["What did batching change for the OpenTelemetry SDK?", ["It removed the spans from the trace files entirely", "It made the traces about twice as large on disk", "Writing moved to a background thread", "It made the search itself much faster"], 2, "Added time fell from about 690 to 259 µs a request.",
   ["The spans are all there.", "Size is the same.", None, "Search is unchanged."]],
 ],
 "q2": [
  ["Which step took most of the time?", ["The BM25 search over all 388 chunks", "The unknown-word check on the question", "Choosing sentences, scoring every one of them", "The support check at the very end of every request"], 2, "71.6% of step time; the search was 13.9%.",
   ["13.9%.", "0.9%.", None, "12.9%."]],
  ["Why did random 1-in-10 sampling keep only one slow trace?", ["Slow traces are rare, so a random tenth misses them", "Because the sampler was told to throw away all slow traces", "Because slow traces are much too big to store on the disk", "Because the fault was switched off during the sampling run"], 0, "Decide at the end of the trace to keep every slow one.",
   [None, "It was not.", "They are the same size.", "It was on."]],
 ],
 "final": [
  ["What is a span?", ["One step in a trace, with start, end, parent and attributes", "A whole day of logs from one machine", "The time between two deployments", "A type of search index"], 0, "Spans nest like calls in the code.",
   [None, "That is a log file.", "Not this.", "Not this."]],
  ["Which GenAI convention version does the lesson pin, and what is its status?", ["1.0, stable and final for every kind of system", "0.1.0, still marked Development", "2.5, deprecated and about to be removed", "None; the names are made up for the lesson"], 1, "Names can still change; pin the version you built against.",
   ["Not stable yet.", None, "No such version.", "They come from the published conventions."]],
  ["Why is choosing sentences a plain span and not a GenAI operation?", ["Because it takes far too long to be a GenAI operation", "Because plain spans are faster to record than GenAI ones", "It is not a model call, so no GenAI operation fits", "Because the conventions forbid any other names"], 2, "Use your own namespace, agentrag.*, for your own facts.",
   ["Time does not decide names.", "Same cost.", None, "They allow other spans."]],
  ["What does the planted fault teach about averages?", ["A rare slow step hides in the median but shows in the p95", "The average always shows every fault very clearly", "Faults never change any of the percentiles", "The median doubled"], 0, "p50 1.26 ms, p95 21.4 ms.",
   [None, "The median hid it.", "p95 jumped.", "It barely moved."]],
  ["How many bytes did one trace take with the SDK?", ["About 35 MB", "About 3,518", "About 350", "About 1,649"], 1, "About 35 MB a day at 10,000 requests.",
   ["That is a day at 10,000 requests.", None, "Ten times too few.", "That is the small tracer."]],
  ["Why keep query text out of traces by default?", ["It can hold restricted information, and traces are read widely", "Because query text makes each span much slower to write", "Because the conventions forbid text of any kind at all", "Because the search step never sees the query text"], 0, "The conventions make it opt-in.",
   [None, "Speed is not the reason.", "It is opt-in, not forbidden.", "It does."]],
  ["How should traces and the audit log be linked?", ["Replace the audit log with sampled traces", "Sample the audit log like the traces", "Put the trace id in the audit entry", "Never link them"], 2, "Go from who asked to what happened inside.",
   ["Never sample the audit log.", "Never sample it.", None, "Linking helps investigation."]],
  ["Which rule kept all 17 slow traces with 41 traces in all?", ["Keep 1 in 10 at random at the start of each request", "Keep only the fastest traces and drop the rest", "Keep nothing", "Keep 1 in 10 plus every trace over 10 ms"], 3, "Tail sampling decides at the end.",
   ["It kept 1.", "The opposite.", "Kept none.", None]],
 ],
}

STEPSJS = r'''
const TS=[['open','invoke_workflow agentRAG (root span)','acc',0,1264],['execute_tool unknown_words','8 µs · unknown = 0','ok',2,8],['retrieval','106 µs · top_k = 5','ok',12,106],
 ['execute_tool evidence_check','8 µs · evidence = 3.24','ok',120,8],['extract_answer','1,016 µs · 66 sentences scored','bad',130,1016],['execute_tool support_check','99 µs · supported = true','ok',1150,99],['close','root ends at 1,264 µs; 6 spans written','chk',0,1264]];
function drawTr(st){let h='';const W=380,x0=20,sc=W/1264;TS.slice(0,Math.max(0,st)).forEach((r,i)=>{const c=r[2]==='ok'?'var(--ok)':r[2]==='bad'?'var(--hot)':'var(--acc)';const y=14+i*40;
 h+=`<rect x="${x0+r[3]*sc}" y="${y}" width="${Math.max(3,r[4]*sc)}" height="16" rx="4" style="fill:color-mix(in srgb,${c} 45%,transparent);stroke:${c}"/><text x="${x0}" y="${y+31}" style="font:12px var(--f-body);fill:var(--ink)">${r[0]}: ${r[1]}</text>`});return h}
AM.stepper('trsteps',{steps:TS.map(x=>[x[0],x[1],'']),draw:drawTr});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const EX=@@EX@@;
const QN=@@QN@@;
$('tq').innerHTML=QN.map((q,i)=>`<option value="${i}">${q}</option>`).join('');
function go(){const e=EX[+$('tq').value],f=$('tf').checked;let sp=e.map(s=>Object.assign({},s));
 if(f){const s=sp.find(s=>s.name==='execute_tool support_check');if(s){s.us+=20000;sp[0].us+=20000}}
 const tot=sp[0].us;let t=0,h='';sp.forEach((s,i)=>{const x=i===0?0:t,w=s.us;if(i>0)t+=s.us;const sc=600/tot;
  const c=s.name.startsWith('extract')?'var(--hot)':s.name.startsWith('retrieval')?'var(--acc)':'var(--ok)';
  h+=`<rect x="${20+(i===0?0:x)*sc}" y="${10+i*34}" width="${Math.max(3,w*sc)}" height="14" rx="4" style="fill:color-mix(in srgb,${c} 45%,transparent);stroke:${c}"/><text x="20" y="${38+i*34}" style="font:12px var(--f-body);fill:var(--ink)">${s.name} · ${s.us.toLocaleString()} µs</text>`});
 $('tsvg').innerHTML=h;const kids=sp.slice(1);const top=kids.reduce((a,b)=>b.us>a.us?b:a,kids[0]);
 $('tres').innerHTML=`<div><span>Whole request</span><b class="num">${tot.toLocaleString()} µs</b></div><div><span>Spans</span><b class="num">${sp.length}</b></div><div><span>Longest step</span><b class="num">${top.name}</b></div><div><span>Outcome</span><b class="num">${e[0].refused}</b></div>`}
['tq','tf'].forEach(i=>$(i).oninput=go);go();
'''.replace("@@EX@@", json.dumps(R["lab"]["spans"])).replace("@@QN@@", json.dumps(R["lab"]["questions"]))

LESSON = dict(
    num=86, slug="86-observability", stage=13, stage_name="Build agentRAG end to end", concept="observ",
    title="Observability without a cloud", short="Observability without a cloud",
    lede="Record every request as a trace of named steps, kept on the machine, so you can find out afterwards why an answer was slow or wrong. You will name spans by the OpenTelemetry GenAI conventions, measure what tracing costs, find a planted slow step, and see which sampling rule keeps the traces you need.",
    minutes=45, needs="needs Lessons 80 and 85",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-86-observability.ipynb",
    nb_note="Everything but the last cell runs in the browser version; the OpenTelemetry cell installs the SDK in the browser lab, or needs it installed on Colab.",
    nb_intro="Now build a tracer, instrument the workflow with the standard names, find the slow step, compare sampling rules, and write the same spans with the OpenTelemetry SDK.",
    keyterms=[("observability", "observability"), ("span", "span"), ("opentelemetry", "OpenTelemetry"), ("trace-sampling", "tail sampling")],
    prev=("Lesson 85 · Backend, API, UI and authentication", "Serve it safely to more than one person.", "../85-backend-ui-auth/"),
    next=("Lesson 87 · agentRAG: the whole system", "Every part of the course, in one system, measured end to end.", "../87-agentrag/"),
    next_text="All the parts exist: search, cited answers, refusals, a scorecard, a service and traces. Lesson 87 puts them together with an agent loop and measures the whole system, as the course’s final project.",
    read=f'Chip Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 10, the monitoring and observability part; then the <a href="{SEMC}">OpenTelemetry GenAI semantic conventions v0.1.0</a>, the pages for agent spans, execute tool and retrieval.',
)

CHEAT = dict(
    lede="Spans and their standard names, what tracing costs, finding the slow step, and sampling, with what each measured. Prints on one sheet.",
    key_aria="a trace is a tree of spans; each span has a name, a parent, start and end times and attributes; tail sampling keeps slow and failed traces",
    key=[(None, "trace = tree of spans", "Span", "name, parent, start, end, attributes"), ("Names", "invoke_workflow, retrieval, execute_tool", "Keep", "slow + failed + a random tenth")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#observability">Observability</a>: record each request as <a href="../../../glossary/#span">spans</a> named by the <a href="../../../glossary/#opentelemetry">OpenTelemetry</a> GenAI conventions (v0.1.0, Development), read percentiles, and use <a href="../../../glossary/#trace-sampling">tail sampling</a> to keep the rare slow traces.</p>'),
     dict(h="Cost a request (µs, p50)", body=f'<table><tr><td>no tracing</td><td class="eq">{BASE:,.0f}</td></tr><tr><td>small tracer, file</td><td class="eq">{OV["small tracer, to a file"]["p50"]:,.0f}</td></tr><tr><td>SDK, each span</td><td class="eq">{OV["OpenTelemetry SDK, simple processor, to a file"]["p50"]:,.0f}</td></tr><tr><td>SDK, batched</td><td class="eq">{OV["OpenTelemetry SDK, batch processor, to a file"]["p50"]:,.0f}</td></tr></table>'),
     dict(h="Found by the traces", body=f'<table><tr><td>choosing sentences</td><td class="eq">71.6% of time</td></tr><tr><td>planted fault p50 / p95</td><td class="eq">{SL["p50_ms"]} / {SL["p95_ms"]} ms</td></tr><tr><td>random 1 in 10</td><td class="eq">1 of 17 slow kept</td></tr><tr><td>tail rule</td><td class="eq">17 of 17</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Query text and documents: opt-in only.</li><li>No secrets in attributes.</li><li>Never sample the audit log.</li><li>Pin the convention version.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>with tr.span("invoke_workflow agentRAG", **{"gen_ai.operation.name": "invoke_workflow"}):\n    with tr.span("retrieval", **{"gen_ai.operation.name": "retrieval", "gen_ai.retrieval.top_k": 5}):\n        idx, sc = search(q, 5)\n    with tr.span("execute_tool support_check", **{"gen_ai.tool.name": "support_check"}): ...</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python, so all of it runs in the browser lab; the last cell adds the OpenTelemetry SDK."
TRACER = open(os.path.join(HERE, "l86_tracer_ref.py"), encoding="utf-8").read()
PIPE = open(os.path.join(HERE, "l86_pipeline_ref.py"), encoding="utf-8").read()
REF = open(os.path.join(HERE, "l86_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C4 = '''import time, json, os
R = {}
QS = [q["question"] for q in Q] + [u["question"] for u in U]
''' + part("QS = [q[\"question\"] for q in Q] + [u[\"question\"] for u in U]\n", "# ---------- overhead") + '''
run_all(NoTracer(), 1)
base = run_all(NoTracer()); mem = run_all(Tracer()); filed = run_all(Tracer("t.jsonl"))
for name, xs in (("no tracing", base), ("small tracer, in memory", mem), ("small tracer, to a file", filed)):
    print(f"{name:<26} p50 {pct(xs, .5):>8,.0f} µs   p95 {pct(xs, .95):>8,.0f} µs")
print(open("t.jsonl").readline()[:400])'''
C5 = part("# ---------- per-step times from the traces\n", "R[\"refusals\"]") + '''
for k, v in R["steps_us"].items(): print(f"{k:<30} p50 {v['p50']:>8,.1f} µs  p95 {v['p95']:>8,.1f}  share {v['share'] * 100:5.1f}%")
''' + part("# ---------- a planted slow step: every 10th support check waits 20 ms; can the traces find it?\n", "# ---------- sampling") + "\nprint(R[\"slow\"])"
C6 = part("# ---------- sampling: which traces survive?\n", "# ---------- what a trace holds") + '''
for k, v in R["sampling"].items(): print(f"{k:<38} traces {v['traces']:>3}, slow kept {v['slow_kept']} of {R['slow_total']}, spans {v['spans']:,}")'''
C7 = '''import sys
try:
    import opentelemetry.sdk
except ImportError:
    if sys.platform == "emscripten":
        import piplite; await piplite.install(["opentelemetry-sdk==1.46.2"])
try:
''' + "\n".join("    " + l for l in part("from opentelemetry import trace as ot\n", "R[\"overhead_us\"]").replace("from opentelemetry import trace as ot\n", "").splitlines()) + '''
    import opentelemetry.sdk, importlib.metadata as md
    for name, xs in (("SDK, each span", simple), ("SDK, batched", batch)): print(f"{name:<16} p50 {pct(xs, .5):>8,.0f} µs   p95 {pct(xs, .95):>8,.0f} µs")
    print("opentelemetry-sdk", md.version("opentelemetry-sdk")); print(open("otel.jsonl").readline()[:500])
except ImportError:
    print("Install the SDK first (pip install opentelemetry-sdk==1.46.2 on Colab or your computer), then run this cell again.")'''
NOTEBOOK = [
 ("md", "## 1. The course corpus and the Stage 13 kit"),
 ("code", K.KIT),
 ("md", "## 2. A small tracer\n\nSpans with ids, parents, times and attributes, one JSON line each, and a rule for which traces to keep."),
 ("code", TRACER),
 ("md", "## 3. The workflow, with a span round each step\n\nNames from the OpenTelemetry GenAI semantic conventions v0.1.0: `invoke_workflow`, `retrieval`, `execute_tool`."),
 ("code", PIPE),
 ("md", "## 4. What tracing costs"),
 ("code", C4),
 ("md", "## 5. Finding the slow step, and a planted fault"),
 ("code", C5),
 ("md", "## 6. Which traces to keep"),
 ("code", C6),
 ("md", "## 7. The same spans with the OpenTelemetry SDK, written to a local file"),
 ("code", C7),
 ("md", "## Try changing this\n\n- Plant the fault in the retrieval span instead. Do the traces point at the right step?\n- Switch on the opt-in query text (`gen_ai.retrieval.query.text`) in the retrieval span. How much bigger is each trace, and who could now read the questions?\n- Make the tail rule keep traces over 5 ms. How many traces does it keep now, and is any of them interesting?"),
]
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l86_yt.py"))

F = "../lessons/86-observability/"
TERMS = [
 dict(id="observability", name="Observability", also="monitoring, telemetry", defn="Recording enough about each request (traces, metrics, logs) to find out afterwards why it was slow or wrong, without having watched it happen.",
      phys="Traces of 270 requests showed that choosing sentences, not the search, took 71.6% of the time.", first=(F + "#why", "Lesson 86 · 1 Seeing inside a request"), rel=["span", "opentelemetry"]),
 dict(id="span", name="Span", also="trace span", defn="One step of a request: a name, a start and end time, the span that called it and named facts (attributes). A trace is the tree of spans for one request.",
      phys="One answered question made 6 spans: the workflow, three tool checks, the retrieval and choosing sentences.", first=(F + "#why", "Lesson 86 · 1 Seeing inside a request"), rel=["observability", "agent-trace"]),
 dict(id="opentelemetry", name="OpenTelemetry", also="OTel, GenAI semantic conventions", defn="The open standard and tools for traces, metrics and logs; its semantic conventions fix the names, such as invoke_workflow, retrieval and execute_tool for AI systems.",
      phys="The SDK 1.46.2 writing each span at once added about 690 µs a request here; batching cut it to about 259.", first=(F + "#names", "Lesson 86 · 2 Names everyone agrees on"), rel=["span", "trace-sampling"]),
 dict(id="trace-sampling", name="Tail sampling", also="trace sampling, head sampling", defn="Deciding which traces to keep when they end, so every slow or failed one is kept, rather than at random when they start (head sampling).",
      phys="A random tenth kept 1 of 17 slow traces; keeping every trace over 10 ms plus a random tenth kept all 17.", first=(F + "#sampling", "Lesson 86 · 5 Keeping the right traces"), rel=["span", "observability"]),
]
