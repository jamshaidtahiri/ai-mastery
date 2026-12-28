"""Lesson 62 · The agent harness: budgets, compaction and skills.
Experiment (Intel Xeon 2.80 GHz, plain Python, l62_ref.py with s10_world_ref.py; results l62_results.json). A stuck stand-in (only repeat
slips, 0.10 a step, then repeats again with probability 0.9; told plainly that it is repeating, it breaks out with probability 0.7, a stated
assumption), all 38 tasks, 50 runs each: 12 steps 88.1% right, 1,564 words read on average, 42,198 at worst; 50 steps 97.0%, 4,423, 750,575;
50 steps and a 5,000-word budget 90.9%, 1,236, 4,999; 50 steps and "tell it" (an identical call gets an error, not the result again) 97.4%,
939, 5,281; 50 steps and stop at the third identical call 81.2%, 872, 2,866; 12 steps and tell it 97.3%, 939. An ordinary stand-in (all five
slips, not sticky): every rule gives 90.0 to 90.1% and 859 to 861 words. Compaction, 20 research tasks of three course questions (60 in all;
52 have their answer in the top three passages, about 562 words of passages a search): keep every result 52 right, 4,302 words read a task;
cut older results to each passage's lesson and first 30 words 21 right, 2,901; first 80 words 29, 3,347; drop older results but keep the
model's own short notes 52, 2,664. Skills: four skills of 74 to 112 words (348 in all, 35 for the one-line index); all in the prompt 88.9%
right, 1,988 words a task, 3.25 steps; loaded on demand 88.0%, 1,534, 4.31.
Reading: Huyen, AI Engineering (O'Reilly, 2025), chapter 6, RAG and Agents, the agents half; Infante, AI Agents and Applications
(Manning, 2026), chapter 14, Productionizing AI agents: Memory, guardrails, and beyond (titles checked)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox
from lessons import s10common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l62_results.json")))
def pc(v): return f"{v * 100:.1f}%"
SP = R["stops"]; OR = R["ordinary"]; CP = R["compaction"]; SK = R["skills"]; SW = R["skills_words"]

S = []
S.append(dict(id="why", toc="The harness", h2="The program around the model", body=f'''
  <p>Lesson 60’s loop and Lesson 61’s gate are the start of a <a href="{G}agent-harness">harness</a>: the program that wraps the model and decides everything the model does not. When a run stops, what the model gets to read at each step, which instructions it sees. The model is the same in every row of this lesson’s tables; only the harness changes, and the results move from 81% to 97% right and from 872 to 4,423 words read a task.</p>
  <p>Think of a flight controller with an autopilot. The autopilot flies, but the flight controller sets the geofence, the battery reserve that forces a landing, and what the autopilot is allowed to see and change. A harness does that for a model.</p>
  <p>Three parts are built and measured here: rules that stop a run, <a href="{G}compaction">compaction</a> that keeps a long conversation short, and <a href="{G}skill">skills</a> that load instructions only when a task needs them.</p>
'''))

def srow(name):
    v = SP[name]; return f'<tr><td>{name}</td><td class="num">{pc(v["ok"])}</td><td class="num">{v["read"]:,}</td><td class="num">{v["p95"]:,}</td><td class="num">{v["read_max"]:,}</td></tr>'
S.append(dict(id="stops", toc="Stop rules", h2="Rules that stop a run", body=f'''
  <p>Lesson 60 gave the stand-in a habit: once it repeats a call, it repeats again with probability 0.9. A step budget alone was a poor trade there. 12 steps lost answers, 50 steps let one run read three quarters of a million words. Here are five harnesses around the same stuck model, all 38 tasks, 50 runs each:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>stop rules</th><th>right</th><th>words read, average</th><th>95% of runs read at most</th><th>worst run</th></tr></thead><tbody>
   {"".join(srow(n) for n in ["12 steps", "50 steps", "50 steps + 5,000 words", "50 steps + stop at 3rd repeat", "50 steps + tell it"])}
  </tbody></table></div>
  <ul>
   <li><b>A word budget caps the worst case exactly.</b> No run read more than 5,000 words, but {pc(SP["50 steps + 5,000 words"]["why"]["words"])} of runs were cut off before they answered, so fewer were right than with 50 steps alone.</li>
   <li><b>Stopping at the third identical call is cheap and blunt.</b> It ended {pc(SP["50 steps + stop at 3rd repeat"]["why"]["repeat"])} of runs that might have recovered.</li>
   <li><b>Telling the model works best here.</b> When a call is identical to an earlier one, the harness does not run it again. It replies “You already made this exact call; its result is above. Do something different.” With that rule {pc(SP["50 steps + tell it"]["ok"])} were right at {SP["50 steps + tell it"]["read"]:,} words on average. The gain rests on one stated assumption: told plainly, the stand-in breaks out of its loop 70% of the time. Measure it on your own model before relying on it.</li>
  </ul>
  <p>Do the rules cost anything when the model is not stuck? On an ordinary stand-in (all five slips, nothing sticky) every row gave {pc(OR["12 steps"]["ok"])} to {pc(OR["50 steps + tell it"]["ok"])} right and about {OR["12 steps"]["read"]} words. Good stop rules are free when nothing goes wrong, which is why every harness should have all of them: a step budget, a word budget as the hard ceiling, and repeat detection.</p>
  <p>A <b>time budget</b> belongs on the list too. It is the same idea in seconds, for the whole run and for each tool call (Lesson 61’s 3-second limit). With a stand-in that answers in microseconds there is nothing to measure here. With a real model on a small board it is often the limit you hit first.</p>
  {quizbox("q1")}
'''))

STEPS = stepper_html("hcsteps", "Worked example: compacting with notes",
    "A research task with three course questions. Press Play to watch the conversation grow with each search and shrink when older results are replaced by the model’s own notes.",
    "Step-through of a conversation being compacted", viewbox="0 0 420 300")
def crow(k, label):
    v = CP[k]; return f'<tr><td>{label}</td><td class="num">{v["right"]} of {v["of"]}</td><td class="num">{v["read"]:,}</td></tr>'
S.append(dict(id="compaction", toc="Compaction", h2="Keep the conversation short without losing what matters", body=f'''
  <p>Each step re-reads the whole conversation (Lesson 60), and search results are long: three passages come to about {R["passage_words"]} words. We made 20 research tasks of three course questions each. The model searches each question in turn, then gives all three answers, and the harness compacts the conversation after every search, keeping the newest result whole. Compacting that often makes the effect easy to measure; section 6 explains why a real harness waits until the conversation passes a size. {R["findable"]} of the 60 questions have their answer somewhere in the top three passages, so 52 is the most any rule can reach:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what happens to older results</th><th>right answers</th><th>words read a task</th></tr></thead><tbody>
   {crow("full", "kept whole")}{crow("summary-80", "cut to each passage’s lesson and first 80 words")}{crow("summary-30", "cut to each passage’s lesson and first 30 words")}{crow("notes", "removed; the model’s own short notes kept")}
  </tbody></table></div>
  <p>Cutting results to their first words saved words and lost answers, many of them. The summary does not know the question, and the answer is usually further into the passage. Keeping the model’s notes saved more words and lost nothing, because each note was written while the whole result was still in view, by the one reader who knew what mattered: “q1: cosine similarity”.</p>
  {STEPS}
  <p>So the rule is: compact what has already been used, and keep what was learned from it. Three things are never compacted: the instructions, the user’s task in their own words, and anything still pending, such as a question waiting for an answer. Real harnesses compact when the conversation passes a size, not at every step as this experiment did, because each compaction changes the start of the conversation and so throws away the model’s cache of it (edge corner).</p>
'''))

S.append(dict(id="skills", toc="Skills", h2="Instructions loaded only when needed", body=f'''
  <p>Instructions grow. Our workshop has four sets: how to read the logs, the maintenance arithmetic, how to answer from the course notes, and how to change settings safely. They come to {SW["full"]} words, {SW["each"]["settings"]} to {SW["each"]["fleet-logs"]} each. Put all of them in the prompt and every step of every task re-reads all of them.</p>
  <p>A <b>skill</b> is one set of instructions with a one-line description. The prompt carries only the list of descriptions ({SW["index"]} words for all four), and a <code>load_skill</code> tool brings in the full text when a task needs it. That costs one step. Over all 38 tasks, 50 runs each, with the ordinary stand-in:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>instructions</th><th>right</th><th>words read a task</th><th>steps a task</th></tr></thead><tbody>
   {"".join(f'<tr><td>{k}</td><td class="num">{pc(v["ok"])}</td><td class="num">{v["read"]:,}</td><td class="num">{v["steps"]}</td></tr>' for k, v in SK.items())}
  </tbody></table></div>
  <p>Loading on demand read {round(100 * (1 - SK["loaded on demand"]["read"] / SK["all in the prompt"]["read"]))}% fewer words and cost one more step, which with a 10% slip rate costs about a point of accuracy. The trade gets better as the number of skills grows: twenty skills in the prompt would be thousands of words a step. It gets worse if the model picks the wrong skill. Our stand-in always picks the right one, so test that on your own model.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Harness lab", h2="Try it: stop rules", body='''
  <p>The stuck stand-in on the 26 workshop tasks that need no search, 50 runs each. Choose the stop rules and see what each costs and catches.</p>
  <div class="ctl"><label for="hbud">Step budget</label><input type="number" id="hbud" min="1" max="80" value="50" style="width:4em">
   <label for="hwords">Word budget</label><input type="number" id="hwords" min="0" max="100000" step="500" value="0" style="width:6em">
   <label for="hrep">Repeats</label><select id="hrep"><option value="none">ignore</option><option value="tell">tell the model</option><option value="stop">stop at the 3rd</option></select>
   <label for="hlis">Listens when told</label><input type="range" id="hlis" min="0" max="1" step="0.05" value="0.7"><b id="hlisv" class="num">0.70</b>
   <button id="hgo" class="pri">Run</button></div>
  <div class="res" id="hres" aria-live="polite"></div>
  <ol class="try">
   <li>Set “Listens when told” to 0. Is telling the model still better than stopping it?</li>
   <li>Find the smallest word budget that keeps 95% right with repeats ignored.</li>
   <li>With repeats told, does the step budget matter any more?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: words are seconds", body=f'''
  <ul>
   <li><b>Words read is the cost.</b> On a small board the model reads its prompt at a fixed rate, so every row of these tables is also a time. Telling a stuck model it is repeating cut the average from {SP["50 steps"]["read"]:,} to {SP["50 steps + tell it"]["read"]:,} words, and the worst run from {SP["50 steps"]["read_max"]:,} to {SP["50 steps + tell it"]["read_max"]:,}.</li>
   <li><b>Compaction and the cache pull against each other.</b> A model runner with a prompt cache (llama.cpp has one) skips the part of the conversation it has already processed, as long as that part has not changed. Compacting changes it, so the next step processes everything after the change again. Compact rarely and in large steps, such as when the conversation passes half of the context window, not after every result.</li>
   <li><b>Put fixed text first.</b> Instructions and the skill index never change during a run. Keep them at the very start so the cache always covers them, and put what changes at the end.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: limits, pins and trusted skills", body='''
  <ul>
   <li><b>Budgets are a defence.</b> A planted passage can try to make an agent spin, calling tools or a paid service until someone notices. A word budget is the hard ceiling that no text can talk its way past.</li>
   <li><b>Pin what must not be compacted.</b> If compaction can remove the instructions, a long enough conversation removes the safety rules with them. Keep the instructions and the user’s task outside anything compaction touches.</li>
   <li><b>Skills are code you load.</b> A skill’s text becomes instructions with the same authority as your prompt. Load skills only from your own folder, keep them under version control, and in an air-gapped system check each skill file’s hash (Lesson 37’s supply-chain check) before it can be loaded. Never let a tool result name a skill to load.</li>
   <li><b>Notes can carry an attack forward.</b> A note copied from a poisoned passage survives compaction, while the passage that would have shown where it came from does not. Record in each note which result it came from, so the trace can still show the source.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where harnesses matter", body='''
  <ul>
   <li><b>Coding agents</b> run for hundreds of steps. Without compaction their conversation would outgrow any context window within an hour of work.</li>
   <li><b>Assistants with many abilities</b> keep a short list of skills in the prompt and load the full instructions when one is needed.</li>
   <li><b>Unattended agents</b>, such as a nightly maintenance report, need a word budget and a time budget, because nobody is there to press stop.</li>
  </ul>
  <p>The same model can look careless or careful depending on its harness. When you compare agents, compare harnesses too.</p>
'''))

ROUTE = [("Stop", "Sections 1–2 · the harness, stop rules", ["why", "stops"]),
         ("Shrink", "Sections 3–4 · compaction, skills", ["compaction", "skills"]),
         ("Try and secure it", "Sections 5–8, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Which rule capped the worst run exactly?", ["Stopping the run at the third identical call", "A 5,000-word budget", "A 50-step budget", "Telling the model"], 1, "No run could read more than the budget.",
   ["The worst run there read 2,866, but that cap is not exact.", None, "One run read 750,575.", "Its worst run read 5,281."]],
  ["Did the stop rules cost an ordinary model anything?", ["Yes: each rule took about ten points of accuracy off an ordinary model", "No: about 90% right and 860 words with every rule", "Only the word budget did", "They made it better"], 1, "Good stop rules are free when nothing is stuck.",
   ["The numbers barely moved.", None, "Same 90.1%.", "Not measurably."]],
 ],
 "q2": [
  ["Why did keeping the model’s notes lose no answers?", ["The notes copied each passage in full, word for word, into the conversation", "Each note was written while the whole result was in view", "The questions were easy", "Search improved"], 1, "The one reader who knew the question wrote the note.",
   ["Notes are a few words.", None, "Summaries lost many on the same questions.", "Search was the same."]],
  ["What does loading skills on demand cost?", ["Nothing at all, because the full instructions are never needed by any task", "One more step a task", "More words read", "Accuracy halves"], 1, "One load step, and the model must pick the right skill.",
   ["Tasks need their skill.", None, "Fewer words: 1,534 against 1,988.", "About one point."]],
 ],
 "final": [
  ["What is an agent harness?", ["The language model itself, together with all of the weights that it was trained to use", "The program around the model: stop rules, what it reads, which instructions", "A tool", "A dataset"], 1, "Same model, different harness: 81% to 97% right.",
   ["The model is inside it.", None, "Tools are one part.", "No."]],
  ["Why is a step budget alone a poor trade with a stuck model?", ["Because a step budget makes every single run take much longer than needed", "Small budgets lose answers; large ones allow huge runs", "It never ends a run", "It is hard to code"], 1, "12 steps: 88%; 50 steps: one run read 750,575 words.",
   ["Most runs end early.", None, "It always ends a run.", "One line."]],
  ["What does the “tell it” rule do with an identical call?", ["It runs the call again and sends the same result back to the model", "Returns an error saying so instead of running it again", "Ends the run", "Deletes the conversation"], 1, "97.4% right at 939 words, if the model listens.",
   ["That feeds the loop.", None, "That is the stop rule.", "No."]],
  ["Why did cutting results to their first 30 words lose answers?", ["Because 30 words is too few for the model to read any result at all", "The cut did not know the question, and answers sit further in", "Search changed", "The notes were wrong"], 1, "21 of 60 kept against 52.",
   ["It can read them.", None, "Same search.", "No notes in that rule."]],
  ["What must compaction never remove?", ["The oldest tool results, because the model may want to read them again later", "The instructions, the user’s task and anything pending", "The newest result", "The model’s notes only"], 1, "Otherwise a long conversation can remove the safety rules.",
   ["Those are the first to go.", None, "Also kept, but not the full list.", "Not only."]],
  ["Why compact rarely and in large steps on a small board?", ["Because compaction itself needs a lot of arithmetic on every single step", "Each compaction changes the start, so the cache must be rebuilt", "It saves battery directly", "To keep the notes"], 1, "Unchanged text at the start stays cached.",
   ["It is cheap to do.", None, "Only through fewer words.", "Notes are kept anyway."]],
  ["Four skills come to 348 words; their index is 35. Why load on demand?", ["Because the model cannot read more than three hundred words of instructions", "Every step re-reads the prompt: 1,534 words a task against 1,988", "It is more accurate", "It is required"], 1, "The gain grows with the number of skills.",
   ["It can.", None, "About one point less.", "A choice."]],
  ["Where should skills be loaded from in a secure system?", ["From wherever a search result or tool output says the right skill can be found", "Only your own folder, version-controlled, with each file’s hash checked", "Any website", "The model’s memory"], 1, "A skill has the authority of your prompt.",
   ["That lets an attacker choose.", None, "No.", "No."]],
 ],
}

STEPSJS = r'''
const HS=[['Start','Instructions (pinned) and the task: three course questions.',[['instructions + task',220,'pin']]],
 ['Search q1','The first result comes back whole: about 560 words.',[['instructions + task',220,'pin'],['result 1',560,'res']]],
 ['Search q2, note q1','The model notes “q1: cosine similarity” while result 1 is in view; result 1 is then removed.',[['instructions + task',220,'pin'],['note q1',4,'note'],['result 2',560,'res']]],
 ['Search q3, note q2','Same again: one note kept, one result removed.',[['instructions + task',220,'pin'],['note q1',4,'note'],['note q2',4,'note'],['result 3',560,'res']]],
 ['Answer','The model answers all three from its notes and the newest result. Nothing it needed was lost.',[['instructions + task',220,'pin'],['note q1',4,'note'],['note q2',4,'note'],['note q3',4,'note']]]];
function drawH(st){const s=HS[Math.max(0,Math.min(st,HS.length-1))][2];let y=14,h='';
 for(const[l,w,k]of s){const hh=Math.max(14,w/4);const c=k==='pin'?'var(--acc)':k==='note'?'var(--ok)':'var(--hot)';
  h+=`<rect x="40" y="${y}" width="340" height="${hh}" rx="6" style="fill:color-mix(in srgb,${c} 20%,transparent);stroke:${c}"/><text x="52" y="${y+Math.min(hh,24)-5}" style="font:12.5px var(--f-body);fill:var(--ink)">${l} · ${w} words</text>`;y+=hh+6}
 return h}
AM.stepper('hcsteps',{steps:HS.map(x=>[x[0],x[1],'']),draw:drawH});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const FLEET={d1:{hours:212.5,cycles:148,motor_temp:61},d2:{hours:388.0,cycles:271,motor_temp:74},d3:{hours:97.0,cycles:63,motor_temp:58},d4:{hours:301.5,cycles:226,motor_temp:69},d5:{hours:455.0,cycles:294,motor_temp:77},d6:{hours:19.5,cycles:12,motor_temp:55}};
const DS=Object.keys(FLEET);
function mk(){const T=[];const F=["hours","cycles","motor_temp"];
 DS.forEach((d,i)=>{const f=F[i%3];T.push({text:`What is the ${f} of drone ${d}?`,plan:[["log",{drone:d,field:f}]],ans:o=>o[0],truth:FLEET[d][f]})});
 DS.forEach(d=>T.push({text:`Cycles left on ${d}?`,plan:[["log",{drone:d,field:"cycles"}],["calc",o=>({expression:`300 - ${o[0]}`})]],ans:o=>o[1],truth:300-FLEET[d].cycles}));
 [["d1","d2"],["d3","d4"],["d5","d6"],["d2","d4"],["d1","d5"],["d3","d6"]].forEach(([a,b])=>T.push({text:`More hours, ${a} or ${b}?`,plan:[["log",{drone:a,field:"hours"}],["log",{drone:b,field:"hours"}]],ans:o=>o[0]>o[1]?a:b,truth:FLEET[a].hours>FLEET[b].hours?a:b}));
 [2,3,4,6].forEach(k=>[0,2].forEach(st=>{const g=[...Array(k)].map((_,i)=>DS[(st+i)%6]);T.push({text:`Total hours of ${g.join(', ')}?`,plan:g.map(d=>["log",{drone:d,field:"hours"}]).concat([["calc",o=>({expression:o.slice(0,k).join(' + ')})]]),ans:o=>o[k],truth:+g.reduce((a,d)=>a+FLEET[d].hours,0).toFixed(6)})}));return T}
const TASKS=mk(),W=x=>String(x).split(/\s+/).filter(Boolean).length;
const TOOLS={log:a=>FLEET[a.drone][a.field],calc:a=>+Function('return ('+a.expression+')')().toFixed(6)};
function Stuck(listen){let t,k,obs,lastOk,lastCall,looping;const r=Math.random;
 return{start(x){t=x;k=0;obs=[];lastOk=null;lastCall=null;looping=false},
 step(res,err){if(err&&err.startsWith('You already')&&r()<listen)looping=false;
  if(res!==null&&lastOk){obs.push(res);k++}
  if(looping&&r()<.9){lastOk=false;return lastCall}looping=false;
  let sp=.1;if(err!==null)sp=.1;
  if(r()<sp&&lastCall){lastOk=false;looping=true;return lastCall}
  lastOk=true;if(k<t.plan.length){let[n,a]=t.plan[k];a=typeof a==='function'?a(obs):{...a};lastCall=JSON.stringify({tool:n,args:a});return lastCall}
  return JSON.stringify({answer:t.ans(obs)})}}}
function same(t,g){return typeof t==='number'?Math.abs(+g-t)<1e-6:String(g)===String(t)}
function run(task,m,steps,words,rep){m.start(task);let ctx=180+W(task.text),read=0,res=null,err=null;const seen={};
 for(let s=1;s<=steps;s++){if(words&&read+ctx>words)return{ok:false,read,why:'words'};
  read+=ctx;const out=m.step(res,err);ctx+=W(out);res=err=null;const msg=JSON.parse(out);
  if('answer' in msg)return{ok:same(task.truth,msg.answer),read,why:'answer'};
  seen[out]=(seen[out]||0)+1;
  if(rep==='stop'&&seen[out]>=3)return{ok:false,read,why:'repeat'};
  if(rep==='tell'&&seen[out]>=2){err='You already made this exact call; its result is above. Do something different.';ctx+=W(err);continue}
  res=TOOLS[msg.tool](msg.args);ctx+=W(JSON.stringify(res))}
 return{ok:false,read,why:'budget'}}
function go(){const b=+$('hbud').value,w=+$('hwords').value,rep=$('hrep').value,l=+$('hlis').value;$('hlisv').textContent=l.toFixed(2);
 const m=Stuck(l);let ok=0,n=0,rd=[],why={};for(const t of TASKS)for(let i=0;i<50;i++){const r=run(t,m,b,w,rep);n++;ok+=r.ok;rd.push(r.read);why[r.why]=(why[r.why]||0)+1}
 rd.sort((a,b)=>a-b);const avg=rd.reduce((a,b)=>a+b,0)/n;
 $('hres').innerHTML=`<div><span>Right</span><b class="num">${(100*ok/n).toFixed(1)}%</b></div><div><span>Words read, average</span><b class="num">${Math.round(avg).toLocaleString()}</b></div><div><span>Worst run</span><b class="num">${rd[n-1].toLocaleString()}</b></div><div><span>Stopped by budget / words / repeat</span><b class="num">${((why.budget||0)*100/n).toFixed(1)}% / ${((why.words||0)*100/n).toFixed(1)}% / ${((why.repeat||0)*100/n).toFixed(1)}%</b></div>`}
['hbud','hwords','hrep','hlis'].forEach(i=>$(i).oninput=go);$('hgo').onclick=go;go();
'''

LESSON = dict(
    num=62, slug="62-agent-harness", stage=10, stage_name="Single agents: loops, tools and memory", concept="harness",
    title="The agent harness: budgets, compaction and skills", short="The agent harness",
    lede="The same model can look careless or careful depending on the program around it. You will build that program’s three main parts, stop rules, compaction and skills loaded on demand, and measure each against a model that gets stuck and tasks that read long passages.",
    minutes=50, needs="needs Lessons 60 and 61",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-62-agent-harness.ipynb",
    nb_note="The whole notebook runs in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute.",
    nb_intro="Now build the harness: stop rules against a stuck model, the same rules on an ordinary one, four ways to compact a research conversation, and skills loaded on demand.",
    keyterms=[("agent-harness", "agent harness"), ("step-budget", "step budget"), ("compaction", "compaction"), ("skill", "skill"), ("kv-cache", "KV cache")],
    prev=("Lesson 61 · Tool use: schemas, validation, sandboxing", "A gate in front of every tool.", "../61-tool-use/"),
    next=("Lesson 63 · Agent memory", "What an agent keeps between runs.", "../63-memory/"),
    next_text="Compaction keeps one run short. Lesson 63 is about what lasts beyond a run: memories stored as text and found again by search, which to keep, which to trust, and how a planted memory can mislead every future run.",
    read='Huyen, <i>AI Engineering</i> (O’Reilly, 2025), chapter 6, RAG and Agents, the agents half; then Infante, <i>AI Agents and Applications</i> (Manning, 2026), chapter 14, Productionizing AI agents: Memory, guardrails, and beyond.',
)

CHEAT = dict(
    lede="Stop rules, compaction and skills, with what each measured. Prints on one sheet.",
    key_aria="the harness stops a run by steps, words or repeats, compacts used results into notes, and loads skills only when needed",
    key=[(None, "steps + words + repeats", "Stop rules", "all three, always"), ("Compaction", "keep notes, drop used results", "Rule", "pin instructions and task")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>The <a href="../../../glossary/#agent-harness">harness</a> is the program around the model. It decides when a run stops, what is re-read (<a href="../../../glossary/#compaction">compaction</a>) and which instructions are loaded (<a href="../../../glossary/#skill">skills</a>).</p>'),
     dict(h="Stuck model, 38 tasks", body='<table><tr><td>50 steps</td><td class="eq">97.0%, 4,423 words</td></tr><tr><td>+ 5,000 words</td><td class="eq">90.9%, worst 4,999</td></tr><tr><td>+ stop at 3rd repeat</td><td class="eq">81.2%, 872</td></tr><tr><td>+ tell it</td><td class="eq">97.4%, 939</td></tr></table>'),
     dict(h="Compaction, 60 questions", body='<table><tr><td>keep all</td><td class="eq">52, 4,302 words</td></tr><tr><td>first 30 words</td><td class="eq">21, 2,901</td></tr><tr><td>notes</td><td class="eq">52, 2,664</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Pin instructions and task.</li><li>Compact rarely: it resets the cache.</li><li>Skills only from your own folder.</li><li>Test that your model listens.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>if read + ctx > max_words: stop("words")\nif out in seen: error = "You already made this exact call; its result is above. Do something different."\nfor old in results[:-1]: old.text = "(removed)"          # the model\'s own notes stay</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python and NumPy, so all of it runs in the browser lab.")
REF = open(os.path.join(HERE, "l62_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
HARNESS = part("# ---------- 1. one harness loop with every stop rule\n", "R[\"stops\"] = {}")
COMPACT = part("# ---------- 2. compaction: research tasks of three course questions each\n", "R[\"compaction\"] = {}")
SKILLDEF = part("# ---------- 3. skills: instructions loaded only when a task needs them\n", "R[\"skills_words\"]")
SKILLFN = part("R[\"skills_words\"] = dict(index=INDEX_WORDS, full=FULL_WORDS, each={n: W(b) for n, (_, b) in SKILLS.items()})\n", "R[\"skills\"] = {}")
C2 = "def W(x): return len(str(x).split())\n" + HARNESS + '''
for name, kw in RULES:
    m = Listener(p_slip=0.10, slips=STUCK, sticky=0.9, seed=62); rs = [harness(t, m, **kw) for t in T for _ in range(50)]
    reads = sorted(r["read"] for r in rs)
    print(f"{name:<32} right {np.mean([r['ok'] for r in rs]):.3f}   words read {np.mean(reads):>6,.0f} on average, {reads[int(0.95 * len(reads))]:>6,} for 95% of runs, {reads[-1]:>7,} at worst")'''
C3 = '''for name, kw in RULES:
    m = Listener(p_slip=0.10, seed=63); rs = [harness(t, m, **kw) for t in T for _ in range(50)]
    print(f"{name:<32} right {np.mean([r['ok'] for r in rs]):.3f}   words read {np.mean([r['read'] for r in rs]):,.0f}")'''
C4 = COMPACT + '''
print(R_FINDABLE := sum(find(q, tool_search(q["question"])) == q["answer"] for q in Q), "of 60 answers are in the top three passages")
for policy, n in (("full", 0), ("summary", 30), ("summary", 80), ("notes", 0)):
    rs = [research(g, policy, n) for g in GROUPS]
    print(f"{policy + (f' {n} words' if n else ''):<16} right {sum(r[0] for r in rs)} of 60, words read {np.mean([r[1] for r in rs]):,.0f} a task")'''
C5 = SKILLDEF + "\n" + SKILLFN.replace("world.run", "run") + '''
print("index", INDEX_WORDS, "words; all four in full", FULL_WORDS, "words")
for mode in ("all in the prompt", "loaded on demand"):
    m = StandIn(p_slip=0.10, seed=64); rs = []
    for t in T:
        for _ in range(50):
            rs.append(run(t, m, prompt_words=180 + FULL_WORDS) if mode == "all in the prompt" else run(with_skill(t), m, prompt_words=180 + INDEX_WORDS))
    print(f"{mode:<18} right {np.mean([r['ok'] for r in rs]):.3f}, words read {np.mean([r['read'] for r in rs]):,.0f} a task, {np.mean([r['steps'] for r in rs]):.2f} steps")
del TOOLS["load_skill"], SCHEMAS["load_skill"]'''

NOTEBOOK = [
 ("md", "## 1. The workshop from Lesson 60"),
 ("code", K.KIT),
 ("md", "## 2. One harness, five sets of stop rules, a model that gets stuck"),
 ("code", C2),
 ("md", "## 3. The same rules on an ordinary model"),
 ("code", C3),
 ("md", "## 4. Compaction on research tasks of three questions"),
 ("code", C4),
 ("md", "## 5. Skills loaded on demand"),
 ("code", C5),
 ("md", "## Try changing this\n\n- Set `p_listen` to 0.3 in `Listener`. Is “tell it” still the best rule?\n- Make the summary keep the 30 words around the question's key term instead of the first 30. How many answers come back?\n- Add eight more skills of 100 words each to `SKILLS`. How do the two rows of section 5 change?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l62_yt.py"))

F = "../lessons/62-agent-harness/"
TERMS = [
 dict(id="agent-harness", name="Agent harness", also="scaffold, agent runtime", defn="The program around an agent's model that decides what the model does not: when a run stops, what it reads at each step, which instructions and tools it has, and which calls need approval.",
      phys="The same stuck stand-in was 81% to 97% right, at 872 to 4,423 words read a task, depending only on its harness.", first=(F + "#why", "Lesson 62 · 1 The program around the model"), rel=["agent-loop", "step-budget", "compaction"]),
 dict(id="compaction", name="Compaction", also="context compression, summarising history", defn="Shortening an agent's conversation during a run by removing or summarising what has already been used, while keeping the instructions, the task and what was learned.",
      phys="Keeping the model's short notes and dropping used search results cut words read from 4,302 to 2,664 a task with no answers lost; cutting results to 30 words lost 31 of 52.", first=(F + "#compaction", "Lesson 62 · 3 Keep the conversation short"), rel=["agent-harness", "kv-cache"]),
 dict(id="skill", name="Skill", also="loadable instructions", defn="A named set of instructions with a one-line description; the agent's prompt lists only the descriptions, and the full text is loaded by a tool call when a task needs it.",
      phys="Four skills are 348 words in full but 35 as a list; loading on demand read 1,534 words a task against 1,988.", first=(F + "#skills", "Lesson 62 · 4 Instructions loaded only when needed"), rel=["agent-harness"]),
]
