"""Lesson 12 · Bayesian networks. Every number recomputed in the notebook.
Network: low battery B and radio interference I cause a video feed drop F; low battery also sets off the motor alarm M.
P(B) = 0.1, P(I) = 0.2, P(F | B, I) = 0.95, 0.7, 0.6, 0.05, P(M | B) = 0.9, P(M | not B) = 0.05."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="causes", toc="Many causes", h2="When one effect has several possible causes", body=f'''
  <p>Mid-flight, the drone’s video feed drops out. Was it the battery running low, or radio interference from a nearby tower? Lesson 5’s Bayes’ rule turned one question around. Real problems have several causes and several symptoms tangled together, and you want to reason about all of them at once.</p>
  <p>The brute-force way is one big table with a probability for every combination. With 4 yes-or-no variables that is 2⁴ = 16 rows; with 30 it is over a billion. Nobody can fill that in, and no dataset is big enough to estimate it. We need structure.</p>'''))

S.append(dict(id="graph", toc="The graph", h2="Draw the causes: a Bayesian network", body=f'''
  <p>A <a href="{G}bayesian-network">Bayesian network</a> draws each variable as a node and an arrow from each direct cause to its effect. Our drone has four:</p>
  <div class="ex">
   <div><h3>B · low battery</h3><p>Happens on 10% of flights: P(B) = 0.1.</p></div>
   <div><h3>I · radio interference</h3><p>Near towers on 20% of flights: P(I) = 0.2.</p></div>
   <div><h3>F · feed drops (B → F ← I)</h3><p>Both causes: 0.95 · battery only: 0.7 · interference only: 0.6 · neither: 0.05.</p></div>
   <div><h3>M · motor alarm (B → M)</h3><p>The flight controller warns when the battery sags: 0.9 if B, 0.05 if not.</p></div>
  </div>
  <svg class="fig2" viewBox="0 0 440 170" role="img" aria-label="Network: battery and interference point to feed drop; battery also points to motor alarm" style="max-width:520px">
   <defs><marker id="bnA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" style="fill:var(--ink)"/></marker></defs>
   <g style="font:600 14px var(--f-body)"><circle cx="110" cy="40" r="26" style="fill:var(--bg2);stroke:var(--ink)"/><text x="110" y="45" text-anchor="middle" style="fill:var(--ink)">B</text>
   <circle cx="330" cy="40" r="26" style="fill:var(--bg2);stroke:var(--ink)"/><text x="330" y="45" text-anchor="middle" style="fill:var(--ink)">I</text>
   <circle cx="220" cy="130" r="26" style="fill:var(--bg2);stroke:var(--ink)"/><text x="220" y="135" text-anchor="middle" style="fill:var(--ink)">F</text>
   <circle cx="50" cy="130" r="26" style="fill:var(--bg2);stroke:var(--ink)"/><text x="50" y="135" text-anchor="middle" style="fill:var(--ink)">M</text></g>
   <g style="stroke:var(--ink);stroke-width:1.8" marker-end="url(#bnA)"><line x1="128" y1="59" x2="198" y2="114" marker-end="url(#bnA)"/><line x1="312" y1="59" x2="242" y2="114" marker-end="url(#bnA)"/><line x1="95" y1="62" x2="66" y2="106" marker-end="url(#bnA)"/></g>
   <text x="220" y="166" text-anchor="middle" class="mut" style="font-size:12px">B low battery · I interference · F feed drops · M motor alarm</text>
  </svg>
  <p>Each node only needs a small table of its chance given its parents, a <a href="{G}conditional-probability-table">conditional probability table</a>. Here that is 1 + 1 + 4 + 2 = <b>8 numbers</b> instead of 15 for the full table. With 30 variables of at most 3 parents each, it is at most 240 numbers instead of a billion. The missing arrows carry the saving: no arrow from I to M says interference does not set off the motor alarm.</p>'''))

S.append(dict(id="joint", toc="Chances of a whole story", h2="The chance of a whole story", body=f'''
  <p>The network gives the chance of any complete story by multiplying one number from each table, the chain rule following the arrows:</p>
  <div class="eq">P(B, I, F, M) = P(B) × P(I) × P(F | B, I) × P(M | B)</div>
  <p>Story: battery fine, interference present, feed drops, no motor alarm. That is 0.9 × 0.2 × 0.6 × 0.95 = <b>0.1026</b>. About one flight in ten goes exactly like that. The 16 stories add up to 1, as they must.</p>
  {quizbox("q1")}'''))

STEP = stepper_html("bnsteps", "Worked example: the feed dropped. Was it the battery?",
    "Add up every story in which the feed drops, and see what share of them have a low battery. Press Play, or use Back and Next.", "Step-through of inference by enumeration", "0 0 440 210")
S.append(dict(id="infer", toc="Reasoning backwards", h2="Reasoning backwards: inference", body=f'''
  <p><a href="{G}inference">Inference</a> means working out the chance of what you did not see from what you did. The simplest method is to add up the stories: keep every complete story that agrees with the evidence, add their chances, and see which share has the cause you are asking about.</p>
  {STEP}
  <p>Before the drop, the battery was low on 10% of flights. After seeing the drop it is 34%, and interference rises from 20% to 58%. The evidence pushed both causes up, interference more, because it is twice as common to start with.</p>
  {quizbox("q2")}'''))

S.append(dict(id="explain", toc="Explaining away", h2="Try it: explaining away", body=f'''
  <p>Now the motor alarm also went off. Set what you have observed and watch the chances of the hidden causes:</p>
  <div class="lab2">
   <div id="bnlab" class="bnlab" style="display:grid;gap:10px"></div>
   <div>
    <div class="res" id="bnres" aria-live="polite"></div>
    <p class="small" id="bnnote"></p>
   </div>
  </div>
  <p>With the feed drop alone, interference was at 58%. Add the motor alarm and the battery jumps to 90%, and interference falls back to 30%: the battery already explains the drop, so there is less need for interference. This is <a href="{G}explaining-away">explaining away</a>.</p>
  <p>If instead there was no alarm, interference climbs to 72%. One clue about one cause changed our belief about a different cause, though the two causes have no arrow between them. Ordinary rules of thumb cannot do this; the network does it automatically.</p>'''))

S.append(dict(id="indep", toc="Who influences whom", h2="Reading the arrows: who can influence whom", body=f'''
  <p>Three small patterns tell you when one variable can change your belief about another:</p>
  <div class="ex">
   <div><h3>Chain: A → B → C</h3><p>A affects C through B. Once you know B, A tells you nothing more about C. (Wind → battery drain → flight time.)</p></div>
   <div><h3>Fork: F ← B → M</h3><p>A shared cause links its effects: the alarm makes a feed drop more likely. Once you know B, F and M say nothing about each other.</p></div>
   <div><h3>Collider: B → F ← I</h3><p>Two causes of one effect are independent, until you see the effect. Then learning about one changes the other: explaining away.</p></div>
  </div>
  <p>These rules, called d-separation, let a program skip whole parts of a large network when answering a question.</p>'''))

S.append(dict(id="learn", toc="Where numbers come from", h2="Where the numbers come from, and big networks", body=f'''
  <p>The arrows usually come from people who know the system: which faults cause which symptoms. The numbers can come from counting logs. If 100 of 1,000 logged flights had a low battery, and the motor alarm went off on 90 of those, then P(M | B) ≈ 90 ÷ 100 = 0.9. When a combination never appears in the logs, add one to every count first, so no chance is ever exactly 0 (Laplace smoothing).</p>
  <p>Adding up stories takes 2ⁿ steps, fine for 4 variables and hopeless for 50. Big networks use smarter exact methods that reuse partial sums, or <a href="{G}sampling">sampling</a>: simulate many flights by following the arrows with random numbers, keep those that match the evidence, and count. The notebook simulates 100,000 flights and gets P(B | F) ≈ 0.34, matching the exact 0.3425.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where Bayesian networks work every day", body=f'''
  <div class="ex">
   <div><h3>Fault diagnosis</h3><p>Aircraft, cars and power plants use networks of faults and symptoms: given the warning lights, which part most likely failed?</p></div>
   <div><h3>Medicine</h3><p>Diseases cause symptoms and test results; a network turns observed results into the chance of each disease, as in the factory of Lesson 5 but with many tests at once.</p></div>
   <div><h3>Spam filtering</h3><p>Naive Bayes, a classic spam filter, is the smallest network: one class node with an arrow to every word (see the fold below).</p></div>
   <div><h3>Robots and sensors</h3><p>A robot’s position causes its sensor readings. Lesson 13 adds time to the network, and Stage 8 uses the same idea to fuse GPS and motion sensors.</p></div>
   <div><h3>Agents that explain</h3><p>An agent that can say “the battery alarm makes interference unlikely” is easier to trust and check than one that cannot. Stage 10 returns to reasoning you can inspect.</p></div>
  </div>'''))

S.append(dict(id="naive", toc="Naive Bayes", num=False, fold=True, h2="Naive Bayes is a tiny Bayesian network", body='''
  <p>Put the class, spam or not, at the top, with an arrow to each word feature and no arrows between words. The network then says: given the class, the words are independent. That is the “naive” assumption. It is clearly false (“free” and “prize” go together), yet the classifier often works well, because it only has to rank spam above not-spam, not get the chances exactly right.</p>
  <p>Inference is one multiplication per word: P(spam | words) ∝ P(spam) × Π P(word | spam). In practice the logs of these numbers are added, so that many tiny chances do not round to 0 on a computer.</p>'''))

ROUTE = [("The idea", "Sections 1–3 · many causes, the graph, the chance of a story", ["causes", "graph", "joint"]),
         ("Reason with it", "Sections 4–5 · inference, then explaining away", ["infer", "explain"]),
         ("Understand it", "Sections 6–7 · who influences whom, where numbers come from", ["indep", "learn"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["With 4 yes-or-no variables, the full table of every combination has how many rows?", ["4", "8", "16", "24"], 2, "2 × 2 × 2 × 2 = 16.",
   ["Each variable doubles the rows, it does not add one.", "That is the number of free values in the network’s tables.", None, "That is 4 × 6."]],
  ["P(B) = 0.1, P(no I) = 0.8, P(F | B, no I) = 0.7, P(M | B) = 0.9. The chance of “low battery, no interference, drop, alarm” is…", ["0.0504", "2.5", "0.0630", "0.0720"], 0, "0.1 × 0.8 × 0.7 × 0.9 = 0.0504.",
   [None, "That adds the numbers; the chain rule multiplies.", "That is 0.1 × 0.7 × 0.9: it leaves out P(no I).", "That is 0.1 × 0.8 × 0.9: it leaves out P(F | B, no I)."]],
 ],
 "q2": [
  ["P(B and F) = 0.075 and P(F) = 0.219. P(B | F) is…", ["0.0164", "0.075", "0.342", "0.219"], 2, "0.075 ÷ 0.219 ≈ 0.342.",
   ["That multiplies them.", "That is P(B and F), not given F.", None, "That is P(F)."]],
  ["Seeing the feed drop raised the chance of low battery from 0.1 to about…", ["0.1, it cannot change", "0.34", "0.9", "1"], 1, "The drop is evidence for both causes; the battery goes to 0.3425.",
   ["Evidence about an effect changes our belief about its causes.", None, "That needs the motor alarm too.", "Interference could also explain the drop."]],
 ],
 "final": [
  ["What does an arrow in a Bayesian network usually mean?", ["The two variables are equal", "A direct influence, parent to child", "Time order only, earlier to later", "The two variables are independent"], 1, "A direct influence, often a cause: each node’s table gives its chance given its parents.",
   ["They can take different values.", None, "Time comes in Lesson 13; arrows here are influence.", "A missing arrow is what suggests independence."]],
  ["Why does a network need far fewer numbers than the full table?", ["It rounds every number it stores", "Each node needs only its parents", "It ignores rare events to save space", "It stores only the yes answers"], 1, "Each node only needs a table given its parents, not every other variable: 8 numbers instead of 15 here, hundreds instead of billions for big networks.",
   ["No rounding happens.", None, "Rare events are kept.", "Each table covers yes and no."]],
  ["The chance of one complete story is…", ["the sum of the table entries", "one entry per table, multiplied", "the largest entry in any table", "always 1/16, one of 16 stories"], 1, "P(B) P(I) P(F | B, I) P(M | B): one entry from each node’s table, multiplied.",
   ["Chances of joint events multiply.", None, "Every node takes part.", "Stories are not equally likely."]],
  ["After seeing the feed drop and the motor alarm, interference falls from 0.58 to 0.30. This is called…", ["overfitting", "explaining away", "a chain effect", "count smoothing"], 1, "The battery explains the drop, so the other cause becomes less needed.",
   ["That is Lesson 9.", None, "This is a collider pattern, not a chain.", "Smoothing is about counts."]],
  ["In B → F ← I, before anything is observed, B and I are…", ["independent", "always equal", "certain", "opposites"], 0, "Two causes with no link between them are independent until their shared effect is seen.",
   [None, "They can differ freely.", "Both are uncertain.", "Nothing forces them to be opposite."]],
  ["In the fork F ← B → M, if B is known, F and M are…", ["still linked", "independent", "the same", "impossible"], 1, "Knowing the shared cause blocks the link between its effects.",
   ["The link ran only through B.", None, "They are different variables.", "Both can still happen."]],
  ["100 low-battery flights, 90 with the alarm. A counted estimate of P(M | B) is…", ["0.09", "0.9", "90", "0.1"], 1, "90 ÷ 100.",
   ["That divides by 1,000 flights.", None, "A probability cannot be 90.", "That is P(B)."]],
  ["Why use sampling for large networks?", ["Every story would take 2ⁿ steps", "It is exact, unlike adding up", "It needs no network, only data", "It avoids probabilities entirely"], 0, "Adding up every story takes 2ⁿ steps, too many for big n; simulated flights give a close answer quickly, and 100,000 give P(B | F) ≈ 0.34.",
   [None, "It is approximate, though it gets close.", "It follows the network’s arrows.", "It counts simulated outcomes, which are probabilities."]],
 ],
}

CORE = r'''
const pB=0.1,pI=0.2,pF={'11':0.95,'10':0.7,'01':0.6,'00':0.05},pM={1:0.9,0:0.05};
const J=(b,i,f,m)=>(b?pB:1-pB)*(i?pI:1-pI)*(f?pF[''+b+i]:1-pF[''+b+i])*(m?pM[b]:1-pM[b]);
function post(ev){const out={B:0,I:0,F:0,M:0};let Z=0;
 for(let b=0;b<2;b++)for(let i=0;i<2;i++)for(let f=0;f<2;f++)for(let m=0;m<2;m++){const v={B:b,I:i,F:f,M:m};if(Object.keys(ev).some(k=>ev[k]!==null&&v[k]!==ev[k]))continue;const p=J(b,i,f,m);Z+=p;for(const k in out)if(v[k])out[k]+=p}
 for(const k in out)out[k]/=Z;return{out,Z}}
'''

JS_STEP = r'''
const S=[
 ['The question','The feed dropped (F = yes). How likely is a low battery now?','want P(B | F)'],
 ['Battery low','If the battery is low, the drop chance mixes over interference or not.','P(F | B) = 0.2 × 0.95 + 0.8 × 0.7 = <mark>0.75</mark>'],
 ['Stories with B','Weight by how often the battery is low.','P(B and F) = 0.1 × 0.75 = <mark>0.075</mark>'],
 ['Battery fine','The same with a good battery.','P(F | not B) = 0.2 × 0.6 + 0.8 × 0.05 = 0.16 → P(not B and F) = 0.9 × 0.16 = <mark>0.144</mark>'],
 ['All drops','Add both kinds of story.','P(F) = 0.075 + 0.144 = <mark>0.219</mark>'],
 ['Share','What share of the drop stories have a low battery?','P(B | F) = 0.075 ÷ 0.219 = <mark>0.342</mark> (up from 0.1)'],
];
function draw(st){
 const W=380,x0=30;let h=`<rect x="${x0}" y="20" width="${W}" height="34" rx="6" style="fill:var(--bg2);stroke:var(--line2)"/><text x="${x0+W/2}" y="42" text-anchor="middle" class="mut" style="font-size:12px">all flights</text>`;
 if(st>=2){const wB=W*0.1;h+=`<rect x="${x0}" y="20" width="${wB}" height="34" style="fill:var(--hot);opacity:.25"/><text x="${x0+wB/2}" y="72" text-anchor="middle" class="hot" style="font-size:12px">B 10%</text>`}
 if(st>=1){h+=`<text x="${x0}" y="104" class="mut" style="font-size:12px">flights where the feed drops:</text>`}
 if(st>=2){const s=W/0.219*0.075/1;h+=`<rect x="${x0}" y="114" width="${W*0.075/0.219}" height="40" style="fill:var(--hot);opacity:.85"/><text x="${x0+W*0.075/0.219/2}" y="139" text-anchor="middle" style="font:700 13px var(--f-mono);fill:var(--bg)">0.075</text>`}
 if(st>=3){h+=`<rect x="${x0+W*0.075/0.219}" y="114" width="${W*0.144/0.219}" height="40" style="fill:var(--acc);opacity:.7"/><text x="${x0+W*0.075/0.219+W*0.144/0.219/2}" y="139" text-anchor="middle" style="font:700 13px var(--f-mono);fill:var(--bg)">0.144</text>`}
 if(st>=4)h+=`<text x="${x0+W}" y="176" text-anchor="end" class="mut" style="font-size:12px">total 0.219</text>`;
 if(st>=5)h+=`<text x="${x0}" y="200" style="font:700 15px var(--f-mono)" class="hot">red share = 0.342</text>`;
 return h;
}
AM.stepper('bnsteps',{steps:S,draw});
'''

JS_LAB = CORE + r'''
const $=id=>document.getElementById(id),f=AM.fmt,box=$('bnlab');
const N={B:'B · low battery',I:'I · interference',F:'F · feed drops',M:'M · motor alarm'};
const ev={B:null,I:null,F:1,M:null};
box.innerHTML=Object.keys(N).map(k=>`<div role="group" aria-label="${N[k]}"><div class="small" style="margin-bottom:4px"><b>${N[k]}</b></div><div class="btns">${[['?',null],['yes',1],['no',0]].map(([l,v])=>`<button data-k="${k}" data-v="${v}">${l==='?'?'not seen':l}</button>`).join('')}</div></div>`).join('');
box.querySelectorAll('button').forEach(b=>b.onclick=()=>{const v=b.dataset.v==='null'?null:+b.dataset.v;ev[b.dataset.k]=v;draw()});
function draw(){
 box.querySelectorAll('button').forEach(b=>{const v=b.dataset.v==='null'?null:+b.dataset.v;b.classList.toggle('pri',ev[b.dataset.k]===v)});
 const {out,Z}=post(ev);
 $('bnres').innerHTML=Object.keys(N).map(k=>{const p=ev[k]!==null?ev[k]:out[k];return `<div><span>${N[k]}${ev[k]!==null?' (seen)':''}</span><b class="num">${f(p*100,1)}%</b><i style="display:block;height:8px;border-radius:4px;background:linear-gradient(90deg,var(--hot) ${p*100}%,var(--bg3) ${p*100}%)"></i></div>`}).join('')+`<div><span>Chance of this evidence</span><b class="num">${f(Z,4)}</b></div>`;
 $('bnnote').textContent=ev.F===1&&ev.M===1&&ev.B===null&&ev.I===null?'The alarm points to the battery, which explains the drop: interference falls.':ev.F===1&&ev.M===0&&ev.B===null&&ev.I===null?'No alarm: the battery is probably fine, so interference becomes the likely cause.':'';
}
draw();
'''

LESSON = dict(
    num=12, slug="12-bayesian-networks", stage=2, stage_name="Classical machine learning and probabilistic models", concept="bayesnet",
    title="Bayesian networks: reasoning about causes", short="Bayesian networks",
    lede="The drone’s video feed just dropped. Was it the battery or interference? You will draw causes as arrows, multiply small tables to get the chance of any story, reason backwards from symptoms to causes, and watch one clue explain another away.",
    minutes=45, needs="needs Lesson 5",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB],
    notebook="lesson-12-bayesian-networks.ipynb",
    nb_intro="Now type it yourself. The notebook writes the drone network as small tables, lists all 16 stories, answers questions by adding up stories, shows explaining away, estimates a table from counts, and checks the answers by simulating 100,000 flights.",
    keyterms=[("bayesian-network", "Bayesian network"), ("conditional-probability-table", "conditional probability table"), ("inference", "inference"), ("explaining-away", "explaining away"), ("sampling", "sampling")],
    prev=("Lesson 11 · Clustering, PCA and k-NN", "Structure without labels.", "../11-clustering-pca-knn/"),
    next=("Lesson 13 · Hidden Markov models", "Hidden states that change over time.", "../13-hmm/"),
    next_text="Next, Lesson 13: hidden Markov models, a Bayesian network that unrolls over time to track a state you can only see through noisy readings.",
    read='<a href="../../sources/#src-poole">Poole &amp; Mackworth, Artificial Intelligence: Foundations of Computational Agents</a>, chapter 9, sections 9.2 to 9.5 (independence, belief networks, exact inference) and 9.7 (stochastic simulation). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Bayesian networks, conditional probability tables, the chain rule, inference by adding up stories, explaining away and sampling on one page. Prints on one sheet.",
    key_aria="the joint probability is the product over nodes of the probability of each node given its parents",
    key=[(None, "P(x₁ … xₙ)", "One whole story", "every variable set"), ("=", "Π", "Multiply", "over all nodes"), ("", "P(xᵢ | parents)", "Each table", "given its parents")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#bayesian-network">Bayesian network</a> draws arrows from causes to effects and gives each node a small <a href="../../../glossary/#conditional-probability-table">table</a> given its parents. Multiply the tables for the chance of any story; add up matching stories to reason backwards (<a href="../../../glossary/#inference">inference</a>).</p>'),
     dict(h="Drone network", body='<table><tr><td>P(B), P(I)</td><td class="eq">0.1, 0.2</td></tr><tr><td>P(F | B, I)</td><td class="eq">0.95, 0.7, 0.6, 0.05</td></tr><tr><td>P(M | B)</td><td class="eq">0.9, or 0.05</td></tr><tr><td>Numbers</td><td class="eq">8 instead of 15</td></tr></table>'),
     dict(h="Worked answers", body='<table><tr><td>P(F)</td><td class="eq">0.219</td></tr><tr><td>P(B | F)</td><td class="eq">0.075 ÷ 0.219 = 0.342</td></tr><tr><td>P(I | F)</td><td class="eq">0.580</td></tr><tr><td>P(I | F, M)</td><td class="eq">0.301 (explained away)</td></tr><tr><td>P(I | F, no M)</td><td class="eq">0.724</td></tr></table>'),
     dict(h="Who influences whom", body='<ul><li><b>Chain</b> A → B → C: knowing B blocks A from C.</li><li><b>Fork</b> A ← B → C: knowing B blocks A from C.</li><li><b>Collider</b> A → B ← C: A and C independent until B (or its effects) is seen.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Missing arrows are claims; check them with experts.</li><li>Adding up stories costs 2ⁿ; big networks use smarter methods or <a href="../../../glossary/#sampling">sampling</a>.</li><li>Never let a counted chance be 0: smooth.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def joint(b, i, f, m):\n    return pB[b] * pI[i] * pF[b, i][f] * pM[b][m]\nnum = sum(joint(1, i, 1, m) for i in (0, 1) for m in (0, 1))      # 0.075\nden = sum(joint(b, i, 1, m) for b in (0, 1) for i in (0, 1) for m in (0, 1))  # 0.219\nnum / den                                                           # P(B | F) = 0.342</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the drone network as tables, "
          "all 16 stories, inference by adding them up, explaining away, tables from counts, and sampling. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The network as tables\n\nB low battery, I interference, F feed drops, M motor alarm. Each table gives the chance of 0 (no) and 1 (yes)."),
 ("code", "import itertools\npB = {1: 0.1, 0: 0.9}\npI = {1: 0.2, 0: 0.8}\npF1 = {(1, 1): 0.95, (1, 0): 0.7, (0, 1): 0.6, (0, 0): 0.05}   # P(F = 1 | B, I)\npM1 = {1: 0.9, 0: 0.05}                                         # P(M = 1 | B)\n\ndef joint(b, i, f, m):\n    pf = pF1[(b, i)] if f else 1 - pF1[(b, i)]\n    pm = pM1[b] if m else 1 - pM1[b]\n    return pB[b] * pI[i] * pf * pm\n\nstories = list(itertools.product([0, 1], repeat=4))\nfor s in stories:\n    print(\"B I F M =\", s, \" chance\", round(joint(*s), 5))\nprint(\"sum of all 16:\", round(sum(joint(*s) for s in stories), 10))"),
 ("md", "## 2. Inference by adding up stories"),
 ("code", "NAMES = \"BIFM\"\ndef ask(query, evidence):\n    \"\"\"P(query = 1 | evidence), evidence like {'F': 1}\"\"\"\n    num = den = 0.0\n    for s in stories:\n        v = dict(zip(NAMES, s))\n        if any(v[k] != x for k, x in evidence.items()):\n            continue\n        p = joint(*s)\n        den += p\n        if v[query] == 1:\n            num += p\n    return num / den\n\nprint(\"P(F) =\", round(sum(joint(*s) for s in stories if s[2] == 1), 4))\nfor ev in [{}, {\"F\": 1}, {\"F\": 1, \"M\": 1}, {\"F\": 1, \"M\": 0}]:\n    print(f\"evidence {ev}: P(B) = {ask('B', ev):.4f}, P(I) = {ask('I', ev):.4f}\")"),
 ("md", "The jump of interference from 0.58 to 0.30 when the motor alarm is added is **explaining away**: the battery already accounts for the drop."),
 ("code", "# B and I are independent before F is seen ...\nprint(\"P(I | B=1) =\", round(ask(\"I\", {\"B\": 1}), 4), \"| P(I) =\", round(ask(\"I\", {}), 4))\n# ... but linked once F is seen (collider)\nprint(\"P(I | F=1, B=1) =\", round(ask(\"I\", {\"F\": 1, \"B\": 1}), 4), \"| P(I | F=1, B=0) =\", round(ask(\"I\", {\"F\": 1, \"B\": 0}), 4))\n# fork: once B is known, M says nothing about F\nprint(\"P(F | B=1, M=1) =\", round(ask(\"F\", {\"B\": 1, \"M\": 1}), 4), \"| P(F | B=1, M=0) =\", round(ask(\"F\", {\"B\": 1, \"M\": 0}), 4))"),
 ("md", "## 3. Sampling: simulate 100,000 flights"),
 ("code", "rng = np.random.default_rng(0)\nn = 100_000\nB = rng.random(n) < 0.1\nI = rng.random(n) < 0.2\npf = np.where(B & I, 0.95, np.where(B, 0.7, np.where(I, 0.6, 0.05)))\nF = rng.random(n) < pf\nM = rng.random(n) < np.where(B, 0.9, 0.05)\nprint(\"flights with a drop:\", F.sum())\nprint(\"P(B | F) ≈\", round(B[F].mean(), 4), \"(exact 0.3425)\")\nprint(\"P(I | F, M) ≈\", round(I[F & M].mean(), 4), \"(exact 0.3012)\")\n\n# estimating a table back from the simulated log, with +1 smoothing\nprint(\"P(M | B) from counts:\", round((M[B].sum() + 1) / (B.sum() + 2), 4))"),
 ("md", "## Try changing this\n\n- Make interference rarer, P(I) = 0.05. After a drop, which cause is now more likely?\n- Change P(F | not B, not I) from 0.05 to 0. What does a drop now prove?\n- In section 3, use only 1,000 flights. How far off is the estimate of P(I | F, M)?"),
]

F = "../lessons/12-bayesian-networks/"
TERMS = [
 dict(id="bayesian-network", name="Bayesian network", also="belief network, Bayes net, directed graphical model", defn="A graph with a node for each variable and arrows from direct causes to effects, where each node has a table of its chances given its parents.",
      phys="Low battery and interference pointing to a dropped video feed; low battery also pointing to the motor alarm.", first=(F + "#graph", "Lesson 12 · 2 The graph"), rel=["conditional-probability-table", "inference", "bayes-rule"]),
 dict(id="conditional-probability-table", name="Conditional probability table", also="CPT", defn="The table of a node’s chances for each combination of its parents’ values.",
      phys="Feed drops with chance 0.95 if both battery and interference are bad, 0.7 battery only, 0.6 interference only, 0.05 neither.", first=(F + "#graph", "Lesson 12 · 2 The graph"), rel=["bayesian-network", "conditional-probability"]),
 dict(id="inference", name="Inference", also="probabilistic inference, posterior", defn="Working out the chances of variables you did not observe from the ones you did.",
      phys="From “the feed dropped” to “34% chance the battery is low”.", first=(F + "#infer", "Lesson 12 · 4 Reasoning backwards"), rel=["bayesian-network", "bayes-rule"]),
 dict(id="explaining-away", name="Explaining away", also="intercausal reasoning, collider", defn="When evidence for one cause of an effect makes another cause less likely, because the first already explains the effect.",
      phys="The motor alarm points to the battery, so interference drops from 58% to 30% as the reason for the lost feed.", first=(F + "#explain", "Lesson 12 · 5 Explaining away"), rel=["inference", "bayesian-network"]),
 dict(id="sampling", name="Sampling", also="Monte Carlo, stochastic simulation", defn="Estimating chances by simulating many random cases from a model and counting how often something happens.",
      phys="Simulating 100,000 flights and counting how many with a dropped feed had a low battery: about 34%.", first=(F + "#learn", "Lesson 12 · 7 Where numbers come from"), rel=["inference", "probability"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l12_yt.py"))
