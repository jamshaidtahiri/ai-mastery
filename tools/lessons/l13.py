"""Lesson 13 · Hidden Markov models. Every number recomputed in the notebook.
Hidden state each minute: calm or windy at altitude. Seen: the drone's battery draw, normal or high.
Start 0.6 / 0.4; calm stays calm 0.8, windy stays windy 0.7; high draw: 0.2 if calm, 0.7 if windy.
Readings: normal, high, high, normal, high, high."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="hidden", toc="A hidden state", h2="Something you cannot see, changing over time", body=f'''
  <p>A drone hovers for a survey. Up at 60 metres the air is either <b>calm</b> or <b>windy</b>, and the drone has no wind sensor. What it can see, every minute, is how hard the battery is working: the draw is <b>normal</b> or <b>high</b>. Fighting wind makes high draw likely, but a quick climb can cause it on a calm minute too.</p>
  <p>So the thing we care about is hidden, it changes over time, and we only get noisy clues. That is the job of a <a href="{G}hidden-markov-model">hidden Markov model</a> (HMM): a Bayesian network from <a href="../12-bayesian-networks/#graph">Lesson 12</a> repeated once per time step.</p>'''))

S.append(dict(id="markov", toc="Markov chains", h2="First, the weather alone: a Markov chain", body=f'''
  <p>Wind does not flip at random every minute; it tends to stay as it is. Write the chances of the next minute given this one as a <a href="{G}transition-matrix">transition matrix</a>:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:420px"><thead><tr><th>now ↓ · next →</th><th>calm</th><th>windy</th></tr></thead><tbody>
   <tr><th>calm</th><td>0.8</td><td>0.2</td></tr><tr><th>windy</th><td>0.3</td><td>0.7</td></tr></tbody></table></div>
  <p>Each row adds to 1. The model assumes the next minute depends only on this minute, not on how we got here. That assumption, “the present is all you need”, is the <a href="{G}markov-property">Markov property</a>. It is what keeps the maths small.</p>
  <p>Run this chain for a long time and the share of windy minutes settles at 0.2 ÷ (0.2 + 0.3) = <b>0.4</b>, whatever it started at: the flow from calm to windy (0.6 × 0.2 = 0.12) then equals the flow back (0.4 × 0.3 = 0.12). We start the drone from that long-run mix: 0.6 calm, 0.4 windy.</p>
  {quizbox("q1")}'''))

S.append(dict(id="hmm", toc="Adding clues", h2="Adding the clues: the full HMM", body=f'''
  <p>Each minute’s hidden state produces a reading, with an <a href="{G}emission-probability">emission probability</a>:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:420px"><thead><tr><th>state ↓ · reading →</th><th>normal</th><th>high</th></tr></thead><tbody>
   <tr><th>calm</th><td>0.8</td><td>0.2</td></tr><tr><th>windy</th><td>0.3</td><td>0.7</td></tr></tbody></table></div>
  <p>Three tables are the whole model: the start chances, the transitions and the emissions. Drawn as a network, hidden states form a chain from left to right, and each one has an arrow down to its own reading. Three questions can then be answered:</p>
  <div class="ex">
   <div><h3><a href="{G}filtering">Filtering</a></h3><p>Given the readings so far, how likely is wind right now? Needed live, in flight.</p></div>
   <div><h3>Smoothing</h3><p>After the flight, how likely was wind at minute 4, using the readings before and after it?</p></div>
   <div><h3>Most likely path</h3><p>Which single sequence of calm and windy best explains all the readings? Found with the <a href="{G}viterbi">Viterbi algorithm</a>.</p></div>
  </div>'''))

STEP = stepper_html("fwsteps", "Worked example: filtering the first three minutes",
    "Readings so far: normal, high, high. Each minute: predict with the transitions, update with the reading (Bayes’ rule), rescale to add to 1. Press Play, or use Back and Next.", "Step-through of the forward algorithm for three minutes", "0 0 440 220")
S.append(dict(id="filter", toc="Filtering", h2="Filtering: predict, then update", body=f'''
  <p>Filtering repeats two moves every minute. Predict: push the belief one step forward with the transition table. Update: weigh each state by how well it explains the new reading, which is <a href="../05-probability/#bayes">Bayes’ rule</a> again, then rescale. This loop is the <a href="{G}forward-algorithm">forward algorithm</a>.</p>
  {STEP}
  <h3>Now the same thing as a formula</h3>
  <div class="eq">belief<sub>t</sub>(s) ∝ P(reading<sub>t</sub> | s) × Σ<sub>s′</sub> belief<sub>t−1</sub>(s′) × P(s | s′)</div>
  <p>The sum is the prediction, the first factor is the update, and “∝” means rescale so the two chances add to 1. Each minute costs a handful of multiplications however long the flight has been: that is why the same loop runs on tiny flight controllers.</p>
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The HMM lab", h2="Try it: change the readings", body=f'''
  <p>Six minutes of battery readings. Tap a minute to switch its reading between normal and high. The bars show the chance of wind at each minute, filtered (using readings up to then) and smoothed (using all six). The dots along the bottom are the single most likely path.</p>
  <div class="lab2">
   <svg id="hm" class="fig2" viewBox="0 0 380 260" role="img" aria-label="Chance of wind for each of six minutes, filtered and smoothed, with the most likely path"></svg>
   <div>
    <div class="btns" id="hmbtn" role="group" aria-label="Battery reading each minute"></div>
    <div class="res" id="hmres" aria-live="polite"></div>
    <p class="small">Solid bars: filtered. Pale bars: smoothed. Dot row: Viterbi path (filled = windy).</p>
   </div>
  </div>
  <p>With the starting readings, look at minute 4. Its reading is normal, and the filtered chance of wind drops to 0.35. But the most likely path says windy at minute 4. Not a contradiction: the windy minutes on both sides make a short calm gap less likely than one quiet windy minute, because calm and windy both tend to last. Smoothing agrees: using all six readings, the chance of wind at minute 4 is 0.55.</p>
  {quizbox("q3")}'''))

S.append(dict(id="viterbi", toc="The best path", h2="The single best path: Viterbi", body=f'''
  <p>There are 2⁶ = 64 possible calm-windy sequences for six minutes, and 2¹⁰⁰ for a hundred, far too many to try. Viterbi keeps, for each state at each minute, only the best path that ends there, and the score of that path:</p>
  <div class="eq">best<sub>t</sub>(s) = P(reading<sub>t</sub> | s) × max<sub>s′</sub> [ best<sub>t−1</sub>(s′) × P(s | s′) ]</div>
  <p>It is the forward algorithm with the sum replaced by a max, plus a note of which s′ won. At the end, follow those notes backwards. For our readings it gives calm, windy, windy, windy, windy, windy, the same answer as checking all 64 paths, in 6 × 4 steps instead of 64 × 6. Reusing the best partial answer like this is called dynamic programming; it returns in Stage 3 search and in the speech decoders of Stage 5.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where HMMs and their cousins work every day", body=f'''
  <div class="ex">
   <div><h3>Speech recognition</h3><p>For decades, recognisers used HMMs: hidden sounds, seen through noisy audio frames, decoded with Viterbi. Modern ones use neural networks (Stage 5) but the same decoding idea remains.</p></div>
   <div><h3>Tagging words</h3><p>Hidden part of speech (noun, verb), seen word: an HMM tagger with Viterbi, as in the reading beside this lesson.</p></div>
   <div><h3>Tracking with GPS</h3><p>When the hidden state is a position that varies smoothly, the same predict-update loop with bell curves is the Kalman filter, the heart of drone navigation in Stage 8.</p></div>
   <div><h3>Machine health</h3><p>Hidden wear states (fine, worn, failing) seen through vibration readings: filtering gives a live chance of “worn”.</p></div>
   <div><h3>Gene and protein analysis</h3><p>Hidden regions of a DNA sequence, seen as letters: profile HMMs find genes and related proteins.</p></div>
  </div>
  <p>When the tables are unknown, an algorithm called Baum–Welch learns them from the readings alone, by alternating between smoothing and re-counting, much as k-means alternates between assigning and moving in Lesson 11.</p>'''))

S.append(dict(id="cost", toc="Why it is fast", num=False, fold=True, h2="Why the forward algorithm is fast", body='''
  <p>The chance of a set of readings is a sum over every hidden path: kⁿ paths for k states and n minutes. Adding them one by one is hopeless for long sequences.</p>
  <p>The forward algorithm notices that every path through state s at minute t shares the same past, so it adds those up once and carries one number per state forward. The cost becomes about n × k² multiplications: for 2 states and 100 minutes, 400 instead of 2¹⁰⁰ ≈ 10³⁰.</p>
  <p>In practice the beliefs are rescaled every step, as in the lesson, or kept as logarithms, because a product of 100 small chances would round to zero on a computer.</p>'''))

ROUTE = [("The idea", "Sections 1–3 · a hidden state, Markov chains, the full model", ["hidden", "markov", "hmm"]),
         ("Track it", "Sections 4–5 · filtering by hand, then the lab", ["filter", "lab"]),
         ("Explain it", "Section 6 · the single best path", ["viterbi"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In a transition matrix, each row adds up to…", ["0", "1", "the number of states", "it varies"], 1, "From any state, the next minute must be in some state.",
   ["Chances of all next states cannot sum to 0.", None, "Rows are chances, not counts.", "Every row of chances adds to exactly 1."]],
  ["Calm stays calm 0.8, windy stays windy 0.7. In the long run, the share of windy minutes is…", ["0.3", "0.4", "0.5", "0.7"], 1, "0.2 ÷ (0.2 + 0.3) = 0.4: flow in equals flow out.",
   ["That is the chance of windy turning calm.", None, "That would need equal switching chances.", "That is the chance of staying windy."]],
 ],
 "q2": [
  ["After minute 1 the belief is calm 0.8, windy 0.2. Predicting minute 2 gives windy…", ["0.2", "0.3", "0.56", "0.7"], 1, "0.8 × 0.2 + 0.2 × 0.7 = 0.16 + 0.14 = 0.3.",
   ["That ignores the chance of calm turning windy.", None, "That adds the wrong pair of products.", "That is the chance of staying windy, not the prediction."]],
  ["Prediction calm 0.7, windy 0.3, then the reading is high. Before rescaling, the weights are…", ["0.14 and 0.21", "0.56 and 0.09", "0.7 and 0.3", "0.2 and 0.7"], 0, "0.7 × 0.2 = 0.14 and 0.3 × 0.7 = 0.21, which rescale to 0.4 and 0.6.",
   [None, "That uses the chances of a normal reading.", "That skips the update with the reading.", "Those are the emission chances alone."]],
 ],
 "q3": [
  ["Filtering at minute 4 says wind 0.35, yet the Viterbi path says windy at minute 4. Why?", ["Viterbi made an error at minute 4", "It also uses the later readings", "Filtering made an error at minute 4", "The readings were changed in between"], 1, "Viterbi picks the best whole sequence, weighing every minute together; filtering only sees up to minute 4.",
   ["It matches a brute-force check of all 64 paths.", None, "Filtering correctly uses only the past.", "Both use the same readings."]],
  ["Smoothing differs from filtering because it…", ["uses readings after t too", "ignores the transition table", "only works live, minute by minute", "picks one single best path"], 0, "Smoothing also uses the readings after time t: it looks back from the end of the flight.",
   [None, "Both use the transitions.", "Filtering is the live one.", "That is Viterbi."]],
 ],
 "final": [
  ["The Markov property says the next state depends on…", ["the whole past, step by step", "only the current state", "the readings seen so far", "nothing: it is random"], 1, "The present is all you need to predict the next step.",
   ["That is what the property removes.", None, "Readings depend on states, not the other way round.", "It depends on the current state."]],
  ["An HMM is defined by…", ["three tables: start, move, reading", "a single weight vector and a bias", "a decision tree over the readings", "k cluster centres, one per state"], 0, "Start chances, a transition table and an emission table are the whole model.",
   [None, "That is a linear model.", "That is Lesson 10.", "That is Lesson 11."]],
  ["Filtering answers…", ["each state’s chance now, given the past", "the single best path through all minutes", "the long-run share of time in each state", "the emission table for each state"], 0, "Live tracking: the chance of each hidden state now, given the readings so far.",
   [None, "That is Viterbi.", "That is the chain’s long-run mix.", "That is given, not answered."]],
  ["Each forward-algorithm step is…", ["sort the states, then search them", "predict, update, rescale", "pick the maximum state and stop", "add up all paths one by one"], 1, "Predict with the transitions, update with the reading (Bayes’ rule), then rescale so the chances add to 1.",
   ["No sorting is involved.", None, "Max belongs to Viterbi.", "That is the slow way it avoids."]],
  ["Viterbi differs from the forward algorithm by…", ["a max instead of a sum", "using no transition table at all", "checking itself on a test set", "ignoring the start chances"], 0, "A max instead of a sum keeps the best path, and back-pointers remember the winners to recover it.",
   [None, "Transitions are central to both.", "No train-test split here.", "Start chances matter to both."]],
  ["For 2 states and 100 minutes, the forward algorithm needs about…", ["2¹⁰⁰ steps, one per path", "400 multiplications", "2 steps, one per state", "100² = 10,000 steps"], 1, "About n × k² = 100 × 4.",
   ["That is checking every path.", None, "Each minute needs a few steps.", "It grows with k², not n²."]],
  ["When the hidden state is a smoothly varying position with bell-curve noise, the HMM loop becomes…", ["k-means on positions", "the Kalman filter", "a decision tree", "PCA on the readings"], 1, "Same predict-update loop, with Gaussians instead of tables (Stage 8).",
   ["k-means has no time.", None, "Trees have no hidden state.", "PCA has no time."]],
  ["A reading of “normal” at minute 4, between windy minutes, makes filtering drop to 0.35 but smoothing say 0.55. What changed?", ["It also used minutes 5 and 6", "Smoothing used a different model", "Nothing: they should match exactly", "Smoothing ignores the minute-4 reading"], 0, "Smoothing also used minutes 5 and 6, which were high, so the wind probably continued through minute 4.",
   [None, "Same three tables.", "They answer different questions.", "It uses every reading."]],
 ],
}

CORE = r'''
const A=[[0.8,0.2],[0.3,0.7]],E=[[0.8,0.2],[0.3,0.7]],P0=[0.6,0.4];
function fwd(o){const out=[];let b=[P0[0]*E[0][o[0]],P0[1]*E[1][o[0]]];let z=b[0]+b[1];b=[b[0]/z,b[1]/z];out.push(b);
 for(let t=1;t<o.length;t++){const p=[b[0]*A[0][0]+b[1]*A[1][0],b[0]*A[0][1]+b[1]*A[1][1]];let u=[p[0]*E[0][o[t]],p[1]*E[1][o[t]]];z=u[0]+u[1];b=[u[0]/z,u[1]/z];out.push(b)}return out}
function smooth(o){const T=o.length,F=[],B=[];F[0]=[P0[0]*E[0][o[0]],P0[1]*E[1][o[0]]];
 for(let t=1;t<T;t++)F[t]=[0,1].map(s=>(F[t-1][0]*A[0][s]+F[t-1][1]*A[1][s])*E[s][o[t]]);
 B[T-1]=[1,1];for(let t=T-2;t>=0;t--)B[t]=[0,1].map(s=>A[s][0]*E[0][o[t+1]]*B[t+1][0]+A[s][1]*E[1][o[t+1]]*B[t+1][1]);
 return F.map((f,t)=>{const a=f[0]*B[t][0],b=f[1]*B[t][1];return[a/(a+b),b/(a+b)]})}
function vit(o){let d=[Math.log(P0[0]*E[0][o[0]]),Math.log(P0[1]*E[1][o[0]])];const bp=[];
 for(let t=1;t<o.length;t++){const nb=[],nd=[];for(let s=0;s<2;s++){const c=[d[0]+Math.log(A[0][s]),d[1]+Math.log(A[1][s])];const k=c[1]>c[0]?1:0;nb.push(k);nd.push(c[k]+Math.log(E[s][o[t]]))}bp.push(nb);d=nd}
 const path=[d[1]>d[0]?1:0];for(let t=bp.length-1;t>=0;t--)path.unshift(bp[t][path[0]]);return path}
'''

JS_STEP = r'''
const S=[
 ['Start','Before any reading: the long-run mix.','calm 0.6 · windy 0.4'],
 ['Minute 1: normal','Update: weigh by the chance of a normal reading, 0.8 if calm, 0.3 if windy.','0.6 × 0.8 = 0.48 · 0.4 × 0.3 = 0.12 → rescale → <mark>calm 0.8 · windy 0.2</mark>'],
 ['Minute 2: predict','Push the belief one minute forward with the transitions.','windy = 0.8 × 0.2 + 0.2 × 0.7 = <mark>0.3</mark> · calm 0.7'],
 ['Minute 2: high','Update with a high reading, 0.2 if calm, 0.7 if windy.','0.7 × 0.2 = 0.14 · 0.3 × 0.7 = 0.21 → <mark>calm 0.4 · windy 0.6</mark>'],
 ['Minute 3: predict','Forward again.','windy = 0.4 × 0.2 + 0.6 × 0.7 = <mark>0.5</mark>'],
 ['Minute 3: high','Another high reading.','0.5 × 0.2 = 0.10 · 0.5 × 0.7 = 0.35 → <mark>windy 0.78</mark>'],
];
const W=[0.4,0.2,0.3,0.6,0.5,0.778],lab=['start','min 1','min 2 predicted','min 2','min 3 predicted','min 3'];
function draw(st){
 let h='';for(let i=0;i<=st;i++){const x=20+i*70,hgt=W[i]*150,pred=i===2||i===4;h+=`<rect x="${x}" y="${180-hgt}" width="44" height="${hgt}" rx="5" style="fill:var(--hot);opacity:${pred?0.35:(i===st?1:0.7)}"/><text x="${x+22}" y="${172-hgt}" text-anchor="middle" style="font:700 12px var(--f-mono);fill:var(--ink)">${W[i]}</text><text x="${x+22}" y="198" text-anchor="middle" class="mut" style="font-size:12px">${lab[i].split(' ').slice(0,2).join(' ')}</text>${pred?`<text x="${x+22}" y="210" text-anchor="middle" class="mut" style="font-size:12px">predicted</text>`:''}`}
 h+=`<line x1="14" y1="180" x2="430" y2="180" class="gr"/><text x="14" y="16" class="mut" style="font-size:12px">chance of wind</text>`;
 return h;
}
AM.stepper('fwsteps',{steps:S,draw});
'''

JS_LAB = CORE + r'''
const $=id=>document.getElementById(id),svg=$('hm'),f=AM.fmt;
let o=[0,1,1,0,1,1];
function draw(){
 $('hmbtn').innerHTML=o.map((v,t)=>`<button data-t="${t}" class="${v?'pri':''}" aria-label="Minute ${t+1} reading">${t+1}: ${v?'high':'normal'}</button>`).join('');
 $('hmbtn').querySelectorAll('button').forEach(b=>b.onclick=()=>{o[+b.dataset.t]^=1;draw()});
 const fl=fwd(o),sm=smooth(o),vp=vit(o);
 let h=`<line x1="20" y1="190" x2="370" y2="190" class="gr"/><line x1="20" y1="${190-0.5*160}" x2="370" y2="${190-0.5*160}" class="gr" stroke-dasharray="4 4"/><text x="24" y="${186-0.5*160}" class="mut" style="font-size:12px">0.5</text>`;
 o.forEach((v,t)=>{const x=40+t*56;
  h+=`<rect x="${x}" y="${190-sm[t][1]*160}" width="34" height="${sm[t][1]*160}" rx="4" style="fill:var(--hot);opacity:.25"/>`;
  h+=`<rect x="${x+8}" y="${190-fl[t][1]*160}" width="18" height="${fl[t][1]*160}" rx="3" style="fill:var(--hot)"/>`;
  h+=`<text x="${x+17}" y="${184-Math.max(fl[t][1],sm[t][1])*160}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--ink)">${fl[t][1].toFixed(2)}</text>`;
  h+=`<text x="${x+17}" y="206" text-anchor="middle" class="mut" style="font-size:12px">${v?'high':'norm.'}</text>`;
  h+=`<circle cx="${x+17}" cy="232" r="8" style="fill:${vp[t]?'var(--acc)':'var(--bg)'};stroke:var(--acc);stroke-width:2"/>`});
 h+=`<text x="20" y="14" class="mut" style="font-size:12px">chance of wind each minute</text><text x="20" y="252" class="mut" style="font-size:12px">best path</text>`;
 svg.innerHTML=h;
 $('hmres').innerHTML=`<div><span>Filtered wind now (minute 6)</span><b class="big">${f(fl[5][1],3)}</b></div><div><span>Best path</span><b class="num">${vp.map(s=>s?'W':'C').join(' ')}</b></div><div><span>Smoothed wind at minute 4</span><b class="num">${f(sm[3][1],3)}</b></div>`;
}
draw();
'''

LESSON = dict(
    num=13, slug="13-hmm", stage=2, stage_name="Classical machine learning and probabilistic models", concept="hmm",
    title="Hidden Markov models: filtering and Viterbi", short="Hidden Markov models",
    lede="Is it windy up there? The drone cannot feel the wind, only its battery working harder. You will model a hidden state that changes minute by minute, track it live with predict-and-update, and find the single most likely story with Viterbi.",
    minutes=45, needs="needs Lesson 12",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_LAB],
    notebook="lesson-13-hmm.ipynb",
    nb_intro="Now type it yourself. The notebook runs the wind chain to its long-run mix, filters the six readings step by step, smooths them with the forward-backward algorithm, finds the Viterbi path and checks it against all 64 paths, and simulates a long flight to see how well filtering tracks the real wind.",
    keyterms=[("hidden-markov-model", "hidden Markov model"), ("markov-property", "Markov property"), ("transition-matrix", "transition matrix"), ("emission-probability", "emission probability"), ("filtering", "filtering"), ("forward-algorithm", "forward algorithm"), ("viterbi", "Viterbi algorithm")],
    prev=("Lesson 12 · Bayesian networks", "The network this lesson unrolls over time.", "../12-bayesian-networks/"),
    next=("Lesson 14 · State-space search", "Stage 3 begins: finding a path by searching.", "../14-state-space-search/"),
    next_text="This finishes Stage 2. Next, Stage 3 opens with Lesson 14: state-space search, how an agent finds a path from where it is to where it wants to be.",
    read='<a href="../../sources/#src-slp3">Jurafsky &amp; Martin, Speech and Language Processing</a>, Appendix A, Hidden Markov Models (the forward algorithm and Viterbi, worked on words), and <a href="../../sources/#src-poole">Poole &amp; Mackworth</a>, chapter 9, section 9.6, Sequential Probability Models. Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Markov chains, hidden Markov models, filtering with the forward algorithm, smoothing and Viterbi on one page. Prints on one sheet.",
    key_aria="the belief at time t is proportional to the chance of the reading times the predicted belief",
    key=[(None, "beliefₜ(s)", "Belief now", "after the reading"), ("∝", "P(readingₜ | s)", "Update", "Bayes’ rule"), ("×", "Σ beliefₜ₋₁ P(s | s′)", "Predict", "transitions")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#hidden-markov-model">hidden Markov model</a> has a hidden state that changes by a <a href="../../../glossary/#transition-matrix">transition table</a> and shows itself through an <a href="../../../glossary/#emission-probability">emission table</a>. <a href="../../../glossary/#filtering">Filtering</a> tracks it live; <a href="../../../glossary/#viterbi">Viterbi</a> finds the best whole path.</p>'),
     dict(h="Wind model", body='<table><tr><td>Start</td><td class="eq">calm 0.6, windy 0.4</td></tr><tr><td>Stay</td><td class="eq">calm 0.8, windy 0.7</td></tr><tr><td>High draw</td><td class="eq">0.2 calm, 0.7 windy</td></tr><tr><td>Long run</td><td class="eq">windy 0.2 ÷ 0.5 = 0.4</td></tr></table>'),
     dict(h="Readings N H H N H H", body='<table><tr><td>Filtered wind</td><td class="eq">0.20 0.60 0.78 0.35 0.68 0.80</td></tr><tr><td>Smoothed wind</td><td class="eq">0.36 0.73 0.77 0.55 0.79 0.80</td></tr><tr><td>Viterbi</td><td class="eq">C W W W W W</td></tr><tr><td>Check</td><td>same as trying all 64 paths</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>The Markov property: the present is all you need.</li><li>Predict, then update: a navigator’s dead reckoning, corrected by each landmark.</li><li>Smoothing is hindsight; filtering is live.</li><li>Viterbi is the best single story.</li></ul>'),
     dict(h="Watch out", body='<ul><li>The most likely path can disagree with the most likely state at one minute.</li><li>Rescale or use logs: long products round to zero.</li><li>Unknown tables can be learned (Baum–Welch).</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>A = np.array([[0.8, 0.2], [0.3, 0.7]]); E = np.array([[0.8, 0.2], [0.3, 0.7]])\nb = np.array([0.6, 0.4]) * E[:, obs[0]]; b /= b.sum()\nfor o in obs[1:]:\n    b = (b @ A) * E[:, o]; b /= b.sum()     # predict, update, rescale</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the wind chain, filtering, "
          "smoothing, Viterbi checked against every path, and a long simulated flight. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The model and the long-run mix\n\nStates: 0 = calm, 1 = windy. Readings: 0 = normal draw, 1 = high draw."),
 ("code", "A = np.array([[0.8, 0.2],     # from calm: stay calm, turn windy\n              [0.3, 0.7]])    # from windy: turn calm, stay windy\nE = np.array([[0.8, 0.2],     # calm: normal, high\n              [0.3, 0.7]])    # windy: normal, high\nstart = np.array([0.6, 0.4])\n\np = np.array([1.0, 0.0])      # start fully calm and run the chain\nfor m in range(1, 31):\n    p = p @ A\n    if m in (1, 2, 5, 30):\n        print(f\"after {m:>2} minutes: calm {p[0]:.4f}, windy {p[1]:.4f}\")\nprint(\"long-run windy share 0.2 / (0.2 + 0.3) =\", 0.2 / 0.5)"),
 ("md", "## 2. Filtering: the forward algorithm"),
 ("code", "obs = [0, 1, 1, 0, 1, 1]      # normal, high, high, normal, high, high\nb = start * E[:, obs[0]]\nprint(f\"minute 1: before rescaling {b.round(4)}\", end=\" \")\nb = b / b.sum(); print(\"->\", b.round(4))\nfiltered = [b]\nfor t in range(1, len(obs)):\n    pred = b @ A\n    u = pred * E[:, obs[t]]\n    b = u / u.sum()\n    filtered.append(b)\n    print(f\"minute {t + 1}: predicted {pred.round(4)} | weighted {u.round(4)} | belief {b.round(4)}\")\nfiltered = np.array(filtered)"),
 ("md", "## 3. Smoothing: forward and backward"),
 ("code", "T = len(obs)\nF = np.zeros((T, 2)); B = np.ones((T, 2))\nF[0] = start * E[:, obs[0]]\nfor t in range(1, T):\n    F[t] = (F[t - 1] @ A) * E[:, obs[t]]\nfor t in range(T - 2, -1, -1):\n    B[t] = A @ (E[:, obs[t + 1]] * B[t + 1])\nsmoothed = F * B / (F * B).sum(1, keepdims=True)\nprint(\"chance of wind, filtered:\", filtered[:, 1].round(3))\nprint(\"chance of wind, smoothed:\", smoothed[:, 1].round(3))\nprint(\"chance of all six readings:\", F[-1].sum().round(6))"),
 ("md", "## 4. Viterbi, checked against all 64 paths"),
 ("code", "import itertools\nd = np.log(start * E[:, obs[0]]); back = []\nfor t in range(1, T):\n    scores = d[:, None] + np.log(A)            # scores[from, to]\n    back.append(scores.argmax(0))\n    d = scores.max(0) + np.log(E[:, obs[t]])\npath = [int(d.argmax())]\nfor bp in reversed(back):\n    path.insert(0, int(bp[path[0]]))\nprint(\"Viterbi:\", \" \".join(\"CW\"[s] for s in path))\n\ndef path_prob(s):\n    p = start[s[0]] * E[s[0], obs[0]]\n    for t in range(1, T):\n        p *= A[s[t - 1], s[t]] * E[s[t], obs[t]]\n    return p\nbest = max(itertools.product([0, 1], repeat=T), key=path_prob)\nprint(\"best of all 64:\", \" \".join(\"CW\"[s] for s in best), \"| its chance:\", round(path_prob(best), 6))"),
 ("md", "## 5. A long simulated flight\n\nSimulate 5,000 minutes of hidden wind and battery readings. Compare filtering with judging each minute from its reading alone (Bayes’ rule with the long-run mix, no memory)."),
 ("code", "rng = np.random.default_rng(1)\nn = 5000\ns = [int(rng.random() < start[1])]\nfor t in range(1, n):\n    s.append(int(rng.random() < A[s[-1], 1]))\ns = np.array(s)\no = (rng.random(n) < E[s, 1]).astype(int)\n\nFb = np.zeros((n, 2)); Fb[0] = start * E[:, o[0]]; Fb[0] /= Fb[0].sum()\nfor t in range(1, n):\n    Fb[t] = (Fb[t - 1] @ A) * E[:, o[t]]; Fb[t] /= Fb[t].sum()\nR = start * E[:, o].T; R /= R.sum(1, keepdims=True)      # each reading alone, no memory\n\nidx = np.arange(n)\nfor name, P in [(\"filtering\", Fb), (\"reading alone\", R)]:\n    acc = (P.argmax(1) == s).mean()\n    ce = -np.mean(np.log(P[idx, s]))                       # cross-entropy, Lesson 6\n    print(f\"{name:>13}: right {acc:.3f} of minutes | cross-entropy {ce:.3f} nats\")\nplt.figure(figsize=(7, 2.2)); plt.step(range(100), s[:100], label=\"real wind\"); plt.plot(range(100), Fb[:100, 1], label=\"filtered chance of wind\")\nplt.yticks([0, 0.5, 1], [\"calm\", \"0.5\", \"windy\"]); plt.legend(loc=\"upper right\", fontsize=8); plt.show()"),
 ("md", "With a clue this strong, the best single guess each minute is usually just the reading, so both are right equally often. What filtering adds is better-judged chances: a lower cross-entropy, because it remembers that wind tends to last.\n\n## Try changing this\n\n- Make wind change faster: stay chances 0.5 and 0.5. Does the minute-4 surprise go away?\n- Make the battery a better clue: high draw 0.05 if calm, 0.95 if windy. How do the two compare in section 5 now? Try a weaker clue, 0.35 and 0.6, as well.\n- Add a third hidden state, gusty, with its own row and column."),
]

F = "../lessons/13-hmm/"
TERMS = [
 dict(id="hidden-markov-model", name="Hidden Markov model", also="HMM", defn="A model of a hidden state that changes over time by fixed transition chances and produces observations by emission chances. A Bayesian network repeated at each time step.",
      phys="Calm or windy at altitude, seen only through the drone’s battery draw each minute.", first=(F + "#hidden", "Lesson 13 · 1 A hidden state"), rel=["markov-property", "transition-matrix", "emission-probability", "bayesian-network"]),
 dict(id="markov-property", name="Markov property", also="memorylessness", defn="The next state depends only on the current state, not on how the system got there.",
      phys="Whether the next minute is windy depends on whether this minute is windy, not on the last hour.", first=(F + "#markov", "Lesson 13 · 2 Markov chains"), rel=["transition-matrix", "hidden-markov-model"]),
 dict(id="transition-matrix", name="Transition matrix", also="transition probabilities", defn="A table of the chances of moving from each state to each state in one step; each row adds to 1.",
      phys="Calm stays calm 0.8 and turns windy 0.2; windy stays windy 0.7 and turns calm 0.3.", first=(F + "#markov", "Lesson 13 · 2 Markov chains"), rel=["markov-property", "matrix"]),
 dict(id="emission-probability", name="Emission probability", also="observation model, likelihood", defn="The chance of each observation given the hidden state.",
      phys="High battery draw: 0.2 in calm air, 0.7 in wind.", first=(F + "#hmm", "Lesson 13 · 3 Adding clues"), rel=["hidden-markov-model", "conditional-probability"]),
 dict(id="filtering", name="Filtering", also="state estimation, belief update", defn="Working out the chance of each hidden state now, from the observations so far, by repeating predict and update.",
      phys="After normal, high, high: 78% chance it is windy right now.", first=(F + "#hmm", "Lesson 13 · 3 Adding clues"), rel=["forward-algorithm", "bayes-rule"]),
 dict(id="forward-algorithm", name="Forward algorithm", also="forward pass, recursive Bayesian filter", defn="Filtering by pushing the belief forward with the transitions, weighing it by the new observation’s chance, and rescaling, one step at a time.",
      phys="Minute 2: predict windy 0.3, weigh by a high reading, rescale to windy 0.6.", first=(F + "#filter", "Lesson 13 · 4 Filtering"), rel=["filtering", "viterbi"]),
 dict(id="viterbi", name="Viterbi algorithm", also="most likely path, dynamic programming decoding", defn="Finding the single most likely sequence of hidden states by keeping, at each step, only the best path ending in each state.",
      phys="Calm, windy, windy, windy, windy, windy for the six readings, the same as trying all 64 paths.", first=(F + "#hmm", "Lesson 13 · 3 Adding clues"), rel=["forward-algorithm", "hidden-markov-model"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l13_yt.py"))
