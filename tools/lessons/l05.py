"""Lesson 5 · Probability, distributions and Bayes' rule. Numbers recomputed in the notebook."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="chance", toc="Chance", h2="Chance is a fraction", body=f'''
  <p>Roll a fair die. Six faces can land up, all equally likely, and one of them is a 6. So the chance of a 6 is <b>1 out of 6</b>: 1/6 ≈ 0.167, or about 17%.</p>
  <p>A <a href="{G}probability">probability</a> is always a number from 0 to 1: 0 means it never happens, 1 means it always does. When all outcomes are equally likely:</p>
  <div class="eq">P(event) = (number of ways it can happen) ÷ (number of possible outcomes)</div>
  <p>The chance that something does <b>not</b> happen is 1 minus the chance that it does. P(not a 6) = 1 − 1/6 = 5/6. This “complement” trick saves a lot of counting.</p>
  <div class="note"><p><b>What a probability means in the real world:</b> how often something happens over many tries. A forecast of 70% rain means: on many days that look like today, it rained on about 7 out of 10. It is a statement about your knowledge, not a promise about one day.</p></div>'''))

S.append(dict(id="combine", toc="And, or", h2="Combining events: and, or", body=f'''
  <div class="cols">
   <div><h3>Or: add, then remove the overlap</h3><p>On one die, what is the chance of “even” or “more than 4”? Even is {{2, 4, 6}}, more than 4 is {{5, 6}}. The 6 is in both, so count it once: {{2, 4, 5, 6}} is 4 faces out of 6.</p><div class="eq">P(A or B) = P(A) + P(B) − P(A and B)</div><p>3/6 + 2/6 − 1/6 = 4/6.</p></div>
   <div><h3>And: multiply, if they do not affect each other</h3><p>Two coin flips. Heads on the first does not change the second, so they are <a href="{G}independent">independent</a>. P(heads and heads) = 1/2 × 1/2 = 1/4.</p><div class="eq">P(A and B) = P(A) × P(B), if independent</div><p>If 2% of boards are faulty, two faulty boards picked at random in a row: 0.02 × 0.02 = 0.0004.</p></div>
  </div>
  {quizbox("q1")}'''))

S.append(dict(id="conditional", toc="Given that", h2="“Given that”: conditional probability", body=f'''
  <p>A factory tests 1,000 circuit boards. 2% are faulty: 20 boards. The tester catches 95% of faulty boards, but it also raises a false alarm on 5% of good ones. Count each group:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:600px"><thead><tr><th></th><th>alarm</th><th>no alarm</th><th>total</th></tr></thead><tbody>
   <tr><th>faulty</th><td>19</td><td>1</td><td>20</td></tr><tr><th>good</th><td>49</td><td>931</td><td>980</td></tr><tr><th>total</th><td>68</td><td>932</td><td>1,000</td></tr></tbody></table></div>
  <p>The <a href="{G}conditional-probability">conditional probability</a> P(A | B), read “A given B”, means: <b>look only at the cases where B happened</b>, and ask how many of them have A.</p>
  <ul class="work"><li>P(alarm | faulty) = 19 ÷ 20 = 0.95: among faulty boards, the tester catches 95%.</li><li>P(faulty | alarm) = 19 ÷ 68 ≈ 0.28: among boards that raised an alarm, only 28% are really faulty.</li></ul>
  <p>Those are very different numbers. Mixing them up is one of the most common mistakes people make with probability, in factories, courtrooms and hospitals alike.</p>'''))

STEP = stepper_html("bysteps", "Worked example: why an alarm means only 28%",
    "Each dot is one of 1,000 boards. Press Play, or use Back and Next.", "Step-through of Bayes’ rule with 1,000 boards", "0 0 440 250")
S.append(dict(id="bayes", toc="Bayes’ rule", h2="Bayes’ rule: turning the question around", body=f'''
  <p>The tester’s maker tells you P(alarm | faulty). What you want on the factory floor is P(faulty | alarm). <a href="{G}bayes-rule">Bayes’ rule</a> turns one into the other, and the 1,000 boards show why it works.</p>
  {STEP}
  <h3 class="fh">Now the same thing as a formula</h3>
  <div class="eq">P(faulty | alarm) = P(alarm | faulty) × P(faulty) ÷ P(alarm)</div>
  <p>= 0.95 × 0.02 ÷ 0.068 = 0.019 ÷ 0.068 ≈ 0.279. P(alarm) = 0.068 is all the alarms: true ones (0.95 × 0.02 = 0.019) plus false ones (0.05 × 0.98 = 0.049).</p>
  <h3 class="fh">Try it: change the factory</h3>
  <div class="lab2">
   <svg id="bgrid" class="fig2" viewBox="0 0 400 260" role="img" aria-label="1,000 boards as dots, coloured by faulty and alarm"></svg>
   <div>
    <div class="ctl"><label for="bb">Faulty boards</label><input id="bb" type="range" min="0.5" max="20" step="0.5" value="2"><output id="bbo">2%</output></div>
    <div class="ctl"><label for="bs">Catches faulty</label><input id="bs" type="range" min="50" max="100" step="1" value="95"><output id="bso">95%</output></div>
    <div class="ctl"><label for="bf">False alarms</label><input id="bf" type="range" min="0" max="20" step="0.5" value="5"><output id="bfo">5%</output></div>
    <div class="res" id="bres" aria-live="polite"></div>
   </div>
  </div>
  <p>Drag “False alarms” down to 1% and an alarm becomes far more trustworthy. When the thing you look for is rare, even a good test is wrong most of the time it fires. That is why a spam filter or a fault detector is judged on more than one number (Lesson 9).</p>
  {quizbox("q2")}'''))

S.append(dict(id="distribution", toc="Distributions", h2="Random variables and distributions", body=f'''
  <p>Roll two dice and add them. The total is a <a href="{G}random-variable">random variable</a>: a number that comes out of a chance process. Its <a href="{G}distribution">distribution</a> lists every value it can take and how likely each is.</p>
  <p>There are 6 × 6 = 36 equally likely pairs. A total of 2 needs (1, 1): 1 way, 1/36. A total of 7 can be made 6 ways, (1,6), (2,5), (3,4), (4,3), (5,2), (6,1): 6/36 = 1/6, the most likely total. The probabilities of all values add up to 1.</p>
  <div class="lab2">
   <svg id="dice" class="fig2" viewBox="0 0 400 240" role="img" aria-label="Bars for the exact chance of each total, and dots for the share in your rolls"></svg>
   <div>
    <div class="btns"><button id="r10" class="am-btn pri">Roll 10 times</button><button id="r1000">Roll 1,000 times</button><button id="r0">Clear</button></div>
    <div class="res" id="dres" aria-live="polite"></div>
    <p class="small">Bars: the exact chance. Dots: the share of each total in your rolls. With more rolls the dots settle on the bars.</p>
   </div>
  </div>'''))

S.append(dict(id="mean", toc="Mean and spread", h2="The average you expect, and how far results spread", body=f'''
  <div class="cols">
   <div><h3>Expected value</h3><p>The <a href="{G}expected-value">expected value</a> is the long-run average: each value times its probability, added up. One die: (1 + 2 + 3 + 4 + 5 + 6) × 1/6 = 3.5. You never roll 3.5, but over many rolls the average heads there. Two dice: 7.</p><div class="eq">E[X] = Σ value × probability</div></div>
   <div><h3>Variance and standard deviation</h3><p>How far results usually land from the average. <a href="{G}variance">Variance</a> is the expected squared distance from the mean; the standard deviation σ (sigma) is its square root, back in the original units. One die: variance 35/12 ≈ 2.92, σ ≈ 1.71.</p><div class="eq">Var(X) = E[(X − E[X])²], σ = √Var</div></div>
  </div>
  <div class="note"><p><b>Physically:</b> the expected value is where the readings cluster; σ is the noise. Two voltage sensors can both average 5.0 V, but one with σ = 0.01 V is a far better sensor than one with σ = 0.2 V.</p></div>
  {quizbox("q3")}'''))

S.append(dict(id="gaussian", toc="The bell curve", h2="The bell curve", body=f'''
  <p>Add up many small, independent nudges, such as thermal noise in a sensor or tiny errors in a measurement, and the result almost always follows the same bell shape: the <a href="{G}normal-distribution">normal (Gaussian) distribution</a>. It is described by just two numbers, the mean μ (where the peak is) and the standard deviation σ (how wide it is).</p>
  <div class="lab2">
   <svg id="bell" class="fig2" viewBox="0 0 400 220" role="img" aria-label="A bell curve with the areas within one and two standard deviations shaded"></svg>
   <div>
    <div class="ctl"><label for="gm">Mean μ (V)</label><input id="gm" type="range" min="4.6" max="5.4" step="0.05" value="5"><output id="gmo">5.00</output></div>
    <div class="ctl"><label for="gs">Spread σ (V)</label><input id="gs" type="range" min="0.05" max="0.3" step="0.05" value="0.1"><output id="gso">0.10</output></div>
    <p class="small" id="gtxt"></p>
   </div>
  </div>
  <p>A rule worth remembering: about <b>68%</b> of readings fall within 1σ of the mean, and about <b>95%</b> within 2σ. A 5.0 V supply with σ = 0.1 V reads between 4.8 and 5.2 V about 95% of the time; a reading of 5.5 V, five σ away, almost never happens by chance and points to a fault.</p>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where probability works every day", body=f'''
  <div class="ex">
   <div><h3>Language models</h3><p>At each step an LLM gives a probability to every possible next word piece, then picks one. Temperature (Stage 6) sharpens or flattens that distribution.</p></div>
   <div><h3>Spam filters and fault detectors</h3><p>They report P(spam | these words) or P(fault | these readings). Bayes’ rule is why a rare problem needs a very low false-alarm rate.</p></div>
   <div><h3>Sensor fusion</h3><p>A drone combines a noisy GPS and a noisy accelerometer by weighting each by how much it can be trusted, which is a calculation with distributions (Kalman filter, Stage 8).</p></div>
   <div><h3>Quality control</h3><p>Measure 50 resistors, find the mean and σ, and you can predict how many in a batch of 10,000 will be out of tolerance.</p></div>
   <div><h3>Loss functions</h3><p>Lesson 6 turns probabilities into a loss, cross-entropy, which is how classifiers and language models are trained.</p></div>
  </div>'''))

S.append(dict(id="why", toc="Why Bayes", num=False, fold=True, h2="Why Bayes’ rule is true", body='''
  <p>The product rule for “and” works for any two events, independent or not: P(A and B) = P(A | B) × P(B) = P(B | A) × P(A). Both sides count the same group, the boards that are faulty and raised an alarm (19 of 1,000). Set the two equal and divide by P(B):</p>
  <div class="eq">P(A | B) = P(B | A) × P(A) ÷ P(B)</div>
  <p>That is the whole rule. In the factory: P(faulty and alarm) = 0.95 × 0.02 = 0.019 = P(faulty | alarm) × 0.068, so P(faulty | alarm) = 0.019 ÷ 0.068. Chapter 6.3 of the free MML book has the general version.</p>'''))

ROUTE = [("Count chances", "Sections 1–2 · fractions, and, or", ["chance", "combine"]),
         ("Given that", "Sections 3–4 · conditional probability and Bayes’ rule", ["conditional", "bayes"]),
         ("Distributions", "Sections 5–7 · dice totals, mean, spread, the bell curve", ["distribution", "mean", "gaussian"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A bag has 3 red and 7 blue marbles. P(red) is…", ["3/7", "0.3", "0.7", "3"], 1, "3 red out of 10 marbles: 3/10 = 0.3.",
   ["That divides by the blue ones. Divide by all 10 marbles.", None, "That is P(blue).", "A probability is never more than 1."]],
  ["P(a 6) on one die is 1/6. P(at least one 6) on two dice is…", ["12/36", "11/36", "1/36", "1/6"], 1, "Complement: P(no 6 on both) = 5/6 × 5/6 = 25/36, so 1 − 25/36 = 11/36.",
   ["Adding 6/36 + 6/36 counts (6, 6) twice. Use the complement.", None, "That is P(both are 6).", "Two dice give more chances than one."]],
 ],
 "q2": [
  ["Of 1,000 boards, 68 raise an alarm and 19 of those are faulty. P(faulty | alarm) is…", ["19/20", "19/68", "68/1,000", "19/1,000"], 1, "Look only at the 68 alarms: 19 of them are faulty.",
   ["That is P(alarm | faulty): among faulty boards.", None, "That is P(alarm).", "That is P(faulty and alarm) among all boards."]],
  ["A test catches 99% of a rare fault (1 in 1,000) and false-alarms on 1% of good units. An alarm means the fault is…", ["about 99% likely", "about 9% likely", "about 50% likely", "certain"], 1, "Per 100,000 units: 99 true alarms, 999 false ones; 99 ÷ 1,098 ≈ 9%.",
   ["99% is P(alarm | fault). The fault is rare, so false alarms outnumber true ones.", None, "Count both kinds of alarm: 99 true against 999 false.", "Tests that false-alarm are never certain."]],
 ],
 "q3": [
  ["The expected value of one fair die is…", ["2.5", "3.5", "6", "21"], 1, "(1 + 2 + 3 + 4 + 5 + 6) ÷ 6 = 21 ÷ 6 = 3.5.",
   ["Close, but the six faces average 3.5.", None, "That is the largest face.", "21 is the sum of the faces; divide by 6."]],
  ["Two sensors both average 5.0 V; A has σ = 0.01 V and B has σ = 0.2 V. Which is less noisy?", ["A", "B", "The same", "Cannot tell"], 0, "Smaller σ means readings stay closer to the average.",
   [None, "Larger σ is more spread, more noise.", "The averages match, the spreads do not.", "σ tells you exactly this."]],
 ],
 "final": [
  ["P(not raining) is 0.3. P(raining) is…", ["0.3", "0.7", "1.3", "0"], 1, "Complement: 1 − 0.3 = 0.7.",
   ["That is the chance of no rain.", None, "Probabilities cannot be above 1.", "Something has a chance unless its complement is 1."]],
  ["Two independent events each have probability 0.5. P(both) is…", ["1", "0.25", "0.5", "0.75"], 1, "Independent: multiply. 0.5 × 0.5 = 0.25.",
   ["That adds them.", None, "Both together is less likely than either alone.", "0.75 is P(at least one), not both."]],
  ["P(alarm | faulty) = 0.95 tells you…", ["Of faulty boards, 95% raise an alarm", "Of alarms raised, 95% are on faulty boards", "95% of all boards made are faulty", "The test is right 95% of the time overall"], 0, "The part after the bar is the group you look inside: faulty boards.",
   [None, "That is P(faulty | alarm), which was only 28% here.", "Only 2% were faulty.", "Overall accuracy also depends on the good boards."]],
  ["Why is P(faulty | alarm) only 28% when the test catches 95%?", ["Faulty boards are rare", "The test is broken on some boards", "Bayes’ rule is only approximate", "Because 95% was rounded down"], 0, "Faulty boards are rare, so false alarms on the many good boards outnumber true ones: 49 false alarms against 19 true.",
   [None, "The test works as described; the base rate is the cause.", "Bayes’ rule is exact.", "Rounding changes nothing here."]],
  ["The most likely total of two dice is…", ["12", "7", "6", "2"], 1, "6 of the 36 pairs make 7.",
   ["Only (6, 6) makes 12: 1/36.", None, "6 can be made 5 ways; 7 has 6.", "Only (1, 1) makes 2."]],
  ["About what share of normal readings fall within 2σ of the mean?", ["50%", "68%", "95%", "100%"], 2, "About 95% within 2σ; about 68% within 1σ.",
   ["Half fall above the mean, but within 2σ is far more.", "68% is within 1σ.", None, "A few always land further out."]],
  ["A supply is 5.0 V with σ = 0.1 V. A reading of 5.5 V is…", ["normal for a 5 V supply", "5σ away, so not chance", "2σ away: borderline", "impossible for this supply"], 1, "(5.5 − 5.0) ÷ 0.1 = 5σ, far outside the 95% band: almost certainly not chance.",
   ["Normal readings stay near 4.8 to 5.2 V.", None, "2σ would be 5.2 V.", "Not impossible, just very unlikely by chance: look for a fault."]],
  ["An LLM gives the next word “rain” 0.6, “sun” 0.3, “snow” 0.1. These form…", ["one distribution: they add to 1", "three separate guesses, one per word", "a loss to minimise", "a gradient for training"], 0, "Every possible next word gets a probability, and they add to 1.",
   [None, "They are one distribution over all options.", "Lesson 6 turns these into a loss.", "No slopes here, just chances."]],
 ],
}

JS_STEP = r'''
const S=[
 ['1,000 boards','Each dot is one board.','1,000 boards'],
 ['2% are faulty','20 boards are faulty (red), 980 are good.','faulty: 1,000 × 0.02 = <mark>20</mark>'],
 ['True alarms','The tester catches 95% of the faulty ones: 19 alarms.','19 = 20 × 0.95'],
 ['False alarms','It also alarms on 5% of the good ones: 49.','49 = 980 × 0.05'],
 ['Only the alarms','Keep only the boards that raised an alarm: 19 + 49 = 68.','alarms: 19 + 49 = <mark>68</mark>'],
 ['The answer','Of the 68 alarms, 19 are really faulty.','P(faulty | alarm) = 19 ÷ 68 ≈ <mark>0.28</mark>'],
];
function draw(st){
 let h='';const cols=50,sz=7.4;
 for(let i=0;i<1000;i++){const r=Math.floor(i/cols),c=i%cols,x=20+c*sz,y=14+r*sz*1.2;
  const faulty=i<20,alarm=(i<19)||(i>=20&&i<69);
  let cls='mut',op=.35;
  if(st>=1&&faulty){cls='fhot';op=1}
  if(st>=2&&i<19){cls='fhot';op=1}
  if(st>=3&&i>=20&&i<69){cls='facc';op=1}
  if(st>=4&&!alarm)op=.08;
  h+=`<circle cx="${x+3}" cy="${y+3}" r="2.6" class="${cls}" style="opacity:${op}${cls==='mut'?';fill:var(--mute)':''}"/>`;
  if(st>=2&&st<4&&i<19)h+=`<circle cx="${x+3}" cy="${y+3}" r="3.6" fill="none" class="ink" stroke-width="1"/>`;}
 if(st>=4)h+=`<text x="20" y="240" style="font:600 13px var(--f-body)"><tspan class="fhot">● 19 faulty with alarm</tspan>  <tspan class="facc">● 49 good with alarm</tspan></text>`;
 return h;
}
AM.stepper('bysteps',{steps:S,draw});
'''

JS_BAYES = r'''
const $=id=>document.getElementById(id),svg=$('bgrid'),f=AM.fmt;
function upd(){
 const b=+$('bb').value/100,s=+$('bs').value/100,fa=+$('bf').value/100;
 $('bbo').textContent=$('bb').value+'%';$('bso').textContent=$('bs').value+'%';$('bfo').textContent=$('bf').value+'%';
 const nf=Math.round(1000*b),tp=Math.round(nf*s),fp=Math.round((1000-nf)*fa);
 let h='';const cols=50,sz=7.6;
 for(let i=0;i<1000;i++){const r=Math.floor(i/cols),c=i%cols,x=10+c*sz,y=10+r*sz*1.18;
  let cls='',st='fill:var(--mute);opacity:.18';
  if(i<tp){cls='fhot';st=''}else if(i<nf){cls='fhot';st='opacity:.35'}else if(i<nf+fp){cls='facc';st=''}
  h+=`<circle cx="${x+3}" cy="${y+3}" r="2.6" class="${cls}" style="${st}"/>`;}
 svg.innerHTML=h;
 const p=(tp+fp)?tp/(tp+fp):0;
 $('bres').innerHTML=`<div><span style="color:var(--hot)">Faulty with alarm</span><b class="big">${tp}</b></div><div><span style="color:var(--acc)">Good with false alarm</span><b class="big">${fp}</b></div><div><span>P(faulty | alarm)</span><b class="big">${f(p,2)}</b><span class="num">${tp} ÷ (${tp} + ${fp})</span></div>`;
}
AM.sliders(['bb','bs','bf'],upd);
'''

JS_DICE = r'''
const $=id=>document.getElementById(id),svg=$('dice'),f=AM.fmt;
const exact=[1,2,3,4,5,6,5,4,3,2,1].map(n=>n/36);let counts=Array(11).fill(0),n=0;
const X=t=>30+(t-2)*33,Y=p=>210-p*1000;
function draw(){
 let h='';[0,0.05,0.1,0.15].forEach(p=>h+=`<line x1="20" y1="${Y(p)}" x2="395" y2="${Y(p)}" class="gr"/><text x="18" y="${Y(p)+4}" text-anchor="end" class="mut" style="font-size:12px">${p}</text>`);
 exact.forEach((p,i)=>{h+=`<rect x="${X(i+2)-11}" y="${Y(p)}" width="22" height="${210-Y(p)}" rx="3" style="fill:var(--acc-soft);stroke:var(--acc)"/><text x="${X(i+2)}" y="228" text-anchor="middle" class="mut" style="font-size:12px">${i+2}</text>`;
  if(n)h+=`<circle cx="${X(i+2)}" cy="${Y(Math.min(0.2,counts[i]/n))}" r="5" class="fhot"/>`});
 svg.innerHTML=h;
 const mean=n?counts.reduce((s,c,i)=>s+c*(i+2),0)/n:0;
 $('dres').innerHTML=`<div><span>Rolls so far</span><b class="big">${n.toLocaleString()}</b></div><div><span>Share of 7s (exact 0.167)</span><b class="big">${n?f(counts[5]/n,3):'–'}</b></div><div><span>Average total (expected 7)</span><b class="big">${n?f(mean,2):'–'}</b></div>`;
}
function roll(k){for(let i=0;i<k;i++){const t=1+Math.floor(Math.random()*6)+1+Math.floor(Math.random()*6);counts[t-2]++;n++}draw()}
$('r10').onclick=()=>roll(10);$('r1000').onclick=()=>roll(1000);$('r0').onclick=()=>{counts.fill(0);n=0;draw()};draw();
'''

JS_BELL = r'''
const $=id=>document.getElementById(id),svg=$('bell'),f=AM.fmt;
const X=v=>20+(v-4)*180,pdf=(x,m,s)=>Math.exp(-0.5*((x-m)/s)**2)/(s*Math.sqrt(2*Math.PI));
function upd(){
 const m=+$('gm').value,s=+$('gs').value;$('gmo').textContent=m.toFixed(2);$('gso').textContent=s.toFixed(2);
 const top=pdf(m,m,0.05),Y=p=>190-p/top*160;
 const area=(a,b)=>{let d=`M${X(a)} 190`;for(let x=a;x<=b+1e-9;x+=0.005)d+=`L${X(x).toFixed(1)} ${Y(pdf(x,m,s)).toFixed(1)}`;return d+`L${X(b)} 190Z`};
 let h='';for(let v=4;v<=6.01;v+=0.5)h+=`<line x1="${X(v)}" y1="20" x2="${X(v)}" y2="190" class="gr"/><text x="${X(v)}" y="208" text-anchor="middle" class="mut" style="font-size:12px">${v.toFixed(1)} V</text>`;
 h+=`<path d="${area(Math.max(4,m-2*s),Math.min(6,m+2*s))}" style="fill:var(--acc-soft)"/><path d="${area(Math.max(4,m-s),Math.min(6,m+s))}" style="fill:var(--acc);opacity:.35"/>`;
 let c='';for(let x=4;x<=6;x+=0.005)c+=(c?'L':'M')+X(x).toFixed(1)+' '+Y(pdf(x,m,s)).toFixed(1);
 h+=`<path d="${c}" fill="none" class="acc" stroke-width="2.5"/><line x1="${X(m)}" y1="20" x2="${X(m)}" y2="190" class="ink" stroke-dasharray="4 3"/>`;
 svg.innerHTML=h;
 $('gtxt').textContent=`Dark band: ${f(m-s,2)} to ${f(m+s,2)} V, about 68% of readings. Light band: ${f(m-2*s,2)} to ${f(m+2*s,2)} V, about 95%.`;
}
AM.sliders(['gm','gs'],upd);
'''

LESSON = dict(
    num=5, slug="05-probability", stage=1, stage_name="Math foundations", concept="prob",
    title="Probability, distributions and Bayes’ rule", short="Probability",
    lede="How sure should you be that a board is faulty when the tester beeps? You will count chances with dice and circuit boards, turn a question around with Bayes’ rule, and see why noisy readings form a bell curve.",
    minutes=50, needs="school maths is enough",
    sections=S, route=ROUTE, quiz=QUIZ, js=[JS_STEP, JS_BAYES, JS_DICE, JS_BELL],
    notebook="lesson-05-probability.ipynb",
    nb_intro="Now type it yourself. The notebook counts dice outcomes exactly, simulates the 1,000-board factory to check Bayes’ rule, rolls two dice thousands of times, computes means and spreads, and samples a noisy sensor to test the 68–95 rule.",
    keyterms=[("probability", "probability"), ("independent", "independent"), ("conditional-probability", "conditional probability"), ("bayes-rule", "Bayes’ rule"), ("random-variable", "random variable"), ("distribution", "distribution"), ("expected-value", "expected value"), ("variance", "variance"), ("normal-distribution", "normal distribution")],
    prev=("Lesson 4 · Gradient descent", "How a model learns from its loss.", "../04-gradient-descent/"),
    next=("Lesson 6 · Information", "Surprise, entropy and the loss behind classifiers.", "../06-information/"),
    next_text="Next, Lesson 6: information, where probabilities become surprise, entropy and the cross-entropy loss that trains classifiers and language models.",
    read='<a href="../../sources/#src-mml">Mathematics for Machine Learning</a>, chapter 6, sections 6.1 to 6.5 (probability spaces, sum and product rules, Bayes’ theorem, summary statistics, the Gaussian). Free; read it after the lesson.',
)

CHEAT = dict(
    lede="Chance, and/or, conditional probability, Bayes’ rule, distributions, mean, spread and the bell curve on one page. Prints on one sheet.",
    key_aria="P of A given B equals P of B given A times P of A divided by P of B",
    key=[(None, "P(A|B)", "What you want", "A among the cases with B"), ("=", "P(B|A) P(A)", "What you know", "the test’s rate times the base rate"), ("÷", "P(B)", "All the B cases", "true plus false alarms")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#probability">probability</a> is a fraction from 0 to 1: how often something happens over many tries. <a href="../../../glossary/#conditional-probability">P(A | B)</a> looks only at the cases where B happened. <a href="../../../glossary/#bayes-rule">Bayes’ rule</a> turns P(B | A) into P(A | B), and rare events make that matter a lot.</p>'),
     dict(h="Rules", body='<table><tr><td>Equally likely</td><td class="eq">ways ÷ outcomes</td></tr><tr><td>Not</td><td class="eq">P(not A) = 1 − P(A)</td></tr><tr><td>Or</td><td class="eq">P(A) + P(B) − P(A and B)</td></tr><tr><td>And</td><td class="eq">P(A|B) P(B); = P(A)P(B) if independent</td></tr><tr><td>Bayes</td><td class="eq">P(A|B) = P(B|A) P(A) / P(B)</td></tr></table>'),
     dict(h="Factory example", body='<table><tr><td>Boards</td><td>1,000, 2% faulty → 20</td></tr><tr><td>True alarms</td><td class="eq">20 × 0.95 = 19</td></tr><tr><td>False alarms</td><td class="eq">980 × 0.05 = 49</td></tr><tr><td>P(faulty | alarm)</td><td class="eq">19 / 68 ≈ 0.28</td></tr><tr><td>P(alarm | faulty)</td><td class="eq">19 / 20 = 0.95</td></tr></table>'),
     dict(h="Distributions", body='<table><tr><td>Two dice</td><td>7 most likely, 6/36; 2 and 12 are 1/36</td></tr><tr><td>Expected value</td><td class="eq">E[X] = Σ x P(x); one die 3.5</td></tr><tr><td>Variance</td><td class="eq">E[(X − E[X])²]; one die 2.92</td></tr><tr><td>Std dev σ</td><td class="eq">√variance; one die 1.71</td></tr><tr><td>Normal</td><td>68% within 1σ, 95% within 2σ</td></tr></table>'),
     dict(h="What it means physically", body='<ul><li>70% rain: on many days like today, it rained on about 7 in 10.</li><li>A rare fault needs a very low false-alarm rate.</li><li>σ is a sensor’s noise; 5σ away is almost never chance.</li><li>An LLM picks its next word from a distribution.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>rng = np.random.default_rng(0)\nfaulty = rng.random(100_000) &lt; 0.02\nalarm = np.where(faulty, rng.random(100_000) &lt; 0.95, rng.random(100_000) &lt; 0.05)\nfaulty[alarm].mean()      # ≈ 0.28 = P(faulty | alarm)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: chances as fractions, "
          "and/or, conditional probability, Bayes’ rule, distributions, mean and spread, and the bell curve. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Chance is a fraction\n\nExact fractions with Python's `fractions` module."),
 ("code", "from fractions import Fraction as F\nfaces = range(1, 7)\nprint(\"P(6) =\", F(1, 6), \"=\", round(1 / 6, 3))\nprint(\"P(not 6) =\", 1 - F(1, 6))"),
 ("md", "## 2. And, or"),
 ("code", "even = {2, 4, 6}; big = {5, 6}\nprint(\"P(even or >4) =\", F(len(even | big), 6), \"=\", F(3, 6) + F(2, 6) - F(len(even & big), 6))\nprint(\"P(heads and heads) =\", F(1, 2) * F(1, 2))\nprint(\"two faulty boards in a row:\", 0.02 * 0.02)\nprint(\"P(at least one 6 in two dice) =\", 1 - F(5, 6) ** 2)"),
 ("md", "## 3 and 4. The factory: conditional probability and Bayes' rule\n\nFirst the exact counts for 1,000 boards, then a simulation of 100,000 boards to check them."),
 ("code", "boards, rate, catch, false_alarm = 1000, 0.02, 0.95, 0.05\nfaulty = boards * rate\ntrue_alarms = faulty * catch\nfalse_alarms = (boards - faulty) * false_alarm\nprint(f\"faulty {faulty:.0f}, true alarms {true_alarms:.0f}, false alarms {false_alarms:.0f}\")\nprint(f\"P(faulty | alarm) = {true_alarms:.0f} / {true_alarms + false_alarms:.0f} = {true_alarms / (true_alarms + false_alarms):.3f}\")\nprint(\"Bayes:\", round(catch * rate / (catch * rate + false_alarm * (1 - rate)), 3))\n\nrng = np.random.default_rng(0)\nn = 100_000\nis_faulty = rng.random(n) < rate\nalarm = np.where(is_faulty, rng.random(n) < catch, rng.random(n) < false_alarm)\nprint(\"simulated P(faulty | alarm):\", round(is_faulty[alarm].mean(), 3))\nprint(\"simulated P(alarm | faulty):\", round(alarm[is_faulty].mean(), 3))"),
 ("code", "def bayes(faulty_pct=2.0, catch_pct=95, false_pct=5.0):\n    r, c, fa = faulty_pct / 100, catch_pct / 100, false_pct / 100\n    p = c * r / (c * r + fa * (1 - r))\n    print(f\"P(faulty | alarm) = {p:.3f}\")\n\nwidgets.interact(bayes, faulty_pct=(0.5, 20, 0.5), catch_pct=(50, 100), false_pct=(0, 20, 0.5));"),
 ("md", "## 5. The distribution of two dice"),
 ("code", "import itertools\ntotals = [a + b for a, b in itertools.product(range(1, 7), repeat=2)]\nexact = {t: F(totals.count(t), 36) for t in range(2, 13)}\nprint(exact)\nprint(\"they add up to\", sum(exact.values()))\n\nrolls = rng.integers(1, 7, size=(10_000, 2)).sum(axis=1)\nshares = [np.mean(rolls == t) for t in range(2, 13)]\nplt.figure(figsize=(5, 3))\nplt.bar(range(2, 13), [float(v) for v in exact.values()], alpha=.35, label=\"exact\")\nplt.plot(range(2, 13), shares, \"o\", color=\"crimson\", label=\"10,000 rolls\")\nplt.xticks(range(2, 13)); plt.legend(); plt.show()"),
 ("md", "## 6. Expected value and spread"),
 ("code", "die = np.arange(1, 7)\nmean = die.mean()\nvar = np.mean((die - mean) ** 2)\nprint(\"one die: E =\", mean, \"| variance =\", round(var, 3), \"=\", F(35, 12), \"| sigma =\", round(np.sqrt(var), 3))\nprint(\"two dice: E =\", np.mean(totals), \"| from 10,000 rolls:\", round(rolls.mean(), 3))"),
 ("md", "## 7. The bell curve: a noisy 5 V supply\n\nSample 100,000 readings with mean 5.0 V and σ = 0.1 V and check the 68–95 rule."),
 ("code", "readings = rng.normal(5.0, 0.1, size=100_000)\nprint(\"within 1 sigma:\", round(np.mean(np.abs(readings - 5) < 0.1), 3))\nprint(\"within 2 sigma:\", round(np.mean(np.abs(readings - 5) < 0.2), 3))\nprint(\"readings at 5.5 V or more:\", np.sum(readings >= 5.5), \"of\", len(readings))\nplt.figure(figsize=(5, 3)); plt.hist(readings, bins=80, density=True, alpha=.6); plt.xlabel(\"volts\"); plt.show()"),
 ("md", "## Try changing this\n\n- In section 3, set the false-alarm rate to 0.01. What happens to P(faulty | alarm)?\n- In section 5, roll three dice. Which total is most likely now?\n- In section 7, change σ to 0.2. Where do 95% of the readings fall?"),
]

F = "../lessons/05-probability/"
TERMS = [
 dict(id="probability", name="Probability", also="chance, P(A)", defn="A number from 0 (never) to 1 (always) for how likely an event is. With equally likely outcomes: ways it can happen ÷ possible outcomes.",
      phys="How often something happens over many tries: a 70% rain forecast means it rained on about 7 in 10 days like this one.", first=(F + "#chance", "Lesson 5 · 1 Chance"), rel=["conditional-probability", "distribution"]),
 dict(id="independent", name="Independent events", also="independence", defn="Two events are independent when one happening does not change the chance of the other. Then P(A and B) = P(A) × P(B).",
      phys="Two coin flips, or two boards picked at random from a large batch.", first=(F + "#combine", "Lesson 5 · 2 And, or"), rel=["probability"]),
 dict(id="conditional-probability", name="Conditional probability", also="P(A | B), A given B", defn="The chance of A looking only at the cases where B happened: P(A | B) = P(A and B) ÷ P(B).",
      phys="Among boards that raised an alarm, how many are faulty. Not the same as how many faulty boards raise an alarm.", first=(F + "#conditional", "Lesson 5 · 3 Given that"), rel=["bayes-rule", "probability"]),
 dict(id="bayes-rule", name="Bayes’ rule", also="Bayes’ theorem", defn="P(A | B) = P(B | A) × P(A) ÷ P(B): turns the rate a test or model gives into the chance you actually want.",
      phys="Why a beep from a 95%-accurate tester means only a 28% chance of a fault when faults are rare: false alarms on the many good boards outnumber true ones.", first=(F + "#bayes", "Lesson 5 · 4 Bayes’ rule"), rel=["conditional-probability"]),
 dict(id="random-variable", name="Random variable", also="RV", defn="A number produced by a chance process, such as the total of two dice or a sensor reading.",
      phys="Any measurement with noise in it.", first=(F + "#distribution", "Lesson 5 · 5 Distributions"), rel=["distribution", "expected-value"]),
 dict(id="distribution", name="Probability distribution", also="distribution", defn="The list of every value a random variable can take with the probability of each; the probabilities add up to 1.",
      phys="Two-dice totals peak at 7; an LLM’s next-word probabilities are a distribution over its vocabulary.", first=(F + "#distribution", "Lesson 5 · 5 Distributions"), rel=["random-variable", "normal-distribution"]),
 dict(id="expected-value", name="Expected value", also="mean, E[X], average", defn="The long-run average of a random variable: each value times its probability, added up. One die: 3.5.",
      phys="Where repeated readings cluster.", first=(F + "#mean", "Lesson 5 · 6 Mean and spread"), rel=["variance", "random-variable"]),
 dict(id="variance", name="Variance and standard deviation", also="Var, σ², sigma, spread", defn="Variance is the expected squared distance from the mean; the standard deviation σ is its square root, in the original units.",
      phys="A sensor’s noise level: σ = 0.01 V is a quiet sensor, σ = 0.2 V a noisy one.", first=(F + "#mean", "Lesson 5 · 6 Mean and spread"), rel=["expected-value", "normal-distribution"]),
 dict(id="normal-distribution", name="Normal distribution", also="Gaussian, bell curve", defn="The bell-shaped distribution set by a mean μ and a standard deviation σ. About 68% of values fall within 1σ and 95% within 2σ.",
      phys="What many small independent nudges add up to: thermal noise, measurement error, heights in a crowd.", first=(F + "#gaussian", "Lesson 5 · 7 The bell curve"), rel=["variance", "distribution"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l05_yt.py"))
