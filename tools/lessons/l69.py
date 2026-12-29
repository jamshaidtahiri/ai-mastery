"""Lesson 69 · Coordination and negotiation.
Experiment (Intel Xeon 2.10 GHz, Python with NumPy and SciPy, l69_ref.py; results l69_results.json). Six drones, six survey fields, cost =
twice the distance plus survey time × (1 + battery wear), 1,000 random cases: contract net (announce each field, every free drone bids its
cost, lowest wins) cost 9.7% more than the best assignment on average (90th percentile 21.1%, worst 59.3%), was best in 9.2% of cases, 33
messages; announcing the field with most to lose first cut the gap to 6.3%. Reverse auction, own cost and five rivals' costs uniform 10 to 20,
rivals bid truly, 20,000 rounds: first price, profit a round at markup 0 / 5 / 12 / 20%: 0 / 0.067 / 0.091 / 0.079; second price (Vickrey):
0.240 / 0.225 / 0.178 / 0.120, and 0.221 when bidding 5% under. Six bidders each shading by a private 0 to 15%: the cheapest drone won 85.6%
of first-price rounds (0.059 extra cost a round); truthful second price 100%. Voting, 4 options, each agent right with p 0.7, with probability
rho copying one shared answer, 20,000 trials: rho 0: 1 / 3 / 9 / 31 voters 70.8 / 82.9 / 97.7 / 100%; rho 0.3: 70.5 / 80.0 / 88.9 / 92.8%;
rho 0.6: 70.3 / 74.7 / 73.6 / 70.7%. Fake voters always naming one wrong option: 9 honest voters, 0 / 2 / 4 / 8 fakes: 97.7 / 93.6 / 77.0 /
9.2% right. Best assignment with SciPy's linear_sum_assignment: 0.05 ms for 50 drones, 1.1 ms for 200, 48 ms for 1,000; contract net would
need 1,375, 20,500 and 502,500 messages.
Sources: Smith, The Contract Net Protocol (IEEE Transactions on Computers, 1980); Vickrey, Counterspeculation, Auctions, and Competitive Sealed
Tenders (Journal of Finance, 1961); Douceur, The Sybil Attack (IPTPS 2002, doi 10.1007/3-540-45748-8_24).
Reading: Shoham and Leyton-Brown, Multiagent Systems, chapters 1 and 2 (task allocation, including contract net and auctions), 9 (social
choice) and 11 (auctions)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l69_results.json")))
def pc(v): return f"{v * 100:.1f}%"
AL = R["alloc"]; AU = R["auction"]; EF = R["efficiency"]; VO = R["vote"]; SY = R["sybil"]; TI = R["timing"]; EX = R["example"]
SYBIL = "https://doi.org/10.1007/3-540-45748-8_24"

S = []
S.append(dict(id="why", toc="No one in charge", h2="When no one knows everything", body='''
  <p>In Lesson 68 a supervisor split the job. That works when one place knows enough to split it. Often it does not. Each drone knows its own position and its own battery; nobody else does, and asking everyone to send everything to one place costs radio time and a single point that can fail.</p>
  <p>So agents decide among themselves. Three old ideas cover most of it. <b>Bidding for tasks</b>: someone announces a job, everyone who could do it says what it would cost them, and the cheapest gets it. <b>Auctions</b>: the same, with rules about what the winner is paid. <b>Voting</b>: several agents answer, and the most common answer wins.</p>
  <p>Each idea works, and each has a way to go wrong that you can measure. That is this lesson.</p>
'''))

STEPS = stepper_html("csteps", "Worked example: six fields, six drones, one announcement at a time",
    "The cost of each drone for each field is in the table. Press Play, or use Back and Next, to watch contract net hand out the fields, then compare it with the best assignment.",
    "Step-through of contract net on six drones and six survey fields", viewbox="0 0 440 300")
S.append(dict(id="contract", toc="Contract net", h2="Bidding for tasks: contract net", body=f'''
  <p>In <a href="{G}contract-net">contract net</a> (Smith, 1980) a manager announces a task, every agent that is free sends a bid, its own cost, and the manager awards the contract to the lowest bid. Nobody needs to know anyone else’s costs. For six fields that is 6 announcements, 21 bids and 6 awards: {AL["msgs"]} messages.</p>
  <p>Here each drone’s cost is twice its distance to the field plus the survey time, longer for a worn battery. The <b>best assignment</b> tries every way of giving one field to each drone, 720 ways for six, and keeps the cheapest. Over {AL["runs"]:,} random fleets:</p>
  <ul>
   <li><b>Contract net cost {AL["gap_mean"] * 100:.1f}% more than the best</b> on average, and found the best in only {pc(AL["optimal"])} of fleets. In one fleet in ten it cost {AL["gap_p90"] * 100:.0f}% more or worse; the worst case cost {AL["gap_max"] * 100:.0f}% more.</li>
   <li><b>Why.</b> Each award is the cheapest for that field alone. An early field can take the one drone that a later field badly needed, so the last field is left with whoever is free.</li>
   <li><b>A better order helps.</b> Announcing first the field with most to lose, the one whose best bid beats its second best by most, cut the gap to {AL["gap_hard_mean"] * 100:.1f}%.</li>
  </ul>
  {STEPS}
  <p>Contract net is a fair trade: a little cost for no central knowledge, few messages and agents that can join or leave. When one place does have all the costs, compute the best assignment instead.</p>
  {quizbox("q1")}
'''))

def aurow(m):
    return f'<tr><td class="num">{float(m) * 100:+.0f}%</td><td class="num">{AU["first"][m]:.3f}</td><td class="num">{AU["second"][m]:.3f}</td></tr>'
S.append(dict(id="auction", toc="Auctions", h2="Auctions: does lying about your cost pay?", body=f'''
  <p>An agent is paid for a task it wins. If the pay is its own bid, it is tempted to bid more than its cost. Would it? Take one task, six bidders, each with a private cost between 10 and 20. Our drone adds a markup to its true cost; the five rivals bid their true costs. Its profit a round, over 20,000 rounds:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>markup on true cost</th><th>first price: paid your bid</th><th>second price: paid the next-lowest bid</th></tr></thead><tbody>
   {"".join(aurow(m) for m in ("-0.05", "0.00", "0.05", "0.12", "0.20"))}
  </tbody></table></div>
  <ul>
   <li><b>First price rewards lying.</b> Bidding the truth earns nothing; a 12% markup earned the most. So every bidder shades, each by its own guess, and then the cheapest drone no longer always wins: with six drones each shading by a private 0 to 15%, the cheapest won only {pc(EF["first"]["cheapest_won"])} of rounds.</li>
   <li><b>Second price rewards the truth.</b> In a <a href="{G}vickrey-auction">Vickrey auction</a> (Vickrey, 1961) the lowest bid wins but is paid the second-lowest bid. Your bid only decides whether you win, never what you are paid. What we measured: profit was highest at the true cost and fell at every bid we tried, 5% under and 2, 5, 8, 12 and 20% over. What the theorem adds (Vickrey, 1961): with one item and private costs, no bid above or below the truth can ever earn more. That is a proof, not something a simulation can show.</li>
   <li><b>Real auctions are often not truthful.</b> Search ads sell several ad slots at once with a <i>generalised</i> second price. It looks like Vickrey’s rule, but the truth is not an equilibrium of it (Edelman, Ostrovsky and Schwarz, 2007), so bidders there still shade.</li>
  </ul>
  <p>The lesson for agent design: choose rules under which an agent’s best move is to report honestly. Then you do not have to trust each agent, a model or a person, to be honest.</p>
'''))

def vrow(k):
    return f'<tr><td class="num">{k}</td>' + "".join(f'<td class="num">{pc(VO[r][k])}</td>' for r in ("0.0", "0.3", "0.6")) + '</tr>'
S.append(dict(id="vote", toc="Voting", h2="Voting: many answers, one decision", body=f'''
  <p>Ask several agents the same question and take the answer most of them give, <a href="{G}majority-vote">majority voting</a>. If each is right 70% of the time and they make their mistakes separately, more voters help a lot. That is the jury theorem Condorcet described in 1785. But agents built on the same model often make the same mistake. We modelled that with <b>rho</b>, the chance that an agent copies one shared answer instead of thinking for itself. Four answer options, 20,000 questions:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>voters</th><th>separate mistakes (rho 0)</th><th>rho 0.3</th><th>rho 0.6</th></tr></thead><tbody>
   {"".join(vrow(k) for k in ("1", "3", "9", "31"))}
  </tbody></table></div>
  <p>With separate mistakes, 9 voters were right {pc(VO["0.0"]["9"])} of the time. With a little shared mistake the gain slowed to a crawl: 31 voters reached only {pc(VO["0.3"]["31"])}. With rho 0.6, three voters helped a little ({pc(VO["0.6"]["3"])}) and more voters then made it slightly worse: {pc(VO["0.6"]["9"])} with 9 and {pc(VO["0.6"]["31"])} with 31, no better than one, because they mostly copied the same answer. (One voter with separate mistakes shows {pc(VO["0.0"]["1"])} where we set 70%: that is sampling noise. With 20,000 trials the margin is about ±0.6 points, and twenty other random seeds gave 69.1% to 70.9%.) Voting buys accuracy only from <b>independent</b> voters, so use different models, different prompts or different sources, not the same agent asked again and again.</p>
'''))

def syrow(k):
    return f'<tr><td class="num">{k}</td>' + "".join(f'<td class="num">{pc(SY[k][f])}</td>' for f in ("0", "2", "4", "8")) + '</tr>'
S.append(dict(id="sybil", toc="Fake voters", h2="Fake voters: the Sybil attack", body=f'''
  <p>A vote is only as good as its count of real voters. If anyone can add voters, an attacker adds many that all give the same wrong answer. Douceur named this the <a href="{G}sybil-attack">Sybil attack</a> (<a href="{SYBIL}">IPTPS 2002</a>) and showed that, without a trusted authority to vouch for identities, it cannot be stopped in general. Honest voters right 70% of the time, plus fakes that always name one wrong option:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>honest voters</th><th>no fakes</th><th>2 fakes</th><th>4 fakes</th><th>8 fakes</th></tr></thead><tbody>
   {syrow("5")}{syrow("9")}{syrow("15")}
  </tbody></table></div>
  <p>Eight fakes among nine honest voters turned a {pc(SY["9"]["0"])} decision into {pc(SY["9"]["8"])}. The fix is not more voters but known voters: a fixed list of agents, each with its own key, and every vote signed (Lesson 70). A vote from an agent not on the list is not counted.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Voting lab", h2="Try it: how many voters is enough?", body='''
  <p>The same voting model in your browser. Choose how many honest agents vote, how often each is right, how often they share one mistake, and how many fakes join. 10,000 questions, four options.</p>
  <div class="ctl"><label for="vk">Honest voters</label><input type="range" id="vk" min="1" max="31" step="2" value="9"><b id="vkv" class="num">9</b>
   <label for="vp">Each right</label><input type="range" id="vp" min="0.3" max="0.95" step="0.05" value="0.7"><b id="vpv" class="num">0.70</b>
   <label for="vr">Shared mistakes (rho)</label><input type="range" id="vr" min="0" max="0.9" step="0.1" value="0"><b id="vrv" class="num">0.0</b>
   <label for="vf">Fake voters</label><input type="range" id="vf" min="0" max="12" step="1" value="0"><b id="vfv" class="num">0</b>
   <button id="vgo" class="pri">Run 10,000 questions</button></div>
  <div class="res" id="vres" aria-live="polite"></div>
  <ol class="try">
   <li>With rho 0, how many voters lift 70% to above 95%? What if each is right only 40% of the time?</li>
   <li>Set rho to 0.5. Does adding voters still help?</li>
   <li>With 15 honest voters, how many fakes does it take to bring the decision under 50%?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: arithmetic is cheap, radio is not", body=f'''
  <ul>
   <li><b>The best assignment is quick.</b> SciPy’s <code>linear_sum_assignment</code> found it on this Intel Xeon 2.10 GHz in {TI["50"]["hungarian_ms"]} ms for 50 drones, {TI["200"]["hungarian_ms"]:.1f} ms for 200 and {TI["1000"]["hungarian_ms"]:.0f} ms for 1,000. Trying every way, as we did for six ({TI["brute6_ms"]} ms), stops being possible around ten.</li>
   <li><b>The messages are the cost.</b> Contract net needs n(n+1)/2 bids for n drones and n fields, because each field is bid on by the drones still free, plus an announcement and an award for each field: n(n+5)/2 messages in all, about n²/2. That is {TI["50"]["messages"]:,} messages for 50 drones and {TI["1000"]["messages"]:,} for 1,000. A central planner needs each drone to send its costs once. Over a slow radio link the planner wins as soon as it can hear everyone.</li>
   <li><b>When the link fails, bidding still works.</b> A drone out of range simply does not bid; the job goes to someone who answered. That is why swarms keep a bidding fallback even when a planner is the normal way.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: when agents game the rules", body='''
  <ul>
   <li><b>Lying bids.</b> Under first-price rules every agent has a reason to misreport. Prefer rules where the truth is the best bid, and check bids against what you can measure, such as distance from a reported position.</li>
   <li><b>Collusion.</b> Two agents can agree that one bids high and the other low and share the win. Watch for bids that move together, and keep the winners’ payments in the trace.</li>
   <li><b>Sybil voters.</b> Count only agents on a fixed list, each with its own key, and refuse unsigned or unknown votes. In an air-gapped system the list is set when the system is built, not by whoever joins.</li>
   <li><b>Shared mistakes look like agreement.</b> Five copies of one model agreeing is one opinion, not five. A planted sentence that fools one copy fools them all, so do not treat a vote of copies as a safety check.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where coordination is used", body='''
  <ul>
   <li><b>Drone swarms and warehouse robots.</b> Robots bid for the next task by how far away they are, so the nearest free robot takes it without one computer planning everything.</li>
   <li><b>Online advertising.</b> Ad slots are sold in auctions thousands of times a second, and second-price ideas shaped how those auctions were built.</li>
   <li><b>Answers from language models.</b> Asking a model several times and taking the most common answer is voting. It helps only as far as the answers are independent.</li>
  </ul>
'''))

ROUTE = [("Bid", "Sections 1–3 · no one in charge, contract net, auctions", ["why", "contract", "auction"]),
         ("Vote", "Sections 4–5 · voting, fake voters", ["vote", "sybil"]),
         ("Try and secure it", "Sections 6–9, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In contract net, who decides which drone does a field?", ["Each drone picks the field it likes best, first come first served", "The manager, by the lowest bid it receives", "A vote of all the drones on the fleet", "The field closest to the base station"], 1, "Announce, bid, award to the lowest.",
   ["Drones only bid.", None, "No vote in contract net.", "Distance is only part of a drone’s cost."]],
  ["Why did contract net cost more than the best assignment?", ["Its bids were dishonest: drones added a markup to their real costs", "Early awards took drones that later fields needed", "It sent too few messages for the drones to know", "It did not know any of the costs"], 1, "Greedy choices, one field at a time.",
   ["Every drone bid its true cost.", None, "Messages were not the problem.", "Each drone knows its own cost."]],
 ],
 "q2": [
  ["Why were 31 voters no better than one when rho was 0.6?", ["They mostly copied one shared answer", "There were too many options to choose between", "Ties were broken in favour of a wrong answer", "Each voter was right less often than before"], 0, "Copies agreeing is one opinion.",
   [None, "Four options throughout.", "Ties were broken at random.", "Each was still right 70% of the time alone."]],
  ["What stops a Sybil attack on a vote?", ["Adding more honest voters until the fakes are outnumbered", "Counting only known agents with their own keys", "Breaking every tie at random", "Asking each voter twice"], 1, "Known voters, signed votes.",
   ["The attacker can add more fakes.", None, "Ties are not the problem.", "Fakes answer the same twice."]],
 ],
 "final": [
  ["What does contract net need that a central planner does not?", ["Every drone to know all of the other drones’ costs for every task", "One announcement, bids and an award for every task", "A model to split the job", "Nothing: they are the same"], 1, "Its cost is messages, not knowledge.",
   ["Each drone knows only its own cost.", None, "Plain code runs it.", "The planner needs all costs in one place."]],
  ["Contract net found the best assignment in what share of 1,000 fleets?", ["All of them", "About 9%", "About half", "None"], 1, "It cost 9.7% more on average.",
   ["It often missed.", None, "Far fewer.", "Sometimes it did."]],
  ["In a first-price reverse auction, what did bidding your true cost earn?", ["The most profit of any bid you could make", "Nothing: you are paid exactly your cost", "A loss on every single round", "The second-lowest bid"], 1, "So every bidder adds a markup.",
   ["A 12% markup earned the most.", None, "You win sometimes, at cost.", "That is second price."]],
  ["Why is the truth the best bid in a Vickrey auction?", ["Lying is against the rules of a Vickrey auction and is caught at once", "Your bid decides only whether you win, not what you are paid", "The lowest bid is always paid double", "Every bidder sees the others’ bids"], 1, "Paid the next-lowest bid.",
   ["Nothing forbids it; it just does not pay.", None, "Paid the second-lowest.", "Bids are sealed."]],
  ["When bidders each shaded their bids, what went wrong?", ["The cheapest drone won only about 86% of rounds", "Nobody won at all", "Every round cost about twice as much as before the shading", "The messages doubled"], 0, "Shading by different amounts mixes up the order.",
   [None, "Someone always won.", "The extra cost was small, 0.06 a round.", "Same messages."]],
  ["Nine honest voters, each right 70% of the time with separate mistakes, were right how often?", ["About 70%, the same as one voter on its own", "About 98%", "About 50%", "Exactly 100%"], 1, "Condorcet’s jury theorem at work.",
   ["That is with shared mistakes.", None, "Much better than that.", "Close, but not quite."]],
  ["How do you get independent voters from language models?", ["Ask the same model the same question many times over", "Use different models, prompts or sources", "Use more voters", "Break ties at random"], 1, "Shared mistakes cap what voting buys.",
   ["That gives copies.", None, "More copies do not help.", "Ties are not the issue."]],
  ["Contract net for 1,000 drones would need about how many messages?", ["About 1,000, one message from each drone in the fleet", "About 500,000", "About 2,000", "About 10"], 1, "n(n+1)/2 bids plus an announcement and an award a field: 502,500.",
   ["That is a central planner’s count.", None, "Far more.", "Far more."]],
 ],
}

STEPSJS = r'''
const CC=''' + json.dumps(EX["cost"]) + r''';
const CN=[[0,1],[1,2],[2,0],[3,3],[4,4],[5,5]],BEST=[[0,1],[1,2],[2,0],[3,5],[4,3],[5,4]];
const CS=[['look','The cost of each drone (rows) for each field (columns). Nobody but each drone knows its own row.',0,null],
 ...CN.map(([f,d],k)=>['f'+f,`Field ${f+1} is announced. The free drones bid; drone ${d+1} is lowest at ${CC[d][f]} and wins.`,k+1,null]),
 ['sum','Contract net total: 72.9. The last field went to drone 6 at 20.7, because drone 5, the cheap one for it, had already taken field 5.',6,null],
 ['best','The best assignment gives fields 4, 5 and 6 to drones 6, 4 and 5: total about 60, 17% cheaper.',6,'best']];
function drawC(st,i){i=Math.max(0,Math.min(i,CS.length-1));const s=CS[i];let h='';const x0=90,y0=40,cw=55,ch=34;
 for(let f=0;f<6;f++)h+=`<text x="${x0+f*cw+cw/2}" y="${y0-10}" text-anchor="middle" style="font:600 12px var(--f-mono);fill:var(--mute)">field ${f+1}</text>`;
 const taken=s[3]==='best'?BEST:CN.slice(0,s[2]);const cur=s[3]?null:(s[2]>0&&s[2]<=6?CN[s[2]-1]:null);
 const free=new Set([0,1,2,3,4,5]);CN.slice(0,cur?s[2]-1:s[2]).forEach(([f,d])=>free.delete(d));
 for(let d=0;d<6;d++){h+=`<text x="${x0-10}" y="${y0+d*ch+22}" text-anchor="end" style="font:12px var(--f-mono);fill:var(--mute)">drone ${d+1}</text>`;
  for(let f=0;f<6;f++){const on=taken.some(([a,b])=>a===f&&b===d),bid=cur&&cur[0]===f&&free.has(d);
   h+=`<rect x="${x0+f*cw+2}" y="${y0+d*ch+2}" width="${cw-4}" height="${ch-4}" rx="5" style="fill:${on?'color-mix(in srgb,var(--'+(s[3]==='best'?'ok':'acc')+') 30%,transparent)':bid?'color-mix(in srgb,var(--hot) 18%,transparent)':'var(--bg2)'};stroke:var(--${on?(s[3]==='best'?'ok':'acc'):'line2'})"/>`;
   h+=`<text x="${x0+f*cw+cw/2}" y="${y0+d*ch+22}" text-anchor="middle" style="font:12px var(--f-mono);fill:var(--ink)">${CC[d][f]}</text>`}}
 const tot=taken.reduce((a,[f,d])=>a+CC[d][f],0);h+=`<text x="${x0}" y="${y0+6*ch+24}" style="font:600 13px var(--f-mono);fill:var(--ink)">${s[3]==='best'?'best assignment':'contract net'} so far: ${tot.toFixed(1)}</text>`;
 return h}
AM.stepper('csteps',{steps:CS.map(x=>[x[0],x[1],'']),draw:drawC});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
function go(){const k=+$('vk').value,p=+$('vp').value,rho=+$('vr').value,fk=+$('vf').value;
 $('vkv').textContent=k;$('vpv').textContent=p.toFixed(2);$('vrv').textContent=rho.toFixed(1);$('vfv').textContent=fk;
 const R=Math.random,N=10000,O=4;let right=0;
 for(let t=0;t<N;t++){const sh=R()<p?0:1+Math.floor(R()*(O-1));const c=[0,0,0,0];
  for(let i=0;i<k;i++){const v=R()<rho?sh:(R()<p?0:1+Math.floor(R()*(O-1)));c[v]++}
  c[1]+=fk;const top=Math.max(...c),win=[0,1,2,3].filter(o=>c[o]===top);right+=win[Math.floor(R()*win.length)]===0}
 let one=p;$('vres').innerHTML=`<div><span>Decision right</span><b class="num">${(100*right/N).toFixed(1)}%</b></div><div><span>One voter alone</span><b class="num">${(100*one).toFixed(1)}%</b></div><div><span>Voters counted</span><b class="num">${k+fk}</b></div>`}
['vk','vp','vr','vf'].forEach(i=>$(i).oninput=go);$('vgo').onclick=go;go();
'''

LESSON = dict(
    num=69, slug="69-coordination", stage=11, stage_name="Multi-agent systems and framework design", concept="coord",
    title="Coordination and negotiation", short="Coordination",
    lede="When no one knows everything, agents decide among themselves: by bidding for tasks, by auction and by vote. You will measure what each costs against the best answer, which rules make honesty pay, why copies of one model make a poor jury, and how fake voters take over a vote.",
    minutes=50, needs="needs Lessons 44 and 68",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-69-coordination.ipynb",
    nb_note="Sections 1 to 4 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 5 uses SciPy, which the browser lab loads on first use.",
    nb_intro="Now run the coordination experiments: contract net against the best assignment, first-price and Vickrey auctions, voting with shared mistakes, and fake voters.",
    keyterms=[("contract-net", "contract net"), ("vickrey-auction", "Vickrey auction"), ("majority-vote", "majority vote"), ("sybil-attack", "Sybil attack")],
    prev=("Lesson 68 · Multi-agent patterns: supervisors and teams", "When a team helps.", "../68-multi-agent-patterns/"),
    next=("Lesson 70 · Agent protocols: MCP, A2A and your own messages", "How agents talk.", "../70-agent-protocols/"),
    next_text="Bids, awards and votes are messages. Lesson 70 looks at how agents send them: the MCP and A2A protocols, and messages of your own that are signed so a fake or a replayed one is refused.",
    read='Shoham and Leyton-Brown, <i>Multiagent Systems</i>, chapters 1 and 2 (dividing work, including contract net and auctions for tasks), 9 (social choice) and 11 (auctions); Lesson 44 for the game ideas behind them.',
)

CHEAT = dict(
    lede="Bidding, auctions and voting among agents, with what each measured. Prints on one sheet.",
    key_aria="contract net gives each task to the lowest bid; a Vickrey auction pays the second-lowest bid so honesty pays; majority voting helps only with independent voters on a known list",
    key=[(None, "announce, bid, award", "Auction", "pay the 2nd-lowest"), ("Vote", "independent and known", "Sybil", "count only signed")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#contract-net">Contract net</a> shares out tasks with no one knowing all the costs, for a little extra cost. A <a href="../../../glossary/#vickrey-auction">Vickrey auction</a> makes the truth the best bid. A <a href="../../../glossary/#majority-vote">vote</a> helps only with independent voters, and only real ones.</p>'),
     dict(h="1,000 fleets of six", body='<table><tr><td>contract net</td><td class="eq">+9.7% cost</td></tr><tr><td>hardest field first</td><td class="eq">+6.3%</td></tr><tr><td>best found</td><td class="eq">9.2% of fleets</td></tr></table>'),
     dict(h="Voting, each right 70%", body='<table><tr><td>9 voters, rho 0</td><td class="eq">97.7%</td></tr><tr><td>31 voters, rho 0.3</td><td class="eq">92.8%</td></tr><tr><td>31 voters, rho 0.6</td><td class="eq">70.7%</td></tr><tr><td>9 + 8 fakes</td><td class="eq">9.2%</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>First price rewards a markup.</li><li>Copies of one model are one voter.</li><li>Fakes beat honest majorities.</li><li>Bidding costs n(n+1)/2 bids.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>bids = {d: cost[d][f] for d in free}; winner = min(bids, key=bids.get)   # contract net\npaid = sorted(bids.values())[1]                                         # Vickrey: second-lowest\nrows, cols = linear_sum_assignment(cost)                                 # the best assignment</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It is plain Python, with NumPy, and SciPy in the last section.")
REF = open(os.path.join(HERE, "l69_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C1 = "import json, math, random, itertools, time, statistics as stt\nimport numpy as np\n" + part("R = {}\n", "rng = random.Random(69)") + '''
C = instance(random.Random(3)); t, m, who = contract_net(C)
for row in C: print("  ".join(f"{x:5.1f}" for x in row))
print("contract net", round(t, 1), "in", m, "messages; best assignment", round(best(C), 1))'''
C2 = '''rng = random.Random(69); gaps = []; hard_gaps = []
for i in range(300):
    C = instance(rng); b = best(C); gaps.append(contract_net(C)[0] / b - 1)
    hard = sorted(range(6), key=lambda f: -(sorted(C[d][f] for d in range(6))[1] - min(C[d][f] for d in range(6))))
    hard_gaps.append(contract_net(C, hard)[0] / b - 1)
print(f"contract net costs {stt.mean(gaps):.1%} more on average, best in {sum(g < 1e-9 for g in gaps) / len(gaps):.1%} of fleets; hardest field first {stt.mean(hard_gaps):.1%}")'''
C3 = part("# ---------- 2. a reverse auction for one task: the lowest cost should win. Five rivals bid their true costs.\n", 'R["auction"] =') + '''
for m in (-0.05, 0.0, 0.05, 0.12, 0.2):
    print(f"markup {m:+.0%}: first price {profit(m, 'first', 5000):.3f}, second price {profit(m, 'second', 5000):.3f} a round")'''
C4 = part("# ---------- 3. voting: k agents, each right with probability p; with probability rho they all copy one shared answer\n", 'R["vote"] =') + '''
for rho in (0.0, 0.3, 0.6):
    print(f"rho {rho}:", "  ".join(f"{k} voters {vote(k, rho=rho, trials=4000):.1%}" for k in (1, 3, 9, 31)))
print("9 honest voters with fakes:", "  ".join(f"{f} fakes {vote(9, fakes=f, trials=4000):.1%}" for f in (0, 2, 4, 8)))'''
C5 = '''from scipy.optimize import linear_sum_assignment
for n in (6, 50, 200, 1000):
    Cn = np.random.default_rng(n).uniform(0, 30, (n, n))
    t0 = time.perf_counter(); rows, cols = linear_sum_assignment(Cn); ms = (time.perf_counter() - t0) * 1000
    print(f"{n:>5} drones: best assignment in {ms:7.2f} ms; contract net would need {n * (n + 5) // 2:,} messages")'''

NOTEBOOK = [
 ("md", "## 1. Six drones, six fields: contract net and the best assignment"),
 ("code", C1),
 ("md", "## 2. How far from the best, over many fleets"),
 ("code", C2),
 ("md", "## 3. First-price and second-price auctions"),
 ("code", C3),
 ("md", "## 4. Voting, shared mistakes and fake voters"),
 ("code", C4),
 ("md", "## 5. The best assignment for big fleets\n\nIn the browser lab SciPy is loaded the first time this cell runs, which takes a little while."),
 ("code", C5),
 ("md", "## Try changing this\n\n- Let each drone take two fields. How does contract net compare with the best now?\n- Give the rivals in the auction a 10% markup too. What is our drone's best first-price markup then?\n- Weight each vote by how often that voter was right before. Does it help against shared mistakes?"),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l69_yt.py"))

F = "../lessons/69-coordination/"
TERMS = [
 dict(id="contract-net", name="Contract net", also="contract net protocol, task bidding", defn="A way to share out tasks among agents: a manager announces a task, every free agent bids its own cost, and the lowest bid wins the contract; nobody needs to know the others' costs.",
      phys="Over 1,000 fleets of six drones it cost 9.7% more than the best assignment, using 33 messages.", first=(F + "#contract", "Lesson 69 · 2 Bidding for tasks"), rel=["vickrey-auction", "supervisor-agent"]),
 dict(id="vickrey-auction", name="Vickrey auction", also="second-price sealed-bid auction", defn="A sealed-bid auction in which the best bid wins but is paid the second-best bid, so a bidder's best move is to bid its true value.",
      phys="Bidding the true cost earned 0.240 a round, and every markup or undercut earned less; in a first-price auction the truth earned nothing.", first=(F + "#auction", "Lesson 69 · 3 Auctions"), rel=["contract-net", "nash-equilibrium"]),
 dict(id="majority-vote", name="Majority vote (of agents)", also="plurality vote, ensemble vote, self-consistency", defn="Taking as the decision the answer that most agents give; it beats one agent only as far as the agents' mistakes are independent.",
      phys="Nine voters each right 70% were right 97.7% together with separate mistakes, but 31 voters copying one shared answer 60% of the time were no better than one.", first=(F + "#vote", "Lesson 69 · 4 Voting"), rel=["sybil-attack"]),
 dict(id="sybil-attack", name="Sybil attack", also="fake identities", defn="Taking over a vote or a network by creating many fake participants; without someone trusted to vouch for identities it cannot be stopped in general (Douceur, 2002).",
      phys="Eight fakes among nine honest voters cut a 97.7% decision to 9.2% right.", first=(F + "#sybil", "Lesson 69 · 5 Fake voters"), rel=["majority-vote", "hmac"]),
]
