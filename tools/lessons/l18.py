"""Lesson 18 · Game search: minimax, alpha-beta and Monte Carlo tree search. Every number recomputed in the notebook;
the JS game search was checked against Python (tools/lessons/ttt_check.py, mcts_check.py).
Small tree: MIN nodes A (5, 9, 2), B (7, 8, 6), C (1, 10, 4) -> 2, 6, 1; MAX picks B = 6. Alpha-beta in order A, B, C skips 2 leaves; B first skips 4.
Tic-tac-toe: value draw; plain minimax visits 549,946 positions from the empty board, alpha-beta (squares in order 0..8) 18,297; 5,478 distinct positions.
UCB with N = 14: 6/10 -> 1.327, 3/4 -> 1.899.
MCTS (random.Random(0), c = sqrt 2): XO..X.O.. X to move, 1,000 runs: square 8 gets 506 visits; empty board 3,000 runs: centre 793;
X...O...X O to move: edges preferred, corner 2 only 98 visits (corners lose)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

G = "../../glossary/#"
S = []
S.append(dict(id="games", toc="Someone else moves", h2="When someone else moves between your moves", body=f'''
  <p>In Lessons 14 to 17 the world changed only when our agent acted. In a game, an opponent moves too, and wants the opposite outcome. A drone dodging a pursuer, a chess engine and a security team thinking about an attacker’s best reply all face the same problem: plan your move assuming the other side will make <b>its</b> best move.</p>
  <p>A game is written like a search problem with two extra parts: whose turn it is, and a final score, the <b>utility</b>, for each finished game. In tic-tac-toe: +1 if X wins, −1 if O wins, 0 for a draw. X wants the score high, O wants it low.</p>
  <p>Draw every possible continuation and you get a <b>game tree</b>. For tic-tac-toe it is small enough to search completely: 549,946 positions on all paths from the empty board, although only 5,478 different positions exist (many orders of moves reach the same board). For chess the number of legal positions is around 10<sup>44</sup>, and complete search is out of the question.</p>
  {quizbox("q1")}'''))

STEP = stepper_html("absteps", "Worked example: minimax, then alpha-beta",
    "MAX (top) picks the highest of its children, MIN (middle) the lowest. Alpha-beta skips leaves that cannot change MAX’s choice. Press Play, or use Back and Next.",
    "Step-through of minimax and alpha-beta pruning on a small game tree", "0 0 440 250")
S.append(dict(id="minimax", toc="Minimax", h2="Minimax: assume the opponent plays well", body=f'''
  <p>Start small. You (MAX) have three moves, A, B and C. After each, the opponent (MIN) has three replies, and the numbers at the bottom are the final scores for you:</p>
  <div class="scroll-x"><table class="wtab" style="max-width:460px"><thead><tr><th>your move</th><th>scores after each reply</th><th>MIN will pick</th></tr></thead><tbody>
   <tr><td>A</td><td>5, 9, 2</td><td>2</td></tr><tr><td>B</td><td>7, 8, 6</td><td>6</td></tr><tr><td>C</td><td>1, 10, 4</td><td>1</td></tr></tbody></table></div>
  <p>Move C has the best score on the board, 10, but a sensible opponent will never allow it; it will answer with the reply worth 1. Assuming the opponent picks its best reply, A is worth 2, B is worth 6 and C is worth 1, so you play <b>B</b> and are sure of at least 6. Working values up the tree this way, max at your levels and min at the opponent’s, is <a href="{G}minimax">minimax</a>:</p>
  <div class="eq">value(n) = max over children if it is MAX’s turn, min over children if it is MIN’s turn; the utility if the game is over</div>
  {STEP}'''))

S.append(dict(id="alphabeta", toc="Alpha-beta", h2="Alpha-beta: skip what cannot matter", body=f'''
  <p>Look at the last two steps of the step-through again. After A and B, you already know you can get 6. The first reply under C scores 1, so C is worth <b>at most 1</b>, whatever the other two replies are. Nothing under C can beat 6, so the 10 and the 4 are never looked at. That is <a href="{G}alpha-beta-pruning">alpha-beta pruning</a>. It keeps two numbers as it searches:</p>
  <div class="ex">
   <div><h3>α (alpha)</h3><p>The best score MAX is already sure of on the way down. Here it rises to 2, then 6.</p></div>
   <div><h3>β (beta)</h3><p>The best score MIN is already sure of. Inside a MIN node, once its value drops to α or below, stop: MAX will never come here.</p></div>
  </div>
  <p>Alpha-beta always returns the same value as minimax, and so the same move. It only skips work, and how much depends on the order of the moves. Here, looking at B first would skip four leaves instead of two: after B is worth 6, the first leaf under A (5) and under C (1) already settle them.</p>
  <p>On tic-tac-toe from the empty board, plain minimax visits 549,946 positions. Alpha-beta, trying the squares simply in order, visits <b>18,297</b>, thirty times fewer, and reaches the same verdict: with perfect play the game is a draw. With the best possible move ordering, alpha-beta can search about twice as deep as minimax in the same time.</p>
  {quizbox("q2")}'''))

S.append(dict(id="lab", toc="The game lab", h2="Try it: play against a perfect opponent", body=f'''
  <p>You are X and move first. The computer plays O by minimax, so it never loses. Switch on hints to see what each empty square is worth for you if both sides play perfectly from there. After each computer move, the panel shows how many positions plain minimax and alpha-beta had to visit to choose it.</p>
  <div class="lab2">
   <div><svg id="tt" class="fig2" viewBox="0 0 300 300" role="img" aria-label="Tic-tac-toe board" style="max-width:330px"></svg></div>
   <div>
    <div class="res" id="ttres" aria-live="polite"></div>
    <div class="btns"><button id="tthint" aria-pressed="false">Show hints</button><button id="ttnew" class="pri">New game</button></div>
    <p class="small">Hints: <b>win</b> means you can force a win from there, <b>draw</b> that best play ends level, <b>lose</b> that O can force a win.</p>
   </div>
  </div>
  <p>Start in a corner and O answers in the centre, its only reply that does not lose. With hints on, see which of your next squares still hold the draw. The notebook shows the trap the other way round: with X in two opposite corners and O in the centre, an O corner loses and an O edge draws.</p>'''))

S.append(dict(id="limits", toc="Too big to finish", h2="When the tree is too big: cut it off and estimate", body=f'''
  <p>Chess programs cannot search to the end. They search to a fixed depth, say 20 half-moves with heavy pruning, and score the positions there with an <a href="{G}evaluation-function">evaluation function</a>: a quick guess of who is better.</p>
  <p>The classic guess counts material: queen 9, rook 5, bishop and knight 3, pawn 1, then adds points for safe kings and active pieces. Modern open engines such as Stockfish use alpha-beta with a small neural network as the evaluation, and run on an ordinary laptop.</p>
  <p>An evaluation function is the game version of Lesson 15’s heuristic: a fast estimate standing in for a search you cannot afford. And like a heuristic, its quality decides how strong the whole player is.</p>'''))

S.append(dict(id="mcts", toc="Monte Carlo tree search", h2="Monte Carlo tree search: estimate by playing it out", body=f'''
  <p>Some games have no good evaluation function. In Go, counting stones says little about who is winning. <a href="{G}mcts">Monte Carlo tree search</a> (MCTS) avoids the need: to judge a position, play many quick games from it with random moves and see how often you win. It grows a tree of the positions it has tried, repeating four steps:</p>
  <div class="ex">
   <div><h3>1 · Select</h3><p>From the root, walk down the tree, at each node choosing the child with the best UCB score (below).</p></div>
   <div><h3>2 · Expand</h3><p>At a node with an untried move, add that move as a new child.</p></div>
   <div><h3>3 · Simulate</h3><p>From the new position, play random moves to the end of the game.</p></div>
   <div><h3>4 · Back up</h3><p>Walk back up, adding one visit to every node, and a win (or half for a draw) to the nodes of the player who won.</p></div>
  </div>
  <h3>Worked example: choosing which move to try next</h3>
  <p>After 14 playouts, move A has won 6 of its 10, move B 3 of its 4. A has the better record, but B has been tried only four times: it might be better than it looks. The <a href="{G}ucb">UCB</a> score balances the two:</p>
  <div class="eq">UCB = wins ÷ visits + c × √( ln(parent visits) ÷ visits ),  with c ≈ 1.41</div>
  <ul class="work">
   <li>A: 6 ÷ 10 + 1.41 × √(ln 14 ÷ 10) = 0.60 + 0.73 = <b>1.33</b></li>
   <li>B: 3 ÷ 4 + 1.41 × √(ln 14 ÷ 4) = 0.75 + 1.15 = <b>1.90</b></li>
  </ul>
  <p>B is tried next. The first part rewards moves that win; the second rewards moves we know little about, and shrinks as a move is tried more. This balance of <b>exploiting</b> what looks good and <b>exploring</b> what is uncertain returns in reinforcement learning, Stage 7.</p>
  <p>In the notebook, MCTS gets the position X O · / · X · / O · · with X to move. After 1,000 playouts it has spent 506 of them on the bottom-right square, the immediate win. From the empty board, 3,000 playouts make the centre the most-visited first move. No evaluation function and no game knowledge were given, only the rules.</p>
  {quizbox("q3")}'''))

S.append(dict(id="meaning", toc="Real world", h2="Where game search works", body=f'''
  <div class="ex">
   <div><h3>Board games</h3><p>Stockfish (alpha-beta) and Leela Chess Zero (MCTS with a neural network) are open-source engines far stronger than any human, running offline.</p></div>
   <div><h3>AlphaGo and AlphaZero</h3><p>MCTS guided by neural networks beat the world’s best Go players in 2016. A network suggests promising moves and judges positions; Stage 7 shows how it learns from self-play.</p></div>
   <div><h3>Security and defence</h3><p>Red-team and blue-team planning, and security games for patrol scheduling, assume an adversary that responds to your choice: the minimax idea.</p></div>
   <div><h3>Robots and drones</h3><p>MCTS plans under uncertainty when outcomes are random, for example exploring with a drone whose sensors are noisy.</p></div>
   <div><h3>Video game opponents</h3><p>Card and strategy game AIs use MCTS because it needs only a simulator of the rules.</p></div>
  </div>'''))

S.append(dict(id="chance", toc="Games with dice", num=False, fold=True, h2="Games with dice: expectimax", body='''
  <p>In backgammon, dice decide what moves are possible. Add a third kind of node, <b>chance</b>, between the players’ turns. Its value is the average of its children, weighted by their probabilities: the expected value from Lesson 5.</p>
  <p>If a roll gives a score of 8 with chance 1/6 and 2 with chance 5/6, the chance node is worth 8 × 1/6 + 2 × 5/6 = 3. Searching with max, min and average nodes is called <b>expectimax</b>. MCTS handles chance with no change at all: its random playouts simply roll the dice.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · game trees and minimax", ["games", "minimax"]),
         ("Search less", "Sections 3–4 · alpha-beta, then the game lab", ["alphabeta", "lab"]),
         ("Bigger games", "Sections 5–6 · evaluation functions and MCTS", ["limits", "mcts"]),
         ("Use it and prove it", "Section 7, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["What makes a game different from the searches of Lessons 14 to 17?", ["It has no goal to reach", "An opponent picks some moves", "It has no states to search", "It runs on probabilities only"], 1, "Another player chooses some of the moves, against you, so you must plan for their best reply.",
   ["It has goals: winning positions.", None, "Boards are states.", "Chance is optional (dice games)."]],
  ["Tic-tac-toe has 549,946 positions in its tree but only 5,478 different boards. Why?", ["Most boards in the tree are illegal", "Move orders reach the same board", "The tree counts each board exactly twice", "The board is only 3 by 3"], 1, "Different orders of the same moves reach the same board: X at 0 then 4 and X at 4 then 0 give one board by two paths.",
   ["They are all legal.", None, "Some boards are reached by many more paths than two.", "That says nothing about repeats."]],
 ],
 "q2": [
  ["In the small tree, why can alpha-beta skip the 10 and the 4 under C?", ["They are too large to matter", "C ≤ 1, and B already gives 6", "They were looked at before", "MIN never moves down there"], 1, "C is already worth at most 1 and MAX can get 6 from B: once a MIN node drops to α or below, its other children cannot help MAX.",
   ["Size alone does not matter.", None, "They were never looked at.", "MIN might, but it cannot raise C above 1."]],
  ["Compared with minimax, alpha-beta returns…", ["a worse move, found faster", "the same move, less work", "a random move from the best few", "a value for MIN only"], 1, "Pruning only skips branches that cannot change the choice, so value and move are the same.",
   ["It loses nothing.", None, "It is exact.", "It values the whole tree."]],
 ],
 "q3": [
  ["MCTS judges a position mainly by…", ["counting material on the board", "many quick random games", "asking an expert player", "its distance to the goal"], 1, "It plays many quick random games from the position and counts wins: no evaluation function is needed, only the rules.",
   ["That is a chess evaluation function.", None, "It uses no outside knowledge.", "Games have no single goal distance."]],
  ["In UCB, the second term c × √(ln N ÷ n)…", ["rewards rarely tried moves", "penalises moves that keep winning", "is the move’s win rate so far", "is always zero after one visit"], 0, "Exploration: the uncertainty shrinks as n grows.",
   [None, "It does not look at wins.", "The win rate is the first term.", "It is zero only with infinite visits."]],
 ],
 "final": [
  ["Minimax assumes the opponent…", ["plays randomly", "plays its best move", "copies your moves", "always resigns"], 1, "Plan for the strongest reply and you are safe against any reply.",
   ["That is MCTS’s playouts, not minimax’s assumption.", None, "There is no such rule.", "Then there would be nothing to plan."]],
  ["A MIN node with children 7, 8 and 6 is worth…", ["21", "6", "7", "8"], 1, "MIN picks the lowest.",
   ["Scores are not added.", None, "That is its first child.", "That is the highest, MAX’s choice."]],
  ["Alpha-beta pruning…", ["can change the move chosen", "never changes the result", "only works on tic-tac-toe", "needs random playouts"], 1, "It is exactly minimax’s answer, and it skips more when good moves are tried first: ordered well, it can search about twice as deep.",
   ["It is exactly minimax’s answer.", None, "It works on any two-player game tree.", "That is MCTS."]],
  ["With perfect play from both sides, tic-tac-toe is…", ["a win for X", "a win for O", "a draw", "impossible to work out"], 2, "Minimax from the empty board gives 0.",
   ["O can always hold a draw.", "X moves first and can always hold a draw.", None, "The tree is small enough to search fully."]],
  ["An evaluation function in chess is like which earlier idea?", ["the frontier of unexplored states", "a heuristic estimate", "a transition matrix between states", "backtracking from a dead end"], 1, "A quick estimate stands in, where search must stop, for search you cannot afford.",
   ["The frontier holds unexplored states.", None, "That is an HMM.", "That is a CSP method."]],
  ["UCB for a move that won 3 of 4 playouts, with 14 at the parent, is about…", ["0.75", "1.15", "1.90", "3.00"], 2, "0.75 + 1.41 × √(ln 14 ÷ 4) ≈ 0.75 + 1.15.",
   ["That is only the win rate.", "That is only the exploration term.", None, "That is not a UCB value here."]],
  ["X has opposite corners and O the centre; O to move. Which reply loses for O?", ["an edge square", "a corner square", "any square draws", "O cannot move"], 1, "A corner lets X make a double threat; an edge forces X to block.",
   ["Edges hold the draw.", None, "Corners lose.", "Six squares are free."]],
  ["Why did AlphaGo use MCTS rather than plain alpha-beta?", ["Go has no fixed rules to search", "Go’s tree is huge, positions hard to judge", "MCTS is always exact, unlike alpha-beta", "Alpha-beta cannot handle two players"], 1, "Go’s tree is huge and simple position counts say little, so playouts and learned networks judge positions better than an evaluation function.",
   ["Go has clear rules.", None, "MCTS is approximate.", "It was made for two players."]],
 ],
}

TREE = r'''
const XS=[40,80,120,180,220,260,320,360,400],LV=[5,9,2,7,8,6,1,10,4],MN=[80,220,360],NAMES=['A','B','C'];
function tree(seen,mins,root,pruned,alpha,best){let h='';
 for(let k=0;k<3;k++){h+=`<line x1="220" y1="38" x2="${MN[k]}" y2="112" style="stroke:${best===k?'var(--hot)':'var(--line)'};stroke-width:${best===k?5:2}"/>`;
  for(let j=0;j<3;j++){const i=k*3+j;h+=`<line x1="${MN[k]}" y1="112" x2="${XS[i]}" y2="196" style="stroke:var(--line);stroke-width:2;opacity:${pruned.includes(i)?0.3:1}"/>`}}
 h+=`<rect x="196" y="16" width="48" height="34" rx="8" style="fill:var(--bg2);stroke:var(--ink)"/><text x="220" y="39" text-anchor="middle" style="font:700 14px var(--f-mono);fill:var(--ink)">${root}</text><text x="262" y="30" style="font:600 12px var(--f-body);fill:var(--mute)">MAX</text>`;
 if(alpha!==null)h+=`<text x="262" y="46" style="font:700 12px var(--f-mono);fill:var(--acc)">α = ${alpha}</text>`;
 for(let k=0;k<3;k++)h+=`<circle cx="${MN[k]}" cy="112" r="20" style="fill:var(--bg2);stroke:var(--ink)"/><text x="${MN[k]}" y="117" text-anchor="middle" style="font:700 13px var(--f-mono);fill:var(--ink)">${mins[k]}</text><text x="${MN[k]-30}" y="100" style="font:600 12px var(--f-body);fill:var(--mute)">${NAMES[k]}</text>`;
 h+=`<text x="4" y="117" style="font:600 12px var(--f-body);fill:var(--mute)">MIN</text>`;
 for(let i=0;i<9;i++){const s=seen.includes(i),p=pruned.includes(i);h+=`<rect x="${XS[i]-15}" y="196" width="30" height="28" rx="6" style="fill:${p?'var(--bg)':s?'var(--hot)':'var(--bg2)'};opacity:${s?0.9:1};stroke:var(--line)"/><text x="${XS[i]}" y="215" text-anchor="middle" style="font:700 13px var(--f-mono);fill:${p?'var(--mute)':s?'#fff':'var(--ink)'};${p?'text-decoration:line-through':''}">${LV[i]}</text>`}
 return h}
const SS=[
 ['The tree','Three moves for MAX, three replies for MIN each. Values are not known yet.','minimax works from the bottom up',[],['?','?','?'],'?',[],null,-1],
 ['Minimax: A','MIN picks the lowest of 5, 9, 2.','A = min(5, 9, 2) = 2',[0,1,2],['2','?','?'],'?',[],null,-1],
 ['Minimax: B and C','B = min(7, 8, 6) = 6. C = min(1, 10, 4) = 1.','B = 6 · C = 1',[0,1,2,3,4,5,6,7,8],['2','6','1'],'?',[],null,-1],
 ['Minimax: the root','MAX picks the highest: B.','<mark>value 6, play B</mark>',[0,1,2,3,4,5,6,7,8],['2','6','1'],'6',[],null,1],
 ['Alpha-beta: A','Same start. After A, MAX is sure of 2.','α = 2',[0,1,2],['2','?','?'],'?',[],2,-1],
 ['Alpha-beta: B','B is worth 6, better than 2. MAX is now sure of 6.','α = 6',[0,1,2,3,4,5],['2','6','?'],'?',[],6,-1],
 ['Alpha-beta: C','The first reply under C is 1, so C ≤ 1 ≤ α. Skip 10 and 4.','<mark>2 of 9 leaves never looked at</mark>',[0,1,2,3,4,5,6],['2','6','≤1'],'6',[7,8],6,1],
];
function draw(st){const s=SS[st];return tree(s[3],s[4],s[5],s[6],s[7],s[8])}
AM.stepper('absteps',{steps:SS.map(s=>[s[0],s[1],s[2]]),draw});
'''

CORE = open(os.path.join(os.path.dirname(__file__), "ttt_core.js")).read()
JS_LAB = CORE + r'''
const $=id=>document.getElementById(id);let b='.........',hint=false,last=null;
function status(){const w=twin(b);if(w)return w==='X'?'You win':'O wins';if(!tmoves(b).length)return 'Draw';return 'Your move (X)'}
function draw(){let h='';const over=twin(b)||!tmoves(b).length;
 h+=`<path d="M100 10V290M200 10V290M10 100H290M10 200H290" style="stroke:var(--ink);stroke-width:3;stroke-linecap:round"/>`;
 for(let i=0;i<9;i++){const x=50+(i%3)*100,y=50+Math.floor(i/3)*100,ch=b[i];
  h+=`<rect data-i="${i}" tabindex="0" x="${x-46}" y="${y-46}" width="92" height="92" rx="10" style="fill:transparent;cursor:${ch==='.'&&!over?'pointer':'default'}"><title>square ${i+1}</title></rect>`;
  if(ch!=='.')h+=`<text x="${x}" y="${y+20}" text-anchor="middle" style="font:700 56px var(--f-body);fill:${ch==='X'?'var(--hot)':'var(--acc)'};pointer-events:none">${ch}</text>`;
  else if(hint&&!over){const v=tmm(tput(b,i,'X'),'O',{n:0}),t=v>0?'win':v<0?'lose':'draw';h+=`<text x="${x}" y="${y+6}" text-anchor="middle" style="font:700 15px var(--f-body);fill:${v>0?'var(--hot)':v<0?'var(--mute)':'var(--ink)'};pointer-events:none">${t}</text>`}}
 $('tt').innerHTML=h;
 $('tt').querySelectorAll('rect[data-i]').forEach(el=>{const go=()=>{const i=+el.dataset.i;if(b[i]!=='.'||over)return;b=tput(b,i,'X');reply();draw()};el.onclick=go;el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}});
 $('ttres').innerHTML=`<div><span>Game</span><b class="num">${status()}</b></div>`+(last?`<div><span>O’s last move, positions visited</span><b class="num">minimax ${last.mm.toLocaleString('en')} · alpha-beta ${last.ab.toLocaleString('en')}</b></div>`:'');
}
function reply(){if(twin(b)||!tmoves(b).length)return;
 const c1={n:0};tmm(b,'O',c1);const c2={n:0};tab(b,'O',-2,2,c2);
 let best=null,bv=3;for(const i of tmoves(b)){const v=tmm(tput(b,i,'O'),'X',{n:0});if(v<bv){bv=v;best=i}}
 b=tput(b,best,'O');last={mm:c1.n,ab:c2.n}}
$('tthint').onclick=()=>{hint=!hint;$('tthint').setAttribute('aria-pressed',hint);$('tthint').textContent=hint?'Hide hints':'Show hints';draw()};
$('ttnew').onclick=()=>{b='.........';last=null;draw()};
draw();
'''

LESSON = dict(
    num=18, slug="18-game-search-mcts", stage=3, stage_name="Search and classical planning", concept="mcts",
    title="Game search: minimax, alpha-beta and Monte Carlo tree search", short="Game search and MCTS",
    lede="What if someone else moves between your moves, and wants you to lose? You will value a game tree with minimax, skip most of it with alpha-beta, play a perfect tic-tac-toe opponent, and see how Monte Carlo tree search judges positions by playing them out.",
    minutes=50, needs="needs Lesson 14",
    sections=S, route=ROUTE, quiz=QUIZ, js=[TREE, JS_LAB],
    notebook="lesson-18-game-search-mcts.ipynb",
    nb_intro="Now type it yourself. The notebook values the small tree, solves tic-tac-toe with minimax and alpha-beta and counts the positions each visits, checks which O replies lose, computes UCB scores, and runs Monte Carlo tree search on three positions.",
    keyterms=[("minimax", "minimax"), ("alpha-beta-pruning", "alpha-beta pruning"), ("evaluation-function", "evaluation function"), ("mcts", "Monte Carlo tree search"), ("ucb", "UCB")],
    prev=("Lesson 17 · Classical planning", "Facts, actions and PDDL.", "../17-classical-planning/"),
    next=("Lesson 19 · The neuron and its activations", "Stage 4 begins: neural networks.", "../19-neuron/"),
    next_text="This finishes Stage 3. Next, Stage 4 opens with Lesson 19: the neuron and its activations, the first step to the neural networks that later judge positions for search like this.",
    read='<a href="../../sources/#src-poole">Poole &amp; Mackworth</a>, chapter 14, section 14.3, Solving Perfect Information Games (minimax and alpha-beta), and <a href="../../sources/#src-suttonbarto">Sutton &amp; Barto, Reinforcement Learning</a>, chapter 8, section 8.11, Monte Carlo Tree Search. Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Game trees, minimax, alpha-beta pruning, evaluation functions and Monte Carlo tree search on one page. Prints on one sheet.",
    key_aria="UCB equals wins over visits plus c times the square root of log parent visits over visits",
    key=[(None, "UCB", "Score to pick", "the next move to try"), ("=", "w ÷ n", "Exploit", "win rate so far"), ("+", "c √(ln N ÷ n)", "Explore", "rarely tried moves")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>With an opponent, value positions by <a href="../../../glossary/#minimax">minimax</a>: max on your turn, min on theirs. <a href="../../../glossary/#alpha-beta-pruning">Alpha-beta</a> gets the same answer while skipping branches that cannot matter. When trees are too big, cut off with an <a href="../../../glossary/#evaluation-function">evaluation function</a>, or sample with <a href="../../../glossary/#mcts">MCTS</a>.</p>'),
     dict(h="Small tree", body='<table><tr><td>A</td><td class="eq">min(5, 9, 2) = 2</td></tr><tr><td>B</td><td class="eq">min(7, 8, 6) = 6</td></tr><tr><td>C</td><td class="eq">min(1, 10, 4) = 1</td></tr><tr><td>MAX</td><td class="eq">B, value 6</td></tr><tr><td>Alpha-beta</td><td>skips 2 leaves (4 if B first)</td></tr></table>'),
     dict(h="Tic-tac-toe", body='<table><tr><td>Value</td><td class="eq">draw (0)</td></tr><tr><td>Minimax visits</td><td class="eq">549,946</td></tr><tr><td>Alpha-beta visits</td><td class="eq">18,297</td></tr><tr><td>Distinct boards</td><td class="eq">5,478</td></tr><tr><td>UCB 6/10, 3/4, N 14</td><td class="eq">1.33, 1.90</td></tr></table>'),
     dict(h="MCTS loop", body='<ol><li>Select by <a href="../../../glossary/#ucb">UCB</a> down the tree.</li><li>Expand one untried move.</li><li>Simulate a random game.</li><li>Back up the result.</li></ol>'),
     dict(h="Watch out", body='<ul><li>Alpha-beta’s saving depends on move order.</li><li>A weak evaluation function makes a weak player.</li><li>Random playouts can mislead in sharp positions; more playouts or a learned policy help.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>def minimax(board, player):\n    if game_over(board): return score(board)          # +1, 0 or -1\n    values = [minimax(play(board, m, player), other(player)) for m in moves(board)]\n    return max(values) if player == "X" else min(values)</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson: the small tree, tic-tac-toe with minimax and alpha-beta, "
          "UCB scores and Monte Carlo tree search. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The small tree\n\nMAX chooses A, B or C; MIN then chooses one of three replies. Values are scores for MAX."),
 ("code", "import math, random\nTREE = {\"A\": [5, 9, 2], \"B\": [7, 8, 6], \"C\": [1, 10, 4]}\nmins = {k: min(v) for k, v in TREE.items()}\nprint(\"MIN values:\", mins, \"| MAX plays\", max(mins, key=mins.get), \"for\", max(mins.values()))\n\ndef alphabeta_small(order):\n    alpha, looked = -math.inf, 0\n    for k in order:\n        v = math.inf\n        for leaf in TREE[k]:\n            looked += 1; v = min(v, leaf)\n            if v <= alpha: break                 # MAX will never choose this move\n        alpha = max(alpha, v)\n    return alpha, looked\nfor order in (\"ABC\", \"BAC\"):\n    value, looked = alphabeta_small(order)\n    print(f\"alpha-beta, order {order}: value {value}, leaves looked at {looked} of 9\")"),
 ("md", "## 2. Tic-tac-toe, solved\n\nA board is a string of 9 characters, `.` for empty. Count the positions each method visits from the empty board."),
 ("code", "LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]\ndef winner(b):\n    for a, c, d in LINES:\n        if b[a] != \".\" and b[a] == b[c] == b[d]: return b[a]\nmoves = lambda b: [i for i in range(9) if b[i] == \".\"]\nplay = lambda b, i, p: b[:i] + p + b[i + 1:]\nother = lambda p: \"O\" if p == \"X\" else \"X\"\n\nvisited = 0\ndef minimax(b, p):\n    global visited; visited += 1\n    w = winner(b)\n    if w: return 1 if w == \"X\" else -1\n    if not moves(b): return 0\n    vals = [minimax(play(b, i, p), other(p)) for i in moves(b)]\n    return max(vals) if p == \"X\" else min(vals)\n\ndef alphabeta(b, p, alpha=-2, beta=2):\n    global visited; visited += 1\n    w = winner(b)\n    if w: return 1 if w == \"X\" else -1\n    if not moves(b): return 0\n    if p == \"X\":\n        v = -2\n        for i in moves(b):\n            v = max(v, alphabeta(play(b, i, p), \"O\", alpha, beta)); alpha = max(alpha, v)\n            if alpha >= beta: break\n        return v\n    v = 2\n    for i in moves(b):\n        v = min(v, alphabeta(play(b, i, p), \"X\", alpha, beta)); beta = min(beta, v)\n        if alpha >= beta: break\n    return v\n\nfor f in (minimax, alphabeta):\n    visited = 0\n    print(f\"{f.__name__:>9}: value {f('.' * 9, 'X')} | positions visited {visited:,}\")\n\nseen, stack = set(), [\".\" * 9]\nwhile stack:\n    b = stack.pop()\n    if b in seen: continue\n    seen.add(b)\n    if winner(b): continue\n    p = \"X\" if b.count(\"X\") == b.count(\"O\") else \"O\"\n    stack += [play(b, i, p) for i in moves(b)]\nprint(f\"different boards: {len(seen):,}\")"),
 ("code", "# X in opposite corners, O in the centre, O to move: which replies lose?\nb = \"X...O...X\"\nfor i in moves(b):\n    v = minimax(play(b, i, \"O\"), \"X\")\n    print(f\"O plays square {i}: {'X wins' if v > 0 else 'draw' if v == 0 else 'O wins'}\")"),
 ("md", "## 3. UCB scores"),
 ("code", "def ucb(wins, visits, parent, c=math.sqrt(2)):\n    return wins / visits + c * math.sqrt(math.log(parent) / visits)\nfor name, w, n in [(\"A\", 6, 10), (\"B\", 3, 4)]:\n    print(f\"move {name}: win rate {w / n:.2f} + explore {math.sqrt(2) * math.sqrt(math.log(14) / n):.2f} = UCB {ucb(w, n, 14):.3f}\")"),
 ("md", "## 4. Monte Carlo tree search\n\nOnly the rules are given: select by UCB, expand one move, play randomly to the end, back up the result. Each node counts wins for the player who moved into it."),
 ("code", "class Node:\n    def __init__(self, b, p, parent=None, move=None):\n        self.b, self.p, self.parent, self.move = b, p, parent, move\n        self.kids, self.n, self.w = [], 0, 0.0\n        self.untried = moves(b) if not winner(b) else []\n\ndef mcts(b, p, runs, rng, c=math.sqrt(2)):\n    root = Node(b, p)\n    for _ in range(runs):\n        node = root\n        while not node.untried and node.kids:                                  # 1 select\n            node = max(node.kids, key=lambda k: k.w / k.n + c * math.sqrt(math.log(node.n) / k.n))\n        if node.untried:                                                       # 2 expand\n            i = node.untried.pop(0)\n            child = Node(play(node.b, i, node.p), other(node.p), node, i)\n            node.kids.append(child); node = child\n        bb, pp = node.b, node.p                                                # 3 simulate\n        while not winner(bb) and moves(bb):\n            i = rng.choice(moves(bb)); bb = play(bb, i, pp); pp = other(pp)\n        w = winner(bb)\n        while node:                                                            # 4 back up\n            node.n += 1\n            mover = other(node.p)\n            node.w += 1 if w == mover else 0.5 if w is None else 0\n            node = node.parent\n    return root\n\nfor b, p, runs in [(\"XO..X.O..\", \"X\", 1000), (\".........\", \"X\", 3000), (\"X...O...X\", \"O\", 1000)]:\n    root = mcts(b, p, runs, random.Random(0))\n    kids = sorted(root.kids, key=lambda k: -k.n)\n    print(f\"{b} {p} to move, {runs} playouts: \" + \", \".join(f\"square {k.move}: {k.n} visits\" for k in kids))"),
 ("md", "## Try changing this\n\n- Change the order of moves in `alphabeta` to try the centre first, then corners, then edges. How many positions does it visit from the empty board?\n- Run MCTS with only 50 playouts on `XO..X.O..`. Does it still prefer square 8? Try c = 0 (no exploration) and c = 5.\n- Write an evaluation function for tic-tac-toe (open lines for X minus open lines for O) and a depth-2 minimax that uses it. Does it ever lose?"),
]

F = "../lessons/18-game-search-mcts/"
TERMS = [
 dict(id="minimax", name="Minimax", also="minimax search", defn="Valuing a game tree from the bottom up: at your turn take the highest child value, at the opponent’s turn the lowest. It gives the best score you can guarantee against a perfect opponent.",
      phys="Move C could score 10, but a sensible opponent holds it to 1, so you play B for a sure 6.", first=(F + "#minimax", "Lesson 18 · 2 Minimax"), rel=["alpha-beta-pruning", "evaluation-function", "state-space"]),
 dict(id="alpha-beta-pruning", name="Alpha-beta pruning", also="alpha-beta search", defn="Minimax that skips branches which cannot change the decision, by tracking the best score each side is already sure of (α for MAX, β for MIN). It returns the same move as minimax.",
      phys="Tic-tac-toe solved after visiting 18,297 positions instead of 549,946.", first=(F + "#alphabeta", "Lesson 18 · 3 Alpha-beta"), rel=["minimax"]),
 dict(id="evaluation-function", name="Evaluation function", also="static evaluation, position score", defn="A quick estimate of how good a game position is, used where the search must stop before the end of the game.",
      phys="Counting chess material: queen 9, rook 5, bishop and knight 3, pawn 1.", first=(F + "#limits", "Lesson 18 · 5 Too big to finish"), rel=["minimax", "heuristic"]),
 dict(id="mcts", name="Monte Carlo tree search", also="MCTS, UCT", defn="Game search that grows a tree by repeating select, expand, simulate (random playout) and back up, so that promising moves get most of the playouts. It needs only the rules, not an evaluation function.",
      phys="After 1,000 playouts, half of them went to the square that wins at once.", first=(F + "#mcts", "Lesson 18 · 6 Monte Carlo tree search"), rel=["ucb", "minimax"]),
 dict(id="ucb", name="UCB", also="upper confidence bound, UCT score", defn="A score for choosing which option to try next: its average reward plus a bonus that is large for options tried few times. It balances exploiting good options and exploring uncertain ones.",
      phys="A move that won 3 of 4 scores 1.90 and is tried before one that won 6 of 10 (1.33).", first=(F + "#mcts", "Lesson 18 · 6 Monte Carlo tree search"), rel=["mcts"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l18_yt.py"))
