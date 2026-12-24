"""Lesson 2 · Matrices. Every number on the page was recomputed with NumPy (see the notebook)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, fold

G = "../../glossary/#"

S = []
S.append(dict(id="table", toc="A table", h2="A table of numbers, with a job", body=f'''
  <p>Two shops sell the same three things. Their prices, in rupees, fit in a small table: one <b>row</b> per shop, one <b>column</b> per item.</p>
  <div class="scroll-x"><table class="wtab" style="max-width:520px"><thead><tr><th></th><th>bread</th><th>milk</th><th>eggs (dozen)</th></tr></thead>
  <tbody><tr><th>Shop A</th><td>60</td><td>120</td><td>300</td></tr><tr><th>Shop B</th><td>55</td><td>130</td><td>280</td></tr></tbody></table></div>
  <p>A grid of numbers like this is a <a href="{G}matrix">matrix</a>. We write it in brackets and give it a capital letter:</p>
  <div class="mathrow">P = <span class="mat" style="grid-template-columns:repeat(3,auto)"><span>60</span><span>120</span><span>300</span><span>55</span><span>130</span><span>280</span></span></div>
  <p>Its <a href="{G}shape">shape</a> is “2 by 3”, written 2×3: always <b>rows first, then columns</b>. One number inside is an <b>entry</b>. We name it by row and column: P<sub>12</sub> is row 1, column 2, which is Shop A’s milk, 120.</p>
  <div class="note"><p><b>What a matrix means in the real world:</b> it records <i>how much each input counts toward each output</i>. Here the inputs are items and the outputs are shops’ bills. In a neural network the inputs are readings or pixels and the outputs are scores. Same table, same job.</p></div>
  {quizbox("q1")}'''))

S.append(dict(id="rows", toc="Rows and columns", h2="Every row is a vector", body=f'''
  <p>Lesson 1 said a list of numbers is a vector. A matrix is just vectors stacked up.</p>
  <div class="cols">
   <div><h3>Read it by rows</h3><p>Row 1, (60, 120, 300), is Shop A’s price list. Row 2, (55, 130, 280), is Shop B’s. Each row is one arrow in “item space”, the same idea as the shopping list (2, 1, 3) in Lesson 1.</p></div>
   <div><h3>Read it by columns</h3><p>Column 1, (60, 55), is the price of bread at both shops. Columns compare the shops item by item; rows describe one shop at a time.</p></div>
  </div>
  <p>A single vector is a matrix too: (3, 2, 1) written as a column is a 3×1 matrix. That small fact is why the rules in the next sections cover vectors and matrices alike.</p>'''))

STEP = stepper_html("mvsteps", "Worked example: two shops, one shopping list",
    "Ali buys 3 bread, 2 milk and 1 dozen eggs: x = (3, 2, 1). What does that cost at each shop? Press Play, or use Back and Next.",
    "Step-through of the price matrix times the shopping list", "0 0 440 230")
S.append(dict(id="mxv", toc="Matrix × vector", h2="Matrix times vector: one dot product per row", body=f'''
  <p>You already know how to price one shop: multiply matching numbers and add, the <a href="../01-vectors/#dotintro">dot product from Lesson 1</a>. A matrix lets you price <b>every shop at once</b>.</p>
  {STEP}
  <h3 class="fh">Now the same thing as a formula</h3>
  <div class="cols">
   <div><h3>The rule</h3><p>Entry i of the answer is row i of the matrix dotted with the vector.</p><div class="eq">(Ax)<sub>i</sub> = a<sub>i1</sub>x<sub>1</sub> + a<sub>i2</sub>x<sub>2</sub> + … + a<sub>in</sub>x<sub>n</sub></div></div>
   <div><h3>The shape rule</h3><p>The vector needs one number per column. What comes out has one number per row.</p><div class="eq">(2×3) matrix · 3 numbers → 2 numbers</div></div>
  </div>
  <p class="small">If the sizes do not match, for example a 2×3 matrix and a list of 2 numbers, there is nothing to pair up and the product does not exist. NumPy then stops with a shape error, which is the most common bug in machine-learning code.</p>
  {quizbox("q2")}'''))

S.append(dict(id="layer", toc="A layer", h2="A neural network layer is one matrix multiply", body=f'''
  <p>A machine watches a motor with three sensors: temperature rise above normal (°C), vibration (mm/s) and extra current draw (A). It turns those 3 readings into 2 warning scores: <b>overheating</b> and <b>bearing wear</b>.</p>
  <p>Each score is a dot product of the readings with its own row of <a href="{G}weight">weights</a>, plus a <a href="{G}bias">bias</a> that shifts it. Stack the two rows and the whole step is one line:</p>
  <div class="eq">y = W x + b</div>
  <div class="lab2">
   <div>
    <div class="ctl"><label for="x1">Temperature rise</label><input id="x1" type="range" min="0" max="10" step="0.5" value="2"><output for="x1" id="o1">2 °C</output></div>
    <div class="ctl"><label for="x2">Vibration</label><input id="x2" type="range" min="0" max="10" step="0.5" value="5"><output for="x2" id="o2">5 mm/s</output></div>
    <div class="ctl"><label for="x3">Extra current</label><input id="x3" type="range" min="0" max="5" step="0.5" value="1"><output for="x3" id="o3">1 A</output></div>
    <div class="mathrow" style="font-size:15px">W = <span class="mat" style="grid-template-columns:repeat(3,auto)"><span>0.5</span><span>0</span><span>0.3</span><span>0</span><span>0.4</span><span>0.1</span></span> b = <span class="mat"><span>−1</span><span>−1</span></span></div>
   </div>
   <div class="res" id="layerres" aria-live="polite"></div>
  </div>
  <p>At the starting readings, x = (2, 5, 1): overheating = 0.5×2 + 0×5 + 0.3×1 − 1 = <b>0.3</b>, bearing wear = 0×2 + 0.4×5 + 0.1×1 − 1 = <b>1.1</b>. The zero in row 1 says vibration does not count toward overheating at all.</p>
  <div class="note"><p><b>Honest note:</b> these weights are made up so you can follow the sums. A real network <i>learns</i> its weights from examples; Lessons 3 and 4 show how, and Lesson 19 adds the small bend (the activation) that comes after Wx + b. A layer with 3 inputs and 2 outputs always has a 2×3 weight matrix: one row per output.</p></div>'''))

S.append(dict(id="geometry", toc="Moving arrows", h2="A matrix moves arrows: stretch, turn, flip", body=f'''
  <p>A 2×2 matrix takes any arrow in the flat plane and moves it to a new arrow. Try the presets, or type your own four numbers.</p>
  <div class="lab2">
   <svg id="tf" class="fig2" viewBox="0 0 360 360" role="img" aria-label="The plane before and after the matrix: the unit square becomes a parallelogram"></svg>
   <div>
    <div class="btns" id="tfpre"><button data-m="1,0,0,1">Do nothing</button><button data-m="2,0,0,1">Stretch sideways</button><button data-m="0,-1,1,0">Turn 90°</button><button data-m="1,1,0,1">Shear</button><button data-m="-1,0,0,1">Mirror</button><button data-m="1,2,0.5,1">Squash to a line</button></div>
    <div class="ctl"><label for="tfang">Turn by</label><input id="tfang" type="range" min="-180" max="180" step="5" value="0"><output id="tfango">0°</output></div>
    <div class="inputs4"><label>a <input id="ma" type="number" step="0.1" value="1"></label><label>b <input id="mb" type="number" step="0.1" value="0"></label><label>c <input id="mc" type="number" step="0.1" value="0"></label><label>d <input id="md" type="number" step="0.1" value="1"></label></div>
    <div class="res" id="tfres" aria-live="polite"></div>
   </div>
  </div>
  <p>Read the matrix as <span style="font-family:var(--f-mono)">[a b; c d]</span>. Here is the trick that makes any matrix easy to picture: <b>the first column (a, c) is where the arrow (1, 0) lands, and the second column (b, d) is where (0, 1) lands.</b> Every other arrow follows along, because (2, 1) is just 2 of the first plus 1 of the second.</p>
  <div class="ex">
   <div><h3>Turning a camera view</h3><p>A drone that yaws by an angle θ sees the world turned. The matrix [cos θ  −sin θ; sin θ  cos θ] turns every point by θ. Set “Turn by” to 90° and the first column becomes (0, 1).</p></div>
   <div><h3>Resizing a picture</h3><p>Stretching an image to twice its width is the matrix [2 0; 0 1] applied to every pixel position.</p></div>
   <div><h3>Squashing loses information</h3><p>“Squash to a line” sends the whole plane onto one line. Different arrows land on the same spot, so you can no longer tell where they started. Section 7 comes back to this.</p></div>
  </div>'''))

S.append(dict(id="mxm", toc="Matrix × matrix", h2="Matrix times matrix: many lists, or two moves, at once", body=f'''
  <p>Sara also goes shopping: 1 bread, 1 milk, 2 dozen eggs. Put both lists side by side as the columns of one matrix X, and one multiply prices both people at both shops:</p>
  <div class="mathrow"><span class="mat" style="grid-template-columns:repeat(3,auto)"><span>60</span><span>120</span><span>300</span><span>55</span><span>130</span><span>280</span></span> <span>×</span> <span class="mat" style="grid-template-columns:repeat(2,auto)"><span>3</span><span>1</span><span>2</span><span>1</span><span>1</span><span>2</span></span> <span>=</span> <span class="mat" style="grid-template-columns:repeat(2,auto)"><span>720</span><span>780</span><span>705</span><span>745</span></span></div>
  <p>Each entry is <b>one row of the left matrix dotted with one column of the right</b>. Row “Shop B” · column “Sara” = 55×1 + 130×1 + 280×2 = 745. The answer reads like a table: shops down the side, people across the top. Ali saves 15 rupees at Shop B, and Sara saves 35.</p>
  <div class="cols">
   <div><h3>The shape rule</h3><div class="eq">(m×n) · (n×p) → (m×p)</div><p>The two inner sizes must be equal (here both 3: items). The outer sizes give the answer’s shape.</p></div>
   <div><h3>Why AI uses it</h3><p>A network rarely sees one input at a time. It stacks a batch of inputs as columns (or rows) and runs the whole batch through a layer in one matrix multiply, which is what graphics chips and CPUs do fastest.</p></div>
  </div>
  <h3 class="fh">Two moves in a row, and why order matters</h3>
  <p>Matrices also chain moves. Let T = turn 90° = [0 −1; 1 0] and S = stretch sideways = [2 0; 0 1]. Follow the arrow (1, 0):</p>
  <ul class="work"><li>Stretch, then turn: (1, 0) → (2, 0) → (0, 2).</li><li>Turn, then stretch: (1, 0) → (0, 1) → (0, 1).</li></ul>
  <p>Different answers. In symbols, “stretch then turn” is T S (the matrix nearest the arrow acts first), and T S = [0 −1; 2 0] while S T = [0 −2; 1 0]. So for matrices, <b>A B is usually not B A</b>. With plain numbers 2×3 = 3×2, but with moves, turning then stretching is not stretching then turning, as anyone who has rotated and resized a photo knows.</p>
  {quizbox("q3")}'''))

S.append(dict(id="transpose", toc="Transpose, identity", h2="Two special matrices: the transpose and the identity", body=f'''
  <div class="cols">
   <div><h3>Transpose: swap rows and columns</h3><p>The <a href="{G}transpose">transpose</a> Pᵀ turns rows into columns. The 2×3 price table becomes a 3×2 table with items down the side. A dot product is often written with it: a·b = aᵀb, a row times a column.</p>
   <div class="mathrow" style="font-size:15px">Pᵀ = <span class="mat" style="grid-template-columns:repeat(2,auto)"><span>60</span><span>55</span><span>120</span><span>130</span><span>300</span><span>280</span></span></div></div>
   <div><h3>Identity: the “do nothing” matrix</h3><p>The <a href="{G}identity-matrix">identity matrix</a> I has 1s down the diagonal and 0s elsewhere. I x = x for every x, just as 1 × 7 = 7. Its columns are (1, 0) and (0, 1), so by the trick in section 5 nothing moves.</p>
   <div class="mathrow" style="font-size:15px">I = <span class="mat" style="grid-template-columns:repeat(2,auto)"><span>1</span><span>0</span><span>0</span><span>1</span></span></div></div>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet matrices every day", body=f'''
  <div class="ex">
   <div><h3>A photo</h3><p>A black-and-white photo 640 pixels wide and 480 high is a 480×640 matrix of brightness values from 0 to 255: 307,200 numbers. A colour photo is three such matrices, one each for red, green and blue.</p></div>
   <div><h3>Colour to grey</h3><p>A common rule (ITU-R BT.601) makes grey = 0.299 R + 0.587 G + 0.114 B. That is a 1×3 matrix times each pixel. Orange (255, 128, 0) becomes about 151.</p></div>
   <div><h3>Who likes what</h3><p>Viewers down the side, films across the top, a rating in each box: a recommender starts from this matrix and looks for viewers whose rows point the same way (cosine, Lesson 1).</p></div>
   <div><h3>Turning sensor readings</h3><p>A drone’s sensors measure in the drone’s own frame. A rotation matrix turns those readings into north-east-down before the controller uses them (Stage 8).</p></div>
   <div><h3>Every layer of every model</h3><p>Lesson 1’s mini search, a neuron, attention and the language model you run in Stage 6 all spend most of their time on matrix multiplies.</p></div>
   <div><h3>How big, how slow</h3><p>A layer from 4,096 inputs to 4,096 outputs has 4,096 × 4,096 = 16,777,216 weights. Stored as 4-byte numbers that is about 67 MB, and each input needs about 16.8 million multiply-adds. Counting this way is how you check whether a model fits a small edge board.</p></div>
  </div>'''))

S.append(dict(id="solve", toc="Solve", num=False, fold=True, h2="Undoing a matrix: solving equations", body=f'''
  <p>2 pencils and 1 eraser cost 50 rupees; 1 pencil and 3 erasers cost 50 rupees. What does each cost? Write it as a matrix times the unknown prices (p, e):</p>
  <div class="mathrow"><span class="mat" style="grid-template-columns:repeat(2,auto)"><span>2</span><span>1</span><span>1</span><span>3</span></span> <span>×</span> <span class="mat"><span>p</span><span>e</span></span> <span>=</span> <span class="mat"><span>50</span><span>50</span></span></div>
  <p>The <a href="{G}inverse">inverse</a> A⁻¹ is the matrix that undoes A, so p and e = A⁻¹ × (50, 50). Here A⁻¹ = [0.6 −0.2; −0.2 0.4], which gives (20, 10): a pencil costs 20 and an eraser 10. Check: 2×20 + 10 = 50 and 20 + 3×10 = 50.</p>
  <p>Not every matrix has an inverse. “Squash to a line” in section 5 sends different arrows to the same place, and no matrix can split them apart again. In code you rarely compute A⁻¹ itself; <code>np.linalg.solve(A, b)</code> finds the answer more accurately. This is chapter 2 of the free MML book if you want more.</p>'''))

ROUTE = [("Read the table", "Sections 1–2 · rows, columns, shape", ["table", "rows"]),
         ("Multiply", "Sections 3–4 · one worked example, then a network layer", ["mxv", "layer"]),
         ("Move and combine", "Sections 5–7 · arrows, two moves, special matrices", ["geometry", "mxm", "transpose"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["The price table has 2 shops (rows) and 3 items (columns). What is its shape?", ["3×2", "2×3", "6", "5"], 1, "Rows first, then columns: 2 rows, 3 columns.",
   ["That puts columns first. The rule is rows first, then columns.", None, "6 is how many numbers are inside, not the shape.", "Adding the sizes does not give a shape. Write rows×columns."]],
  ["In the price table, what is P₂₃ (row 2, column 3)?", ["130", "300", "280", "55"], 2, "Row 2 is Shop B, column 3 is eggs: 280.",
   ["130 is row 2, column 2 (Shop B’s milk).", "300 is row 1, column 3 (Shop A’s eggs). Rows come first.", None, "55 is row 2, column 1 (Shop B’s bread)."]],
 ],
 "q2": [
  ["P = [60 120 300; 55 130 280]. What is P × (1, 0, 0)?", ["(60, 55)", "(60, 120, 300)", "(1, 0, 0)", "115"], 0, "Row 1 · (1, 0, 0) = 60 and row 2 · (1, 0, 0) = 55: multiplying by (1, 0, 0) picks out the first column.",
   [None, "That is row 1. Each row gives one number of the answer, so the answer has 2 numbers.", "The list does not come back unchanged; each row is dotted with it.", "115 adds the first column. The answer keeps one number per row: (60, 55)."]],
  ["A 2×3 matrix times a list of 3 numbers gives…", ["3 numbers", "2 numbers", "6 numbers", "1 number"], 1, "One dot product per row, and there are 2 rows.",
   ["The 3 is used up pairing with the columns. What is left is one number per row.", None, "6 would be one number per entry. Each row adds its products into one number.", "One number per row, not one in total."]],
  ["What is [2 0; 0 3] × (1, 1)?", ["(2, 3)", "(1, 1)", "(3, 2)", "5"], 0, "Row 1: 2×1 + 0×1 = 2. Row 2: 0×1 + 3×1 = 3.",
   [None, "That is what the identity matrix does. This one stretches across by 2 and up by 3.", "The rows are swapped. Row 1 gives the first number: 2×1 + 0×1 = 2.", "5 adds everything. Keep one number per row."]],
 ],
 "q3": [
  ["Can you multiply a 2×3 matrix by another 2×3 matrix (in that order)?", ["Yes, the shapes are the same", "No, the inner sizes 3 and 2 differ", "Yes, the answer is 2×3", "Only if every entry is positive"], 1, "(2×3)(2×3): the inner sizes are 3 and 2. Each row of the first has 3 numbers but each column of the second has only 2, so they cannot pair up.",
   ["Same shape is not the rule. The inner sizes must match.", None, "There is no answer: the rows (3 numbers) and columns (2 numbers) cannot be paired.", "Signs do not matter, only the sizes."]],
  ["What shape is (4×5) × (5×2)?", ["5×5", "4×2", "2×4", "20×10"], 1, "The inner 5s match and drop out; the outer sizes give 4×2.",
   ["The matching inner sizes are used up. Keep the outer ones.", None, "Order stays the same: rows of the first, columns of the second.", "Shapes do not multiply. Keep the outer sizes, 4 and 2."]],
 ],
 "final": [
  ["A matrix has 3 rows and 4 columns. Its shape is…", ["4×3", "3×4", "12", "7"], 1, "Rows first, then columns.",
   ["That puts columns first.", None, "12 is the number of entries, not the shape.", "Adding the sizes does not give a shape."]],
  ["[1 2; 3 4] × (1, 1) = ?", ["(3, 7)", "(4, 6)", "(1, 2, 3, 4)", "10"], 0, "Row 1: 1 + 2 = 3. Row 2: 3 + 4 = 7.",
   [None, "(4, 6) adds down the columns. Each answer number comes from a row.", "The matrix does not unroll. Each row is dotted with (1, 1).", "10 adds every entry. Keep one number per row."]],
  ["A layer takes 3 readings and gives 2 scores. Its weight matrix W has shape…", ["3×2", "2×3", "3×3", "2×2"], 1, "One row per output (2) and one column per input (3).",
   ["Then W x would need a list of 2 numbers. W needs one column per input: 3.", None, "That would turn 3 readings into 3 outputs.", "That would take 2 inputs, not 3."]],
  ["Shop prices (2 shops × 3 items) times lists (3 items × 2 people) gives…", ["a 3×3 table, one row per item", "a 2×2 table of bills", "one grand total for everyone", "a 2×3 table of shop prices"], 1, "(2×3)(3×2) → 2×2: each shop’s bill for each person, shops down the side and people across the top.",
   ["The inner size, items, is used up by the dot products.", None, "Each shop–person pair gets its own bill, so there are 4 numbers.", "That keeps the items, but they were summed into the bills."]],
  ["Where does [2 0; 0 3] send the arrow (1, 1)?", ["(1, 1)", "(2, 3)", "(3, 2)", "(2, 0)"], 1, "It stretches across by 2 and up by 3.",
   ["Only the identity leaves arrows alone.", None, "The first number comes from row 1: 2×1 + 0×1 = 2.", "That is where (1, 0) goes. (1, 1) also gets the second column, (0, 3)."]],
  ["You turn a shape by 90° and then stretch it sideways. Is that the same as stretching first, then turning?", ["Yes, order never matters for moves", "No: order usually changes the result", "Only when the shape is a square", "Yes, if both matrices are 2×2"], 1, "(1, 0): stretch then turn gives (0, 2); turn then stretch gives (0, 1). AB is usually not BA.",
   ["That is true for plain numbers, not for moves. Try it with the arrow (1, 0).", None, "Any shape, even a single arrow, shows the difference.", "Being 2×2 makes the product possible, not the same both ways."]],
  ["What does the identity matrix I do to a vector x?", ["Flips it to the other side", "Leaves it unchanged", "Sets every entry to zero", "Doubles its length"], 1, "I x = x, like multiplying a number by 1.",
   ["Flipping needs a −1 on the diagonal.", None, "That would be the all-zero matrix.", "That would be 2 on the diagonal, 2I."]],
  ["In the 2×2 matrix [a b; c d], where does the arrow (1, 0) land?", ["(a, b)", "(a, c)", "(b, d)", "(c, d)"], 1, "It lands on the first column, (a, c).",
   ["(a, b) is the first row. Arrows land on columns.", None, "That is where (0, 1) lands: the second column.", "That is the second row."]],
 ],
}

JS_STEP = r'''
const P=[[60,120,300],[55,130,280]],x=[3,2,1];
const cx=[40,92,144],ry=[95,135],vx=222,vy=[75,115,155],rx=330;
const S=[
 ['The table and the list','Prices P (2 shops × 3 items) and Ali’s list x = (3, 2, 1). The answer will be one bill per shop.','P x = ?'],
 ['Row 1 meets the list','Shop A’s row lines up with the list: bread with bread, milk with milk, eggs with eggs.','<mark>60×3 + 120×2 + 300×1</mark>'],
 ['Add up row 1','Multiply each pair and add: that is the dot product from Lesson 1.','180 + 240 + 300 = <mark>720</mark>'],
 ['Row 2 meets the list','Now Shop B’s row, with the same list.','<mark>55×3 + 130×2 + 280×1</mark>'],
 ['Add up row 2','Same recipe, Shop B’s prices.','165 + 260 + 280 = <mark>705</mark>'],
 ['One dot product per row','Two rows gave two bills. Ali saves 15 rupees at Shop B.','P x = (720, 705) · (2×3) times 3 numbers → 2 numbers'],
];
function draw(st){
 const hr = st===1||st===2?0:st===3||st===4?1:-1;
 let h=`<text x="10" y="40" class="mut">prices P</text><text x="${vx-12}" y="40" class="mut">list x</text><text x="${rx-14}" y="40" class="mut">bills</text>`;
 h+=`<path d="M28 68v84M28 68h6M28 152h6M170 68v84M170 68h-6M170 152h-6" class="ink" fill="none" stroke-width="2"/>`;
 h+=`<path d="M206 55v118M206 55h6M206 173h6M248 55v118M248 55h-6M248 173h-6" class="ink" fill="none" stroke-width="2"/>`;
 h+=`<path d="M306 68v84M306 68h6M306 152h6M372 68v84M372 68h-6M372 152h-6" class="ink" fill="none" stroke-width="2"/>`;
 if(hr>=0){h+=`<rect x="32" y="${ry[hr]-19}" width="134" height="26" rx="5" style="fill:var(--hot-soft)"/><rect x="${vx-14}" y="55" width="40" height="116" rx="5" style="fill:var(--acc-soft)"/>`;}
 P.forEach((r,i)=>r.forEach((v,j)=>{h+=`<text x="${cx[j]+18}" y="${ry[i]}" text-anchor="end" style="font:600 16px var(--f-mono)">${v}</text>`}));
 x.forEach((v,j)=>{h+=`<text x="${vx+6}" y="${vy[j]+4}" text-anchor="end" style="font:600 16px var(--f-mono)">${v}</text>`});
 h+=`<text x="${270}" y="118" style="font:600 20px var(--f-mono)">=</text>`;
 const out=[st>=2?720:null,st>=4?705:null];
 out.forEach((v,i)=>{h+=`<text x="${rx+28}" y="${ry[i]}" text-anchor="end" style="font:600 16px var(--f-mono)" class="${v?'':'mut'}">${v??'?'}</text>`});
 if(hr>=0){x.forEach((v,j)=>{h+=`<text x="${cx[j]+18}" y="${ry[hr]+(hr?27:21)}" text-anchor="end" class="facc" style="font:700 13px var(--f-mono)">×${v}</text>`});}
 h+=`<text x="10" y="215" class="mut">row ${hr>=0?hr+1:'1 and 2'} · list → ${hr===0?'Shop A':hr===1?'Shop B':'one bill per shop'}</text>`;
 return h;
}
AM.stepper('mvsteps',{steps:S,draw});
'''

JS_LAYER = r'''
const W=[[0.5,0,0.3],[0,0.4,0.1]],b=[-1,-1],names=['Overheating','Bearing wear'],units=[' °C',' mm/s',' A'];
const f=AM.fmt;
function upd(){
 const x=[1,2,3].map(i=>+document.getElementById('x'+i).value);
 x.forEach((v,i)=>document.getElementById('o'+(i+1)).textContent=v+units[i]);
 document.getElementById('layerres').innerHTML=W.map((r,i)=>{const y=r[0]*x[0]+r[1]*x[1]+r[2]*x[2]+b[i];
  return `<div><span>${names[i]} score</span><b class="big">${f(y,2)}</b><span class="num">${r.map((w,j)=>w+'×'+x[j]).join(' + ')} − 1</span></div>`}).join('');
}
AM.sliders(['x1','x2','x3'],upd);
'''

JS_TF = r'''
const $=id=>document.getElementById(id),svg=$('tf'),f=AM.fmt;
const S=34,O=180,X=x=>O+x*S,Y=y=>O-y*S;
function get(){return ['ma','mb','mc','md'].map(i=>+$(i).value||0)}
function set(m){['ma','mb','mc','md'].forEach((i,k)=>$(i).value=Math.round(m[k]*1000)/1000);draw()}
function arrow(v,cls,lab,dx=6,dy=-6){return `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(v[0])}" y2="${Y(v[1])}" class="${cls}" stroke-width="3" marker-end="url(#tm-${cls})"/><text x="${X(v[0])+dx}" y="${Y(v[1])+dy}" class="f${cls}" style="font-weight:700">${lab}</text>`}
function draw(){
 const [a,b,c,d]=get(),M=v=>[a*v[0]+b*v[1],c*v[0]+d*v[1]];
 let h=`<defs>${['ink','acc','hot'].map(k=>`<marker id="tm-${k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" class="f${k}"/></marker>`).join('')}</defs>`;
 for(let i=-5;i<=5;i++){h+=`<line x1="${X(i)}" y1="${Y(-5.2)}" x2="${X(i)}" y2="${Y(5.2)}" class="gr"/><line x1="${X(-5.2)}" y1="${Y(i)}" x2="${X(5.2)}" y2="${Y(i)}" class="gr"/>`}
 h+=`<line x1="${X(-5.2)}" y1="${Y(0)}" x2="${X(5.2)}" y2="${Y(0)}" class="ax"/><line x1="${X(0)}" y1="${Y(-5.2)}" x2="${X(0)}" y2="${Y(5.2)}" class="ax"/>`;
 // transformed grid lines
 for(let i=-5;i<=5;i++){const p=M([i,-5]),q=M([i,5]),r=M([-5,i]),s=M([5,i]);h+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(q[0])}" y2="${Y(q[1])}" class="acc" stroke-width="1" opacity=".25"/><line x1="${X(r[0])}" y1="${Y(r[1])}" x2="${X(s[0])}" y2="${Y(s[1])}" class="acc" stroke-width="1" opacity=".25"/>`}
 h+=`<path d="M${X(0)} ${Y(0)}H${X(1)}V${Y(1)}H${X(0)}Z" fill="none" class="ink" stroke-dasharray="4 3"/>`;
 const sq=[[0,0],[1,0],[1,1],[0,1]].map(M);h+=`<path d="M${sq.map(p=>X(p[0])+' '+Y(p[1])).join('L')}Z" style="fill:var(--acc-soft);opacity:.8"/>`;
 const v=[2,1],mv=M(v);
 h+=`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(v[0])}" y2="${Y(v[1])}" class="ink" stroke-width="1.5" stroke-dasharray="4 3" opacity=".5"/>`;
 h+=arrow(mv,'ink','v');h+=arrow([a,c],'hot','i');h+=arrow([b,d],'acc','j');
 svg.innerHTML=h;
 $('tfres').innerHTML=`<div><span>(1, 0) lands on the 1st column</span><b class="num" style="color:var(--hot)">(${f(a,2)}, ${f(c,2)})</b></div><div><span>(0, 1) lands on the 2nd column</span><b class="num" style="color:var(--acc)">(${f(b,2)}, ${f(d,2)})</b></div><div><span>v = (2, 1) = 2 × 1st + 1 × 2nd</span><b class="num">(${f(mv[0],2)}, ${f(mv[1],2)})</b></div>`;
}
document.querySelectorAll('#tfpre button').forEach(bt=>bt.onclick=()=>{set(bt.dataset.m.split(',').map(Number));$('tfang').value=0;$('tfango').textContent='0°'});
$('tfang').oninput=e=>{const t=+e.target.value*Math.PI/180;$('tfango').textContent=e.target.value+'°';set([Math.cos(t),-Math.sin(t),Math.sin(t),Math.cos(t)])};
['ma','mb','mc','md'].forEach(i=>$(i).oninput=draw);
draw();
'''

CSS = '''.inputs4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:12px 0 6px}
.inputs4 label{font-size:13px;color:var(--mute)}
.inputs4 input{width:100%;font:16px var(--f-mono);padding:9px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);min-height:44px}
#layerres .num{font-size:13px;color:var(--mute);display:block;margin-top:6px}
.wtab th,.wtab td{text-align:right}.wtab tbody th{text-align:left;color:var(--ink)}'''

LESSON = dict(
    num=2, slug="02-matrices", stage=1, stage_name="Math foundations", concept="mat",
    title="Matrices: many dot products at once", short="Matrices",
    lede="How does a network turn 3 sensor readings into 2 warning scores in one step? A table of numbers, used the right way, is just many dot products done together. You will price two shops by hand, build a tiny network layer, and watch a matrix move arrows.",
    minutes=45, needs="needs Lesson 1",
    sections=S, route=ROUTE, quiz=QUIZ, css=CSS, js=[JS_STEP, JS_LAYER, JS_TF],
    notebook="lesson-02-matrices.ipynb",
    nb_intro="Now type it yourself. The notebook prices the two shops with loops and then with one NumPy multiply, builds the warning layer, draws what a matrix does to the plane, shows that order matters, solves the pencil puzzle, and times a big multiply on your own CPU.",
    keyterms=[("matrix", "matrix"), ("shape", "shape"), ("matrix-vector-product", "matrix × vector"), ("matrix-multiplication", "matrix × matrix"),
              ("weight", "weight"), ("bias", "bias"), ("layer", "layer"), ("transpose", "transpose"), ("identity-matrix", "identity matrix"), ("inverse", "inverse")],
    prev=("Lesson 1 · Vectors", "The dot product this lesson repeats row by row.", "../01-vectors/"),
    next=("Lesson 3 · Derivatives", "How a small change in a weight changes the answer.", "../03-derivatives/"),
    next_text="Next, Lesson 3: derivatives and the chain rule, the tool that tells a network which way to change each weight in W.",
    read='<a href="../../sources/#src-mml">Mathematics for Machine Learning</a>, chapter 2, sections 2.1 and 2.2 (systems of equations, matrices) and 2.7 (linear mappings). Free, and more formal than this page, so read it after the lesson.',
)

CHEAT = dict(
    lede="Matrices, matrix × vector, matrix × matrix and the shape rule on one page. Prints on one sheet.",
    key_aria="y equals W times x plus b",
    key=[(None, "y", "The outputs", "one number per row of W"), ("=", "W x", "Matrix × input", "one dot product per row"), ("+", "b", "The bias", "shifts each output")],
    boxes=[
     dict(wide=True, h="The big idea", body=f'<p>A <a href="../../../glossary/#matrix">matrix</a> is a table of numbers that says how much each input counts toward each output. Multiplying it by a vector is one dot product per row. A neural network layer is exactly that, plus a bias.</p>'),
     dict(h="Reading a matrix", body='<table><tr><td>Shape</td><td>rows × columns: 2 shops × 3 items is 2×3</td></tr><tr><td>Entry</td><td>A<sub>ij</sub> = row i, column j</td></tr><tr><td>Row</td><td>one output’s weights (a shop’s prices)</td></tr><tr><td>Column</td><td>one input across all outputs (bread at every shop)</td></tr><tr><td>Vector</td><td>a matrix with one column</td></tr></table>'),
     dict(h="Multiplying", body='<table><tr><td>Matrix × vector</td><td class="eq">(Ax)ᵢ = Σⱼ aᵢⱼ xⱼ</td></tr><tr><td>Shape</td><td class="eq">(m×n) · n → m</td></tr><tr><td>Matrix × matrix</td><td class="eq">(AB)ᵢⱼ = row i of A · column j of B</td></tr><tr><td>Shape</td><td class="eq">(m×n)(n×p) → m×p</td></tr><tr><td>Order</td><td>AB is usually not BA</td></tr></table>'),
     dict(h="Worked numbers", body='<table><tr><td>Bills</td><td class="eq">[60 120 300; 55 130 280]·(3,2,1) = (720, 705)</td></tr><tr><td>Layer</td><td class="eq">W x + b with x = (2,5,1) → (0.3, 1.1)</td></tr><tr><td>Stretch</td><td class="eq">[2 0; 0 3]·(1,1) = (2, 3)</td></tr><tr><td>Turn 90°</td><td class="eq">[0 −1; 1 0]·(1,0) = (0, 1)</td></tr><tr><td>Solve</td><td class="eq">[2 1; 1 3]·(p,e) = (50,50) → (20, 10)</td></tr></table>'),
     dict(h="Special matrices", body='<ul><li><b>Identity I:</b> 1s on the diagonal; I x = x.</li><li><b>Transpose Aᵀ:</b> rows become columns; a·b = aᵀb.</li><li><b>Inverse A⁻¹:</b> undoes A, if it can be undone. Squashing to a line cannot.</li><li><b>Rotation by θ:</b> [cos θ −sin θ; sin θ cos θ].</li></ul>'),
     dict(h="What it means physically", body='<ul><li>Columns of a 2×2 matrix are where (1, 0) and (0, 1) land.</li><li>A layer with n inputs and m outputs has an m×n weight matrix.</li><li>A 4096×4096 layer: 16.8 million weights, about 67 MB as float32.</li><li>A grey photo is a matrix of brightness values 0 to 255.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>import numpy as np\nP = np.array([[60, 120, 300], [55, 130, 280]])\nx = np.array([3, 2, 1])\nP @ x                # array([720, 705])\nP.shape, P.T.shape   # (2, 3) (3, 2)\nnp.linalg.solve([[2, 1], [1, 3]], [50, 50])   # array([20., 10.])</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It follows the lesson's sections: "
          "a table of numbers, matrix times vector, a network layer, moving arrows, matrix times matrix, special matrices, real-world uses, "
          "and solving equations. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. A table of numbers\n\nTwo shops, three items. One **row** per shop, one **column** per item. The shape is rows × columns."),
 ("code", "P = np.array([[60, 120, 300],     # Shop A: bread, milk, eggs\n              [55, 130, 280]])    # Shop B\nprint(P)\nprint(\"shape:\", P.shape)            # (rows, columns)\nprint(\"row 1, column 2:\", P[0, 1])   # Python counts from 0, so P[0, 1] is P_12 in the lesson"),
 ("md", "## 2. Every row is a vector\n\nA row is one shop's price list; a column is one item's price at every shop."),
 ("code", "print(\"Shop A's row:\", P[0])\nprint(\"bread at both shops (column 1):\", P[:, 0])"),
 ("md", "## 3. Matrix times vector: one dot product per row\n\nAli buys 3 bread, 2 milk, 1 dozen eggs. First by hand with loops, exactly like the step-through on the lesson page, then with one NumPy multiply."),
 ("code", "x = np.array([3, 2, 1])\n\nbills = []\nfor i, row in enumerate(P):\n    parts = [int(row[j] * x[j]) for j in range(3)]\n    print(f\"row {i + 1}: \" + \" + \".join(f\"{row[j]}x{x[j]}\" for j in range(3)) + f\" = {' + '.join(map(str, parts))} = {sum(parts)}\")\n    bills.append(sum(parts))\n\nprint(\"by hand:\", bills)\nprint(\"NumPy  :\", P @ x)            # @ means matrix multiply\nassert list(P @ x) == bills"),
 ("md", "The shape rule: a (2×3) matrix needs a list of 3 numbers and gives back 2. A list of the wrong length is the most common error in machine-learning code. Run the next cell to see the message NumPy gives."),
 ("code", "try:\n    P @ np.array([1, 2])\nexcept ValueError as e:\n    print(\"ValueError:\", e)"),
 ("md", "## 4. A neural network layer is one matrix multiply\n\nThree sensor readings (temperature rise in °C, vibration in mm/s, extra current in A) become two warning scores. The weights are made up so you can follow the sums; a real network learns them (Lessons 3 and 4)."),
 ("code", "W = np.array([[0.5, 0.0, 0.3],     # overheating\n              [0.0, 0.4, 0.1]])    # bearing wear\nb = np.array([-1.0, -1.0])\nreadings = np.array([2.0, 5.0, 1.0])\n\ny = W @ readings + b\nprint(\"scores:\", y)                 # [0.3 1.1]\nprint(\"W has shape\", W.shape, \"= (outputs, inputs)\")"),
 ("md", "Move the sliders to change the readings."),
 ("code", "def layer(temp=2.0, vib=5.0, amps=1.0):\n    y = W @ np.array([temp, vib, amps]) + b\n    print(f\"overheating {y[0]:.2f} | bearing wear {y[1]:.2f}\")\n\nwidgets.interact(layer, temp=(0, 10, 0.5), vib=(0, 10, 0.5), amps=(0, 5, 0.5));"),
 ("md", "## 5. A matrix moves arrows\n\nThe columns of a 2×2 matrix are where (1, 0) and (0, 1) land. The plot shows the unit square before (dashed) and after (filled)."),
 ("code", "def show(M, title):\n    M = np.array(M, dtype=float)\n    sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]])\n    out = M @ sq\n    fig, ax = plt.subplots(figsize=(3.2, 3.2))\n    ax.plot(*sq, \"k--\", lw=1)\n    ax.fill(*out, alpha=0.3)\n    ax.arrow(0, 0, *M[:, 0], color=\"crimson\", width=0.03, length_includes_head=True)\n    ax.arrow(0, 0, *M[:, 1], color=\"navy\", width=0.03, length_includes_head=True)\n    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_aspect(\"equal\"); ax.grid(alpha=0.3)\n    ax.set_title(title)\n    plt.show()\n\nshow([[2, 0], [0, 1]], \"stretch sideways\")\nshow([[0, -1], [1, 0]], \"turn 90 degrees\")\nshow([[1, 2], [0.5, 1]], \"squash to a line\")"),
 ("code", "def turn(angle=30):\n    t = np.radians(angle)\n    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])\n    print(\"R =\", np.round(R, 3).tolist(), \"| (1, 0) lands on\", np.round(R @ [1, 0], 3))\n    show(R, f\"turn by {angle} degrees\")\n\nwidgets.interact(turn, angle=(-180, 180, 5));"),
 ("md", "## 6. Matrix times matrix\n\nPut Ali's and Sara's lists side by side as columns. One multiply gives every shop's bill for every person."),
 ("code", "X = np.array([[3, 1],      # bread: Ali, Sara\n              [2, 1],      # milk\n              [1, 2]])     # eggs\nbills = P @ X\nprint(bills)                       # rows = shops, columns = people\nprint(\"shape:\", P.shape, \"x\", X.shape, \"->\", bills.shape)\nprint(\"Shop B, Sara:\", 55*1 + 130*1 + 280*2)"),
 ("md", "Order matters: turn then stretch is not stretch then turn. The matrix nearest the arrow acts first."),
 ("code", "T = np.array([[0, -1], [1, 0]])     # turn 90 degrees\nS = np.array([[2, 0], [0, 1]])      # stretch sideways\nv = np.array([1, 0])\nprint(\"stretch, then turn:\", T @ (S @ v), \"  T S =\", (T @ S).tolist())\nprint(\"turn, then stretch:\", S @ (T @ v), \"  S T =\", (S @ T).tolist())"),
 ("md", "## 7. Transpose and identity"),
 ("code", "print(\"P transposed:\\n\", P.T, \"shape\", P.T.shape)\nI = np.eye(2)\nprint(\"I @ (5, 7) =\", I @ np.array([5, 7]))\na, c = np.array([1, 2]), np.array([3, 4])\nprint(\"a.c =\", a @ c, \"= a^T c\")"),
 ("md", "## 8. Real world: a photo is a matrix, and grey is a 1×3 matrix\n\nWe make a tiny colour picture from random numbers (no download needed) and turn it grey with the BT.601 rule."),
 ("code", "rng = np.random.default_rng(0)\nimg = rng.integers(0, 256, size=(4, 6, 3))          # 4 rows, 6 columns, (R, G, B)\ngrey_rule = np.array([0.299, 0.587, 0.114])\ngrey = img @ grey_rule                              # one 1x3 multiply per pixel\nprint(\"colour shape:\", img.shape, \"-> grey shape:\", grey.shape)\nprint(\"orange (255, 128, 0) ->\", round(np.array([255, 128, 0]) @ grey_rule, 1))\nfig, ax = plt.subplots(1, 2, figsize=(6, 2.2))\nax[0].imshow(img.astype(np.uint8)); ax[0].set_title(\"colour\")\nax[1].imshow(grey, cmap=\"gray\", vmin=0, vmax=255); ax[1].set_title(\"grey\")\nfor a_ in ax: a_.axis(\"off\")\nplt.show()"),
 ("md", "### How big and how slow? Measure it on your own machine\n\nA 4096×4096 layer has 16,777,216 weights, about 67 MB as 4-byte floats. The next cell times smaller multiplies so it runs quickly anywhere, including in the browser. Your times will differ from anyone else's: that is the point of measuring."),
 ("code", "import time\nprint(\"4096 x 4096 weights:\", 4096 * 4096, \"->\", 4096 * 4096 * 4 / 1e6, \"MB as float32\")\nfor n in (128, 256, 512):\n    A = rng.standard_normal((n, n)).astype(np.float32)\n    B = rng.standard_normal((n, n)).astype(np.float32)\n    A @ B                                   # warm-up run, not timed\n    t0 = time.perf_counter(); A @ B; dt = time.perf_counter() - t0\n    print(f\"{n} x {n} times {n} x {n}: {n**3:,} multiply-adds in {dt*1000:.1f} ms\")"),
 ("md", "## 9. Undoing a matrix: solving equations (optional)\n\n2 pencils + 1 eraser = 50 rupees; 1 pencil + 3 erasers = 50 rupees."),
 ("code", "A = np.array([[2, 1], [1, 3]])\nrhs = np.array([50, 50])\nprint(\"inverse:\\n\", np.linalg.inv(A))\nprint(\"pencil, eraser =\", np.linalg.solve(A, rhs))\nsquash = np.array([[1, 2], [0.5, 1]])\ntry:\n    np.linalg.inv(squash)\nexcept np.linalg.LinAlgError as e:\n    print(\"squash to a line has no inverse:\", e)"),
 ("md", "## Try changing this\n\n- Add a third shop as a new row of `P` and rerun section 3.\n- Give the layer a third output (a new row of `W` and a new entry of `b`). What shape is `W` now?\n- In section 5, try `[[1, 0], [0, -1]]` and `[[0.5, 0], [0, 0.5]]`. Say what each does before you run it.\n- In section 6, check that `(T @ S) @ v` equals `T @ (S @ v)`.\n- Time 1024 × 1024 in the last cell and see how the time grows when n doubles."),
]

F = "../lessons/02-matrices/"
TERMS = [
 dict(id="matrix", name="Matrix", also="table of numbers, 2D array", defn="A grid of numbers in rows and columns, named by its shape (rows × columns). Each row and each column is a vector.",
      phys="A record of how much each input counts toward each output: shop prices per item, a layer's weights per reading, a photo's brightness per pixel.", first=(F + "#table", "Lesson 2 · 1 A table"), rel=["shape", "matrix-vector-product", "vector"]),
 dict(id="shape", name="Shape", also="dimensions of a matrix, size", defn="How many rows and columns a matrix has, written rows × columns: a table of 2 shops and 3 items is 2×3.",
      phys="Tells you what can be multiplied with what. Most errors in machine-learning code are shape errors: the inner sizes do not match.", first=(F + "#table", "Lesson 2 · 1 A table"), rel=["matrix", "matrix-multiplication"]),
 dict(id="matrix-vector-product", name="Matrix × vector", also="matrix-vector product, Ax", defn="One dot product per row: entry i of Ax is row i of A dotted with x. A (m×n) matrix times n numbers gives m numbers.",
      phys="Pricing a shopping list at every shop at once, or turning a set of sensor readings into several scores in one step.", first=(F + "#mxv", "Lesson 2 · 3 Matrix × vector"), rel=["dot-product", "matrix", "layer"]),
 dict(id="matrix-multiplication", name="Matrix × matrix", also="matrix multiplication, matmul, AB", defn="Entry (i, j) of AB is row i of A dotted with column j of B. (m×n)(n×p) gives m×p; the inner sizes must match. Usually AB is not BA.",
      phys="Running a whole batch of inputs through a layer at once, or chaining two moves such as a turn and a stretch, where the order changes the result.", first=(F + "#mxm", "Lesson 2 · 6 Matrix × matrix"), rel=["matrix-vector-product", "shape"]),
 dict(id="weight", name="Weight", also="parameter, coefficient", defn="A number in a layer's matrix that says how much one input counts toward one output. A network learns its weights from examples.",
      phys="How strongly a reading pushes a warning score up or down; a zero weight means that reading is ignored for that score.", first=(F + "#layer", "Lesson 2 · 4 A layer"), rel=["layer", "bias"]),
 dict(id="bias", name="Bias", also="offset, intercept", defn="A number added to each output after the matrix multiply: y = Wx + b. It shifts the output up or down whatever the input.",
      phys="A baseline level, like a warning score that sits below zero until the readings are clearly high.", first=(F + "#layer", "Lesson 2 · 4 A layer"), rel=["weight", "layer"]),
 dict(id="layer", name="Layer", also="linear layer, dense layer, fully connected layer", defn="One step of a neural network: y = Wx + b, a matrix multiply plus a bias. With n inputs and m outputs, W is m×n.",
      phys="Turning raw readings, pixels or word vectors into a few scores; deep networks stack many layers.", first=(F + "#layer", "Lesson 2 · 4 A layer"), rel=["weight", "bias", "matrix-vector-product"]),
 dict(id="transpose", name="Transpose", also="Aᵀ, A transpose", defn="The matrix with rows and columns swapped: a 2×3 matrix becomes 3×2. A dot product can be written aᵀb.",
      phys="Looking at the same table the other way round: items down the side instead of shops.", first=(F + "#transpose", "Lesson 2 · 7 Transpose, identity"), rel=["matrix", "dot-product"]),
 dict(id="identity-matrix", name="Identity matrix", also="I, unit matrix", defn="The square matrix with 1s down the diagonal and 0s elsewhere. I x = x for every vector x.",
      phys="The “do nothing” move: no stretch, no turn. Like multiplying a number by 1.", first=(F + "#transpose", "Lesson 2 · 7 Transpose, identity"), rel=["matrix", "inverse"]),
 dict(id="inverse", name="Inverse", also="A⁻¹, matrix inverse", defn="The matrix that undoes A, so A⁻¹A = I. Only some square matrices have one; a matrix that squashes the plane onto a line does not.",
      phys="Working backwards from totals to prices, as in solving 2 pencils + 1 eraser = 50 and 1 pencil + 3 erasers = 50.", first=(F + "#solve", "Lesson 2 · Solving equations"), rel=["identity-matrix", "matrix"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l02_yt.py"))
