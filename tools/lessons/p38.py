"""Paper walk-through · Denoising Diffusion Probabilistic Models (Ho, Jain and Abbeel, 2020), with Lesson 38.
Read in arXiv 2006.11239 (abstract and HTML version), 24 Dec 2026: inspired by nonequilibrium thermodynamics; T = 1000; betas linear
1e-4 to 0.02 "so that the number of neural network evaluations needed during sampling matches previous work"; q(x_t|x_0) closed form;
epsilon parameterisation and the simplified objective; "we found this [predicting x0] to lead to worse sample quality early in our experiments";
Algorithms 1 and 2; sigma_t^2 = beta_t or beta-tilde_t gave similar results; U-Net like an unmasked PixelCNN++, group normalisation,
self-attention at 16 x 16, Transformer sinusoidal time embedding; unconditional CIFAR-10 Inception score 9.46, FID 3.17; 256 x 256 LSUN
sample quality similar to ProgressiveGAN; progressive lossy decompression. Not confirmed, so left out: parameter counts, training time, Table 2 numbers.
Re-implementation (course machine, PyTorch CPU, 2 threads): /home/claude/am2/tools/lessons/p38_nb, results in l38_results.json["nb"]."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import quizbox

HERE = os.path.dirname(__file__)
R = json.load(open(os.path.join(HERE, "l38_results.json")))["nb"]
NB = lambda f: open(os.path.join(HERE, "p38_nb", f + ".py")).read().rstrip("\n")
G = "../../glossary/#"
L38 = "../../lessons/38-diffusion/"

S = []
S.append(dict(id="problem", toc="The problem", h2="The problem in 2020", body=f'''
  <p>In 2020 the sharpest generated pictures came from GANs: two networks trained against each other, one making pictures and one spotting fakes. They worked, but training them was famously unstable. Diffusion models, an older idea inspired by physics (the paper says by nonequilibrium thermodynamics), were stable and principled but had not produced pictures anyone would mistake for good.</p>
  <p>This paper, by Jonathan Ho, Ajay Jain and Pieter Abbeel at Berkeley, showed that they could. With a few careful choices, a diffusion model reached an Inception score of 9.46 and an FID of 3.17 on CIFAR-10, the small 32 × 32 picture set: numbers that matched or beat the GANs of the time. On 256 × 256 pictures of bedrooms and churches (LSUN), the authors report quality similar to ProgressiveGAN. Today’s open image generators descend from this paper.</p>
  <h3>How to read it</h3>
  <p>Read the abstract, then section 2 (the forward and reverse processes), then section 3.2 and the two algorithm boxes, which are the heart of it and fit in a few lines. Section 4 has the results; the appendix has the details of the network. This page follows that order and leaves the long derivations to the paper.</p>
'''))

S.append(dict(id="forward", toc="The forward process", h2="Section 2: the forward process, in one jump", body=f'''
  <p>The forward process adds a little Gaussian noise at each of T steps. The paper fixes T = 1,000 and a schedule of β values that grows evenly from 0.0001 to 0.02. Its key convenience is that step t can be reached directly from the clean picture:</p>
  <p class="eq">q(x<sub>t</sub> | x₀) = N( √ᾱ<sub>t</sub> x₀ , (1 − ᾱ<sub>t</sub>) I ),  with ᾱ<sub>t</sub> = ∏ (1 − β<sub>s</sub>)</p>
  <p>In words: x<sub>t</sub> = √ᾱ<sub>t</sub> x₀ + √(1 − ᾱ<sub>t</sub>) ε, one draw of noise. <a href="{L38}#forward">Lesson 38</a> works the numbers: at step 500 only 28% of the picture remains, at step 1,000 under 1%. Why 1,000 steps? The paper says it chose T so that the number of network evaluations during sampling matches earlier work, not because 1,000 is special.</p>
'''))

S.append(dict(id="loss", toc="Predict the noise", h2="Section 3.2: predict the noise, with a simple loss", body=f'''
  <p>The reverse process needs, at each step, the mean of a slightly less noisy picture. The network could predict that mean directly, or predict the clean picture x₀, or predict the noise ε that was added. These are three ways of saying the same thing, because the closed form links them. The paper’s main contribution is the choice of ε, together with a simplified training objective: just the squared difference between the true noise and the guess,</p>
  <p class="eq">L<sub>simple</sub> = E<sub>t, x₀, ε</sub> ‖ ε − ε<sub>θ</sub>( √ᾱ<sub>t</sub> x₀ + √(1 − ᾱ<sub>t</sub>) ε , t ) ‖²</p>
  <p>The full variational bound would weight each step differently; dropping the weights puts more effort on the harder, noisier steps, and the paper found that gave better pictures. It also links the method to denoising score matching, a separate line of work, which is part of why the paper was influential.</p>
  <p>On predicting x₀ instead, the paper is brief: it found this “to lead to worse sample quality early in our experiments”. Our re-implementation tests that choice at toy size; see section 6.</p>
  {quizbox("q1")}
'''))

S.append(dict(id="algorithms", toc="Algorithms 1 and 2", h2="The two algorithm boxes", body=f'''
  <div class="scroll-x"><table class="wtab"><thead><tr><th>Algorithm 1: training</th><th>Algorithm 2: sampling</th></tr></thead><tbody>
   <tr><td>repeat: take x₀ from the data</td><td>x<sub>T</sub> ← pure noise</td></tr>
   <tr><td>t ← a random step from 1 to T</td><td>for t = T down to 1:</td></tr>
   <tr><td>ε ← fresh noise</td><td>   z ← fresh noise (none at the last step)</td></tr>
   <tr><td>step on the gradient of ‖ε − ε<sub>θ</sub>(√ᾱ<sub>t</sub> x₀ + √(1 − ᾱ<sub>t</sub>) ε, t)‖²</td><td>   x<sub>t−1</sub> = (x<sub>t</sub> − (1 − α<sub>t</sub>)/√(1 − ᾱ<sub>t</sub>) · ε<sub>θ</sub>(x<sub>t</sub>, t)) / √α<sub>t</sub> + σ<sub>t</sub> z</td></tr>
   <tr><td>until done</td><td>return x₀</td></tr>
  </tbody></table></div>
  <p>Here α<sub>t</sub> = 1 − β<sub>t</sub>. For σ<sub>t</sub>² the paper tried two values, β<sub>t</sub> and a slightly smaller one from the exact posterior, and found similar results; our notebook uses β<sub>t</sub>. Note the cost: training touches one random step per picture, but sampling must run the network once for every step, T = 1,000 times per picture.</p>
'''))

S.append(dict(id="network", toc="The network", h2="The network and the results", body=f'''
  <p>The denoiser in the paper is a U-Net, a convolutional network that shrinks the picture and grows it back with shortcuts between matching sizes, built like an unmasked PixelCNN++. It uses group normalisation, self-attention at the 16 × 16 size, and tells every block the step t with the Transformer’s sinusoidal position code (Lesson 31). One network serves all 1,000 steps.</p>
  <ul>
   <li><b>CIFAR-10, no labels used:</b> Inception score 9.46 and FID 3.17 (lower FID is better; it compares statistics of made and real pictures).</li>
   <li><b>LSUN at 256 × 256:</b> sample quality similar to ProgressiveGAN, by the authors’ account.</li>
   <li><b>Big things first:</b> the paper shows that sampling settles large-scale features early and fine detail late, and describes this as a kind of progressive lossy decompression. You can watch the same thing in Lesson 38’s lab.</li>
  </ul>
  <h3>What changed since</h3>
  <p>The cost of 1,000 network calls per picture drove most later work. Latent diffusion (Rombach and others, 2021) runs the same process on a small compressed version of the picture from a pretrained autoencoder, and steers it with text through cross-attention; that made high-resolution generation practical on ordinary hardware. Other work cut the number of sampling steps.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="reimpl", toc="Re-implementation", h2="Re-implement it: digits, and the paper’s choice tested", body=f'''
  <p>The notebook trains the paper’s method on the 8 × 8 handwritten digits from scikit-learn: T = 1,000, the paper’s schedule, Algorithm 1 for training and Algorithm 2 for sampling. On such small pictures a U-Net is not needed, so the denoiser is a small fully connected network told the step (with the sinusoidal code) and which digit to make: 189,568 weights. Each training run takes about {R["train_s"]} seconds on two processor threads of the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, PyTorch on the processor).</p>
  <p>Then it trains a second model, identical except that it predicts the clean digit x₀ instead of the noise, and samples with the posterior mean of the paper’s equation 7. Both make 500 digits, 50 of each kind, judged three ways:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th></th><th>judge agrees</th><th>spread within a digit</th><th>nearest training digit (median)</th><th>near-copies</th></tr></thead><tbody>
   <tr><td>real test digits</td><td class="num">{100 * R["judge_test"]:.1f}%</td><td class="num">{R["real"]["spread"]:.2f}</td><td class="num">{R["real"]["near"]:.2f}</td><td class="num">{R["real"]["copies"]} of {R["real"]["n"]}</td></tr>
   <tr><td>predict the noise (the paper)</td><td class="num">{100 * R["eps"]["agree"]:.1f}%</td><td class="num">{R["eps"]["spread"]:.2f}</td><td class="num">{R["eps"]["near"]:.2f}</td><td class="num">{R["eps"]["copies"]} of 500</td></tr>
   <tr><td>predict the clean digit</td><td class="num">{100 * R["x0"]["agree"]:.1f}%</td><td class="num">{R["x0"]["spread"]:.2f}</td><td class="num">{R["x0"]["near"]:.2f}</td><td class="num">{R["x0"]["copies"]} of 500</td></tr>
  </tbody></table></div>
  <p>The judge is a small CNN trained on the real training digits; “near-copies” are made digits closer than 1.0 to some training digit, where no real test digit comes that close. One run of each.</p>
  <p>At this toy size the result is a trade-off, not a clear win. Predicting the clean digit gave digits the judge always agreed with, and more varied ones, but {R["x0"]["copies"]} of 500 were near-copies of training digits: it leans towards reproducing what it saw. Predicting the noise, the paper’s choice, made no near-copies, but its digits are a little less varied than real ones. The paper judged its choice on picture quality at a much larger scale, with a different network; our test asks a smaller question and gets a more mixed answer. That is normal, and it is why you test a paper’s choices on your own data instead of assuming they carry over.</p>
'''))

ROUTE = [("The paper’s question", "Section 1 · the problem in 2020 and how to read the paper", ["problem"]),
         ("The method", "Sections 2–4 · the forward process, predicting the noise, the two algorithms", ["forward", "loss", "algorithms"]),
         ("Results and since", "Section 5 · the network, the results, what changed", ["network"]),
         ("Build it", "Section 6, the quiz, then the notebook", ["reimpl", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In L_simple, what is the network’s target?", ["The clean picture x₀", "The noise ε that was added", "The step number t", "The mean of x_(t−1) under the full bound"], 1, "The paper’s choice: predict ε, scored with plain squared error.",
   ["That was tried and found worse early on.", None, "t is an input.", "That is another parameterisation, not L_simple’s."]],
  ["Why did the paper pick T = 1,000?", ["It is the only value that works", "To match the number of network evaluations in earlier work", "Because CIFAR-10 has 1,000 classes", "Because the U-Net inside the model has exactly 1,000 layers in total"], 1, "The paper says so directly.",
   ["Other values work too.", None, "CIFAR-10 has 10 classes.", "It has far fewer."]],
 ],
 "q2": [
  ["What did the paper report for CIFAR-10?", ["Accuracy 94.6%", "Inception score 9.46 and FID 3.17", "FID 9.46 and Inception score 3.17", "A BLEU score of 28.4"], 1, "Higher Inception score and lower FID are better.",
   ["It made pictures; it did not classify them.", None, "That swaps the two numbers.", "BLEU is for translation."]],
  ["What is the main cost latent diffusion attacks?", ["The size of the training set", "The cost of every one of the many steps on a full-size picture", "The need for labelled pictures", "The instability that made GAN training so hard to get right in practice"], 1, "Running the steps on a small compressed picture makes each step cheap.",
   ["Data size was not the issue.", None, "DDPM needed no labels.", "Diffusion was already stable."]],
 ],
 "final": [
  ["Which sentence describes Algorithm 1?", ["Run the network 1,000 times per training picture", "Pick a random step, noise the picture in one jump, regress the noise", "Train two networks against each other until neither one can improve further", "Predict each pixel from the ones before it"], 1, "One random step per picture, thanks to the closed form.",
   ["That is sampling.", None, "That is a GAN.", "That is an autoregressive model."]],
  ["The paper tried two values of σ_t². What did it find?", ["Only β_t works", "Both gave similar results", "Only the posterior value works", "σ_t must be 0"], 1, "β_t and the slightly smaller posterior value gave similar results.",
   ["Both worked.", None, "Both worked.", "Then sampling would lose its fresh noise."]],
  ["In our re-implementation, what did predicting x₀ give that predicting ε did not?", ["Faster training", "Near-copies of training digits", "No agreement from the judge", "Fewer weights in the network, so it ran faster"], 1, f"{R['x0']['copies']} of 500 made digits sat closer than 1.0 to a training digit.",
   ["Both took about a minute.", None, "The judge agreed with all of them.", "The networks were identical."]],
  ["How does the paper’s network know which step it is at?", ["A separate network for each step", "The Transformer’s sinusoidal code for t, given to every block", "It guesses the step from the noise in the picture alone", "The step is not needed"], 1, "One network for all steps, told t by a sine and cosine code.",
   ["One network serves all steps.", None, "It is told t.", "The noise level changes with t, so it is needed."]],
 ],
}

NB_TOP = ("This notebook re-implements the paper at toy size. It needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. "
          "The data ships with scikit-learn, so it needs no download. Both training runs together take about two and a half minutes on a laptop processor.")

NOTEBOOK = [
 ("md", "## 1. The data and the paper's schedule\n\nscikit-learn's 8 x 8 digits, scaled to [-1, 1]; T = 1,000 and betas from 0.0001 to 0.02, as in section 4 of the paper."),
 ("code", NB("p1")),
 ("md", "## 2. The denoiser and Algorithm 1\n\nThe paper's U-Net is for 32 x 32 pictures; a small network is enough for 8 x 8 digits. The step goes in as the Transformer's sinusoidal code, as in the paper. `train` can teach it to predict the noise (the paper's choice) or the clean digit."),
 ("code", NB("p2")),
 ("md", "## 3. Predict the noise, then Algorithm 2\n\nTrain, then make 500 digits, 50 of each kind."),
 ("code", NB("p3")),
 ("md", "## 4. Judge the made digits\n\nA small CNN trained on real digits reads them; the spread within each digit measures variety; the distance to the nearest training digit catches copies."),
 ("code", NB("p4")),
 ("md", "## 5. The paper's choice tested: predict the clean digit instead\n\nThe paper found predicting x0 worse early in its experiments. Same network, same steps, the other target; sampling uses the posterior mean of equation 7."),
 ("code", NB("p5")),
 ("md", "## Try changing this\n\n- Train for 5,000 steps instead of 20,000. Which of the three measures suffers first?\n- In `sample_eps`, use the smaller posterior value for sigma, beta[t] * (1 - abar[t-1]) / (1 - abar[t]). The paper found the two similar; do you?\n- Change the schedule's end from 0.02 to 0.01 and retrain. Is pure noise still reached by step 1,000?"),
]

LESSON = dict(
    num=38, slug="ddpm", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="diffusion",
    title="Denoising Diffusion Probabilistic Models (2020)", short="DDPM",
    lede="The 2020 paper that made diffusion models produce good pictures, read section by section: the forward process in one jump, the choice to predict the noise, the two short algorithms, the network and the results. Then re-implement it on handwritten digits and test one of its choices.",
    minutes=35, needs="read after Lesson 38",
    sections=S, route=ROUTE, quiz=QUIZ, js=[],
    notebook="paper-ddpm.ipynb", browser=False,
    nb_note="This notebook needs PyTorch, so it runs in Colab or on your own computer, not in the in-browser lab. The digits ship with scikit-learn, so it needs no download. Both training runs take about two and a half minutes on a laptop processor.",
    pip="torch numpy scikit-learn matplotlib jupyterlab",
    nb_intro="Rebuild the paper’s method at toy size in PyTorch: its schedule, Algorithm 1 and Algorithm 2, on handwritten digits; judge the made digits; then test the paper’s choice of predicting the noise against predicting the clean digit.",
    keyterms=[("diffusion-model", "diffusion model"), ("forward-process", "forward process"), ("noise-schedule", "noise schedule"), ("denoiser", "denoiser")],
    prev=None,
    next=("Lesson 38 · Diffusion", "Back to the lesson this paper belongs to.", "../../lessons/38-diffusion/"),
    next_text="Back to Lesson 38, or on to Stage 7, where models learn from the results of their own actions.",
    read='Ho, Jain and Abbeel, <a href="https://arxiv.org/abs/2006.11239">Denoising Diffusion Probabilistic Models</a>, NeurIPS 2020 (arXiv 2006.11239). Free to read.',
)
TERMS = []
