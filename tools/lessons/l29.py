"""Lesson 29 · Speech recognition offline. Every number recomputed in the notebook; lab data from l29_make_data.py (code in l29_core.py).
Data: Free Spoken Digit Dataset v1.0.10 (CC BY-SA 4.0): 3,000 recordings at 8 kHz, 6 speakers x 10 digits x 50; download about 16 MB, once.
Clip length: median 0.42 s (0.14 to 2.28 s); 1.9% are longer than the 0.8 s kept.
Features: 25 ms windows (200 samples), 10 ms hop, Hann, FFT 256 (bins 31.25 Hz apart; a 1 kHz tone peaks in bin 32), 40 mel bands, log: 40 x 80 per clip.
Mel: 0-500 Hz = 607 mel, 2,000-4,000 Hz = 625 mel.
CNN (3 conv + pool, dropout 0.3, linear): 30,058 parameters; Adam 1e-3, batch 32, 20 epochs, seed 0, best validation epoch kept.
Official split (recordings 0-4 test, 5-9 validation, 10-49 train): validation 97.0% (epoch 17), test 98.3%.
Each speaker held out (train on the other five): george 64.0%, jackson 75.2%, lucas 37.8%, nicolas 81.6%, theo 88.8%, yweweler 81.6%; mean 71.5%.
With time and frequency masking and time shifts: official 98.0%; held out 59.4, 63.8, 65.6, 73.8, 86.6, 70.6%; mean 70.0%.
CTC: "-ss-eev-enn-" -> "seven"; "hel-lo" -> "hello"; "hello" -> "helo"; "ab" has 5 paths over 3 frames and 15 over 4.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 CPU), five runs: features for 1 s of audio 0.24-0.27 ms (NumPy);
one clip 0.63-0.93 ms (1 thread), 0.35-0.50 ms (4); 300 clips 190-317 ms (1), 74-99 ms (4). File about 123 KB."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
DATA = json.load(open(os.path.join(HERE, "l29_data.json")))
CORE = open(os.path.join(HERE, "l29_core.py")).read()
G = "../../glossary/#"
S = []
S.append(dict(id="sound", toc="Sound as numbers", h2="Sound is a list of air-pressure numbers", body=f'''
  <p>A microphone measures air pressure many times a second. Each measurement is one number, and the <a href="{G}sample-rate">sample rate</a> says how many there are per second. The recordings in this lesson come from the open Free Spoken Digit Dataset: six people each saying the digits 0 to 9 fifty times, 3,000 clips at 8,000 samples per second, released under the CC BY-SA 4.0 licence. The notebook downloads it once, about 16 MB, and works offline from then on.</p>
  <ul class="work">
   <li>A typical clip lasts 0.42 seconds: 0.42 × 8,000 ≈ <b>3,360</b> numbers.</li>
   <li>8,000 samples a second can hold pitches up to 4,000 Hz, half the sample rate. That covers what makes speech understandable, which is why telephones used it.</li>
  </ul>
  <p>The raw numbers are hard to read directly: the same word said a little louder, faster or in a deeper voice gives completely different numbers. Speech systems first turn sound into a picture of which pitches are present, moment by moment.</p>'''))

S.append(dict(id="spectro", toc="Spectrograms", h2="A spectrogram: pitches over time", body=f'''
  <p>Cut the sound into short, overlapping windows, 25 ms long (200 samples) and starting every 10 ms. For each window the Fourier transform measures how strongly each frequency is present. Stack the windows side by side and you get a <a href="{G}spectrogram">spectrogram</a>: time runs left to right, pitch bottom to top, and brightness is energy.</p>
  <h3>Worked example: where a tone lands</h3>
  <ul class="work">
   <li>A transform of 256 samples at 8,000 per second gives frequency bins 8,000 ÷ 256 = <b>31.25 Hz</b> apart, from 0 to 4,000 Hz.</li>
   <li>A pure 1,000 Hz tone peaks in bin 1,000 ÷ 31.25 = <b>32</b>, as the notebook checks.</li>
  </ul>
  <p>Physically, the spectrogram shows what your ear does: the inner ear is a row of hair cells, each tuned to a different pitch. Vowels show up as a few bright horizontal bands, set by the shape of the mouth; an “s” is a wide hiss at the top; a “t” is a short vertical burst.</p>
  {quizbox("q1")}'''))

S.append(dict(id="mel", toc="Mel and log", h2="Mel bands and logs: hearing like a person", body=f'''
  <p>Two more steps make the picture match human hearing. People hear pitch on a stretched scale: a step of 100 Hz sounds much bigger low down than high up, so the first 500 Hz sound about as wide a range as the whole stretch from 2,000 to 4,000 Hz.</p>
  <p>The <a href="{G}mel-spectrogram">mel scale</a> captures this, and 40 overlapping mel bands replace the 129 even frequency bins: narrow bands at the bottom, wide ones at the top. Then take the log of each band’s energy, because loudness is heard in ratios too.</p>
  <ul class="work">
   <li>Mel of a frequency f: 2,595 × log₁₀(1 + f ÷ 700).</li>
   <li>0 to 500 Hz spans <b>607</b> mel; 2,000 to 4,000 Hz spans <b>625</b> mel. So the lowest 500 Hz get about as many bands as the top 2,000 Hz.</li>
   <li>Result: each clip becomes a 40 × 80 picture, 40 bands by 80 windows of 10 ms, with the first 0.8 s kept (only 1.9% of clips are longer).</li>
  </ul>
  <p>That picture is a grid of local patterns, which is exactly what the CNN of Lesson 24 reads well.</p>'''))

S.append(dict(id="lab", toc="The spectrogram lab", h2="Try it: see the digits", body='''
  <p>These are real recordings from the dataset, two of its speakers. Pick a speaker and a digit. The top strip is the sound wave’s loudness over time; the picture is its 40 × 80 log-mel spectrogram (bright is loud); the bars are what the trained network in section 5 answered for this clip, which it never saw in training.</p>
  <div class="btns" id="spspk" role="group" aria-label="Speaker"><button data-s="jackson" aria-pressed="true">Speaker jackson</button><button data-s="lucas" aria-pressed="false">Speaker lucas</button></div>
  <div class="btns" id="spdig" role="group" aria-label="Digit"></div>
  <svg id="sp" class="fig2" viewBox="0 0 520 250" role="img" aria-label="Waveform, spectrogram and the network's answer for one spoken digit"></svg>
  <div class="res" id="spres" aria-live="polite"></div>
  <p>Compare “six” and “seven”: both start with the hiss of an “s” high up, then differ in the vowel bands. “Zero” starts with the buzz of a “z”. The same digit from the two speakers has a similar shape but different heights for the bands, because their voices differ. That difference is the hardest part of this lesson.</p>'''))

S.append(dict(id="model", toc="A spoken-digit reader", h2="A CNN reads spectrograms, and meets new voices", body=f'''
  <p>The network is a small CNN: three rounds of convolution and pooling over the 40 × 80 picture, then one linear layer to 10 digit scores, 30,058 parameters in all. Trained on the dataset’s official split, where recordings 0 to 4 of every speaker are the test set, it is right on <b>98.3%</b> of the 300 test clips.</p>
  <p>That number hides something. All six test voices were also in training. Hold out one speaker completely, train on the other five, and test on the stranger:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>held-out speaker</th><th>george</th><th>jackson</th><th>lucas</th><th>nicolas</th><th>theo</th><th>yweweler</th><th>mean</th></tr></thead><tbody>
   <tr><td>plain training</td><td>64.0%</td><td>75.2%</td><td>37.8%</td><td>81.6%</td><td>88.8%</td><td>81.6%</td><td>71.5%</td></tr>
   <tr><td>with masking and shifts</td><td>59.4%</td><td>63.8%</td><td>65.6%</td><td>73.8%</td><td>86.6%</td><td>70.6%</td><td>70.0%</td></tr>
  </tbody></table></div>
  <p>A new voice drops accuracy from 98% to between 38% and 89%. Five voices are not enough to learn what a “three” sounds like in general; the network has learned these five people. Masking random stripes of the spectrogram and shifting it in time, the usual speech augmentation, rescued one voice (lucas, 38% to 66%) and hurt others, with no gain on average.</p>
  <p>Augmentation reshuffles the voices it has; it does not invent new ones. The real cure is data from many speakers, which is why open speech datasets such as Common Voice (CC0) and LibriSpeech (CC BY 4.0) hold thousands of voices. For any speech system the rule is the same as Lesson 9’s: test on people who were not in training.</p>
  {quizbox("q2")}'''))

STEP = stepper_html("ctcsteps", "Worked example: reading a word with CTC",
    "A recogniser outputs one symbol per 10 ms frame, including a blank “–”. Press Play, or use Back and Next.",
    "Step-through of CTC decoding: merging repeats and removing blanks", "0 0 440 230")
S.append(dict(id="ctc", toc="From words to sentences", h2="From one word to whole sentences: CTC", body=f'''
  <p>Reading a single digit is classification. Real speech is a stream of letters or word pieces with no marks for where each one starts. A recogniser that outputs one symbol for every 10 ms frame needs a way to turn “sssseeeeevvvveeennn” into “seven”. <a href="{G}ctc">Connectionist temporal classification</a>, CTC, does it with one extra symbol, the blank “–”, and a rule: merge repeated symbols, then drop the blanks.</p>
  {STEP}
  <p>For training, the network does not need to know where each letter is. CTC adds up the probability of every frame-by-frame path that collapses to the right answer: for the two letters “ab” over 3 frames there are 5 such paths, over 4 frames 15, and a clever recursion counts them all quickly.</p>
  <p>Open recognisers you can run offline build on these ideas: Vosk, whose code is Apache-2.0, uses compact models made for small devices, and OpenAI’s Whisper models, released with their code under the MIT licence, use attention (Lesson 28) to write text from the spectrogram, and run on a laptop through the open whisper.cpp project.</p>
  <p>A newer family built for live, streaming use is <a href="https://github.com/moonshine-ai/moonshine">Moonshine</a>: its code and models are MIT-licensed (a few older non-English models are not), and its makers report higher accuracy than Whisper Large V3 on a public English leaderboard. Treat that as their claim, for English; for Urdu or any other language, the only test that counts is your own recordings.</p>
  {quizbox("q3")}'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a thousand times faster than speech", body='''
  <div class="note edge">
  <p><b>Measured</b> on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores, PyTorch 2.16 on the CPU), five separate runs:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>step</th><th>1 thread</th><th>4 threads</th></tr></thead><tbody>
   <tr><td>log-mel features for 1 s of audio (NumPy)</td><td colspan="2">0.24 to 0.27 ms</td></tr>
   <tr><td>reading one clip</td><td>0.63 to 0.93 ms</td><td>0.35 to 0.50 ms</td></tr>
   <tr><td>reading 300 clips at once</td><td>190 to 317 ms</td><td>74 to 99 ms</td></tr>
  </tbody></table></div>
  <p>One second of speech costs about 1 ms here, about a thousand times faster than it is spoken. The file is 123 KB; in int8 (Lesson 23) the 30,058 weights would take about 30 KB, small enough for the flash memory of a microcontroller.</p>
  <p>That is why “say a command” works on tiny devices with no network: a small keyword model listens all the time, and a larger recogniser, if there is one, wakes only when needed. A small board will be slower than this machine, so run the notebook’s timing cell there; and remember the accuracy on new voices, which no amount of speed fixes.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where offline speech helps", body='''
  <div class="ex">
   <div><h3>Hands busy, no network</h3><p>Voice commands for machines in a workshop, a vehicle or a field radio, where the cloud is not there or not allowed.</p></div>
   <div><h3>Privacy</h3><p>Transcribing meetings or medical notes on the machine itself, so the audio never leaves the room.</p></div>
   <div><h3>Accessibility</h3><p>Live captions on a phone or laptop for people who are deaf or hard of hearing, working in flight mode.</p></div>
   <div><h3>Wake words</h3><p>“Hey device” detectors run on a tiny chip all day, the keyword-spotting job this lesson’s network does.</p></div>
  </div>'''))

S.append(dict(id="mfcc", toc="Other features", num=False, fold=True, h2="MFCCs, and models that hear raw sound", body='''
  <p>Older systems compressed the log-mel bands further with a cosine transform into 13 or so mel-frequency cepstral coefficients, MFCCs, which roughly separate the shape of the mouth from the pitch of the voice. They remain common on very small devices.</p>
  <p>At the other end, models such as wav2vec 2.0 learn their own features from the raw wave, pretrained on many hours of unlabelled speech, and then need far fewer labelled examples, which is one way round the few-speakers problem of section 5.</p>'''))

ROUTE = [("The sound", "Sections 1–3 · samples, spectrograms and mel bands", ["sound", "spectro", "mel"]),
         ("See it", "Section 4 · real spoken digits", ["lab"]),
         ("Recognise it", "Sections 5–7 · a CNN and new voices, CTC for sentences, the edge corner", ["model", "ctc", "edge"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["A 256-point transform at 8,000 samples per second. How far apart are the frequency bins?", ["8 Hz", "31.25 Hz", "256 Hz", "1,000 Hz"], 1, "8,000 ÷ 256.",
   ["That is far too fine for 256 points.", None, "That is the number of samples.", "That is the tone in the example."]],
  ["At 8,000 samples per second, what is the highest pitch a recording can hold?", ["8,000 Hz", "4,000 Hz", "16,000 Hz", "800 Hz"], 1, "Half the sample rate.",
   ["You need at least two samples per wave.", None, "That would need 32,000 samples a second.", "It holds much more than that."]],
 ],
 "q2": [
  ["The network scored 98.3% on the official test set but 38% to 89% on a held-out speaker. Why?", ["The test set was labelled wrongly", "It learned five voices, not digits", "It needed more training epochs", "Speakers mumble on the test clips"], 1, "With only five training voices it learned those people, not the digits in general: test on people who were not in training.",
   ["It is the official split.", None, "The best epoch was kept.", "The recordings are clear."]],
  ["What helped most with new voices, according to the measurements?", ["Masking and shifting: a clear gain", "Nothing tried here, on average", "A bigger learning rate", "Longer clips"], 1, "Augmentation rescued one voice and hurt others; more speakers is the real cure.",
   ["The mean went from 71.5% to 70.0%.", None, "Not tried, and not the problem.", "Almost all clips already fit."]],
 ],
 "q3": [
  ["What does CTC turn “hel–lo” into?", ["helo", "hello", "hel–lo", "hell"], 1, "Merge repeats, then drop blanks; the blank keeps the two l’s apart.",
   ["That is what “hello” without a blank gives.", None, "Blanks are removed.", "The o is kept."]],
  ["Why does CTC need a blank symbol?", ["To mark silence only", "To split doubles and fill gaps", "To save memory", "To add punctuation"], 1, "It separates genuine double letters and fills frames between symbols: without it, “ll” would merge into “l”.",
   ["It does more than mark silence.", None, "It adds a symbol.", "It is not punctuation."]],
 ],
 "final": [
  ["What does a spectrogram show?", ["Loudness only, over time", "Which pitches sound, moment by moment", "The words that were spoken", "The name of the speaker"], 1, "Time across, frequency up, brightness for energy.",
   ["It splits loudness by pitch.", None, "A model must read the words from it.", "That would need another model."]],
  ["Why use mel bands instead of even frequency bins?", ["They are faster to compute", "We hear pitch on a stretched scale", "They remove background noise", "They are required by PyTorch"], 1, "People hear pitch on a stretched scale, so low frequencies need finer bands: 0–500 Hz gets as many mel as 2,000–4,000 Hz.",
   ["Speed is a side effect.", None, "Noise stays.", "PyTorch does not care."]],
  ["Why take the log of each band’s energy?", ["To make the numbers positive", "We hear loudness in ratios", "To round them to whole numbers", "It is not needed at all"], 1, "Loudness is heard in ratios, and the log keeps quiet and loud sounds on a usable scale, like decibels.",
   ["Logs of small energies are negative.", None, "Nothing is rounded.", "Without it, loud vowels drown everything."]],
  ["Which test number should you report for a speech product?", ["The accuracy on the training set", "Accuracy on unseen speakers", "The official test split, and only that", "The best score of any single speaker"], 1, "New users are new voices: report accuracy on speakers who were not in training.",
   ["That flatters the most.", None, "It hides the new-voice gap.", "That hides the worst case."]],
  ["Over 4 frames, how many CTC paths collapse to “ab”?", ["2", "4", "15", "25"], 2, "Every placement of repeats and blanks counts.",
   ["Far more than that.", "More than that.", None, "Fewer than that: count the paths that collapse to “ab”."]],
  ["One second of audio took about 1 ms on the course machine. What does that allow?", ["Nothing useful on a small device", "Always-on listening, with time spare", "Perfect accuracy on every voice", "Skipping training altogether"], 1, "About a thousand times faster than speech, so even much slower hardware keeps up.",
   ["It allows a lot.", None, "Speed does not fix new voices.", "It still needs training."]],
  ["About how much memory would the 30,058 weights need in int8?", ["30 KB", "123 KB", "3 MB", "300 bytes"], 0, "One byte per weight.",
   [None, "That is the float32 file.", "Far too much.", "Far too little."]],
  ["What licence does the Free Spoken Digit Dataset use?", ["No licence at all", "CC BY-SA 4.0", "All rights reserved", "MIT"], 1, "Open, with attribution and share-alike: credit it, and share what you make from it under the same terms.",
   ["It has one.", None, "It is open.", "MIT is a software licence."]],
 ],
}

CTC = r'''
const F=['–','s','s','–','e','e','v','–','e','n','n','–'];
function draw(st){let h='';const x0=10,w=34;
 F.forEach((c,i)=>{const merged=st>=2&&i>0&&F[i-1]===c,blank=c==='–',gone=(st>=2&&merged)||(st>=3&&blank);
  h+=`<rect x="${x0+i*w}" y="40" width="${w-3}" height="34" rx="5" style="fill:${gone?'var(--bg3)':'var(--bg2)'};stroke:${st===1?'var(--hot)':'var(--line)'}"/><text x="${x0+i*w+(w-3)/2}" y="62" text-anchor="middle" style="font:700 15px var(--f-mono);fill:${gone?'var(--mute)':'var(--ink)'};${gone?'text-decoration:line-through':''}">${c}</text>`;
  h+=`<text x="${x0+i*w+(w-3)/2}" y="30" text-anchor="middle" style="font:500 12px var(--f-mono);fill:var(--mute)">${(i+1)*10}</text>`});
 h+=`<text x="${x0}" y="16" style="font:600 12px var(--f-body);fill:var(--mute)">frame end, ms</text>`;
 if(st>=4)h+=`<text x="220" y="130" text-anchor="middle" style="font:800 30px var(--f-mono);fill:var(--hot)">seven</text>`;
 if(st>=5){h+=`<text x="220" y="175" text-anchor="middle" style="font:600 13px var(--f-mono);fill:var(--ink)">h e l – l o  →  hello</text><text x="220" y="200" text-anchor="middle" style="font:600 13px var(--f-mono);fill:var(--mute)">h e l l o  →  helo</text>`}
 return h}
const SS=[['Frame by frame','The network outputs one symbol for each 10 ms frame, the most likely one shown here.','12 frames: – s s – e e v – e n n –'],
 ['Many frames per letter','A sound lasts several frames, so letters repeat; blanks fill gaps.','the raw output is longer than the word'],
 ['Merge repeats','Neighbouring copies of a symbol become one.','– s – e v – e n –'],
 ['Drop the blanks','The blank was only a spacer.','s e v e n'],
 ['The word','No one told the network where each letter starts.','<mark>seven</mark>'],
 ['Why the blank matters','A blank between two l’s keeps them apart; without it they merge.','<mark>hel–lo → hello</mark>, but hello → helo']];
AM.stepper('ctcsteps',{steps:SS,draw});
'''

LAB = "const SC=" + json.dumps(DATA["clips"]) + ";\n" + r'''
const $=id=>document.getElementById(id);let spk='jackson',dg=3;const NM=['zero','one','two','three','four','five','six','seven','eight','nine'];
$('spdig').innerHTML=NM.map((n,i)=>`<button data-d="${i}" aria-pressed="${i===dg}">${n}</button>`).join('');
$('spdig').querySelectorAll('button').forEach(b=>b.onclick=()=>{dg=+b.dataset.d;$('spdig').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
$('spspk').querySelectorAll('button').forEach(b=>b.onclick=()=>{spk=b.dataset.s;$('spspk').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
const B36='0123456789abcdefghijklmnopqrstuvwxyz';
function draw(){const c=SC.find(x=>x.spk===spk&&x.d===dg);let h='';const x0=40,cw=4.2,ch=3.6,top=60;
 h+=`<text x="${x0}" y="14" style="font:600 12px var(--f-body);fill:var(--mute)">sound wave loudness (${c.secs.toFixed(2)} s)</text>`;
 c.env.forEach((v,i)=>{h+=`<rect x="${(x0+i*cw*80/160).toFixed(1)}" y="${(36-18*v).toFixed(1)}" width="${(cw*80/160-0.4).toFixed(1)}" height="${(36*v).toFixed(1)}" style="fill:var(--acc)"/>`});
 for(let b=0;b<40;b++)for(let t=0;t<80;t++){const v=B36.indexOf(c.mel[b*80+t])/35;if(v>0.05)h+=`<rect x="${(x0+t*cw).toFixed(1)}" y="${(top+(39-b)*ch).toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" style="fill:var(--hot);fill-opacity:${v.toFixed(2)}"/>`}
 h+=`<rect x="${x0}" y="${top}" width="${80*cw}" height="${40*ch}" style="fill:none;stroke:var(--line)"/>`;
 h+=`<text x="${x0-6}" y="${top+8}" text-anchor="end" style="font:500 12px var(--f-mono);fill:var(--mute)">4k</text><text x="${x0-6}" y="${top+40*ch}" text-anchor="end" style="font:500 12px var(--f-mono);fill:var(--mute)">0</text><text x="${x0}" y="${top+40*ch+14}" style="font:500 12px var(--f-body);fill:var(--mute)">0 s</text><text x="${x0+80*cw}" y="${top+40*ch+14}" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">0.8 s · 40 mel bands</text>`;
 const bx=400;h+=`<text x="${bx}" y="${top-6}" style="font:700 12px var(--f-body);fill:var(--ink)">network’s answer</text>`;
 c.p.forEach((p,i)=>{const y=top+i*14.4;h+=`<text x="${bx}" y="${y+10}" style="font:500 12px var(--f-mono);fill:var(--mute)">${i}</text><rect x="${bx+12}" y="${y+1}" width="${(100*p).toFixed(1)}" height="11" rx="2" style="fill:${i===dg?'var(--ok)':'var(--acc)'}"/>`});
 $('sp').innerHTML=h;const best=c.p.indexOf(Math.max(...c.p));
 $('spres').innerHTML=`<div><span>Said</span><b class="num">${NM[dg]} (${spk})</b></div><div><span>Network’s answer</span><b class="num">${NM[best]}, chance ${c.p[best].toFixed(3)}</b></div>`}
draw();
'''

SETUP_MD = ("## 0. Setup\n\nThis notebook needs PyTorch, NumPy and SciPy. Colab has them. On your own computer, install them once (see the lesson page for the offline way). "
            "The first run downloads the Free Spoken Digit Dataset (about 16 MB, CC BY-SA 4.0) into a folder named `fsdd` next to the notebook; after that it works offline. The in-browser lab cannot run PyTorch; the next cell says so if you try.")
SETUP = '''import sys
if sys.platform == "emscripten":
    raise SystemExit("PyTorch does not run in the in-browser lab. Open this notebook in Colab or on your own computer.")
import numpy as np, platform, time, os, tempfile, itertools
import matplotlib.pyplot as plt
import torch
print("PyTorch", torch.__version__, "| threads", torch.get_num_threads(), "| machine:", platform.machine(), platform.processor() or "")'''

CORE_FEAT, CORE_MODEL = CORE.split("import torch, torch.nn as nn")
CORE_MODEL = "import torch, torch.nn as nn" + CORE_MODEL

LESSON = dict(
    num=29, slug="29-speech-recognition", stage=5, stage_name="Vision, sequences and speech", concept="speech",
    title="Speech recognition offline", short="Speech recognition offline",
    lede="Turn sound into something a network can read, and find out what makes speech hard. You will compute a spectrogram and mel bands by hand, look at real spoken digits, train a small CNN offline on an open dataset, test it on voices it has never heard, decode a word with CTC, and measure how fast it listens.",
    minutes=55, needs="needs Lessons 24 and 27",
    sections=S, route=ROUTE, quiz=QUIZ, js=[CTC, LAB], browser=False,
    notebook="lesson-29-speech-recognition.ipynb",
    nb_intro="Now type it yourself. The notebook downloads the Free Spoken Digit Dataset once, checks where a tone lands in a spectrogram, builds log-mel features in NumPy, trains the CNN on the official split, holds out each speaker in turn, tries masking and shifting, decodes CTC by hand, and times features and model on your machine.",
    nb_note="This notebook needs PyTorch, NumPy and SciPy, so run it in Colab or on your own computer, not the in-browser lab. Its first run downloads the Free Spoken Digit Dataset, about 16 MB, released under CC BY-SA 4.0; copy the <code>fsdd</code> folder it makes to an offline machine and the notebook needs no internet there. All the training together takes about five minutes on a laptop processor. For a smaller, CPU-only PyTorch, add <code>--index-url https://download.pytorch.org/whl/cpu</code> when you install torch.",
    pip="torch numpy scipy matplotlib jupyterlab", nb_setup_md=SETUP_MD, nb_setup=SETUP,
    keyterms=[("sample-rate", "sample rate"), ("spectrogram", "spectrogram"), ("mel-spectrogram", "mel spectrogram"), ("ctc", "CTC"), ("keyword-spotting", "keyword spotting")],
    prev=("Lesson 28 · Attention from scratch", "Look back directly.", "../28-attention/"),
    next=("Lesson 30 · Text-to-speech and a voice loop", "Talking back, offline.", "../30-text-to-speech/"),
    next_text="Next, Lesson 30: the other direction. Turn text back into sound, and put listening, deciding and speaking together into one offline voice loop with a time budget.",
    read='<a href="../../sources/#src-slp3">Jurafsky & Martin, Speech and Language Processing</a>, chapter 15, Phonetics and Speech Feature Extraction (sampling, the spectrogram, mel filter banks), and chapter 16, Automatic Speech Recognition (the encoder-decoder and CTC). Free; read them after the lesson.',
)

CHEAT = dict(
    lede="Samples and sample rate, the spectrogram, mel bands and logs, a CNN on spectrograms, new voices, CTC, and listening costs. Prints on one sheet.",
    key_aria="mel of a frequency equals 2595 times log base 10 of 1 plus f over 700",
    key=[(None, "mel(f)", "Heard pitch", "stretched scale"), ("=", "2,595 log₁₀(1 + f ÷ 700)", "Frequency in Hz", "0–500 Hz ≈ 2,000–4,000 Hz")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>Speech becomes a <a href="../../../glossary/#mel-spectrogram">log-mel spectrogram</a>: pitches over time, on the scale people hear. A CNN reads it like a picture; <a href="../../../glossary/#ctc">CTC</a> turns frame-by-frame symbols into words. New voices are the hard part.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>8 kHz, 0.42 s clip</td><td class="eq">≈ 3,360 samples</td></tr><tr><td>Bin spacing</td><td class="eq">8,000 ÷ 256 = 31.25 Hz</td></tr><tr><td>1 kHz tone</td><td class="eq">bin 32</td></tr><tr><td>Window · hop</td><td class="eq">25 ms · 10 ms</td></tr><tr><td>Features per clip</td><td class="eq">40 × 80</td></tr></table>'),
     dict(h="Spoken digits, measured", body='<table><tr><td>Official split</td><td class="eq">98.3%</td></tr><tr><td>Unseen speaker</td><td class="eq">37.8% to 88.8%, mean 71.5%</td></tr><tr><td>With masking</td><td class="eq">mean 70.0%</td></tr><tr><td>CTC</td><td class="eq">–ss–eev–enn– → seven</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, Xeon 2.10 GHz: 1 s of audio in about 1 ms (features 0.25 ms, model 0.6 to 0.9 ms on 1 thread).</li><li>File 123 KB; about 30 KB in int8.</li><li>Small boards differ: measure yours.</li></ul>'),
     dict(h="Watch out", body='<ul><li>Test on speakers not in training.</li><li>Augmentation does not invent new voices.</li><li>Check dataset and model licences.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>frames = np.stack([x[i*80:i*80+200] for i in range(n)]) * np.hanning(200)   # 25 ms windows, 10 ms hop\npower = np.abs(np.fft.rfft(frames, 256)) ** 2                                # 129 bins\nlogmel = np.log(power @ mel_filters.T + 1e-6).T                              # 40 bands x frames\nlogits = cnn(torch.tensor(logmel)[None, None])                               # a picture to the CNN</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It needs PyTorch, NumPy and SciPy, so use Colab or your own computer. "
          "The first run downloads the dataset once; after that it needs no internet. It follows the lesson: spectrograms, mel bands, the CNN, new voices, augmentation, CTC, and timing. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. The dataset, and features by hand\n\nThe Free Spoken Digit Dataset, version 1.0.10, by Zohar Jackson and contributors, CC BY-SA 4.0. Downloaded once into `fsdd`."),
 ("code", CORE_FEAT.strip() + "\nrec = fetch_fsdd(\"fsdd\")\nprint(\"recordings:\", len(glob.glob(os.path.join(rec, \"*.wav\"))))\ntone = np.sin(2 * np.pi * 1000 * np.arange(256) / SR) * np.hanning(256)\nprint(f\"bins {SR / NFFT} Hz apart | a 1,000 Hz tone peaks in bin {np.argmax(np.abs(np.fft.rfft(tone, NFFT)))}\")\nmel = lambda f: 2595 * np.log10(1 + f / 700)\nprint(f\"0-500 Hz spans {mel(500):.0f} mel | 2,000-4,000 Hz spans {mel(4000) - mel(2000):.0f} mel\")"),
 ("md", "## 2. Look at one clip"),
 ("code", "sr, x = wavfile.read(os.path.join(rec, \"7_jackson_0.wav\"))\nfig, ax = plt.subplots(2, 1, figsize=(8, 4.2))\nax[0].plot(np.arange(len(x)) / sr, x, lw=0.6); ax[0].set_title(f\"'seven', {len(x)} samples = {len(x) / sr:.2f} s\")\nax[1].imshow(log_mel(x), origin=\"lower\", aspect=\"auto\", cmap=\"magma\"); ax[1].set_ylabel(\"mel band\"); ax[1].set_xlabel(\"10 ms frame\")\nplt.tight_layout(); plt.show()"),
 ("md", "## 3. Every clip as a 40 × 80 picture"),
 ("code", "X, y, spk, idx, raw = load_all(rec)\nprint(\"features:\", X.shape, \"| speakers:\", sorted(set(spk)))\nprint(f\"clip length: median {np.median(raw) / SR:.2f} s, from {raw.min() / SR:.2f} to {raw.max() / SR:.2f} s | longer than 0.8 s: {(raw > FRAMES * HOP + WIN - HOP).mean():.1%}\")"),
 ("md", "## 4. The CNN, trained on the official split\n\nRecordings 0–4 of every speaker are the test set, 5–9 validation, 10–49 training."),
 ("code", CORE_MODEL.strip() + "\ntorch.set_num_threads(max(1, torch.get_num_threads()))\nXT, yT = norm(X), torch.tensor(y)\nte, va, tr = idx < 5, (idx >= 5) & (idx < 10), idx >= 10\nt0 = time.time(); model, best, ep = train_kws(XT[tr], yT[tr], XT[va], yT[va])\nprint(f\"parameters {sum(p.numel() for p in model.parameters()):,} | validation {best:.1%} at epoch {ep} | test {acc(model, XT[te], yT[te]):.1%} | {time.time() - t0:.0f} s\")"),
 ("md", "## 5. Voices it has never heard\n\nHold out each speaker in turn and train on the other five. About two minutes."),
 ("code", "held = {}\nfor s in sorted(set(spk)):\n    m2, _, _ = train_kws(XT[(spk != s) & tr], yT[(spk != s) & tr], XT[(spk != s) & va], yT[(spk != s) & va])\n    held[s] = acc(m2, XT[spk == s], yT[spk == s]); print(f\"held out {s:>9}: {held[s]:.1%}\")\nprint(f\"mean {np.mean(list(held.values())):.1%}\")"),
 ("md", "## 6. Does augmentation help?\n\nMask a random band of frequencies and a random stretch of time, and shift each clip a little, every batch. About two more minutes."),
 ("code", "def spec_augment(xb, g):\n    xb = xb.clone()\n    for k in range(xb.shape[0]):\n        f0 = int(torch.randint(0, 40 - 8, (1,), generator=g)); fw = int(torch.randint(0, 9, (1,), generator=g)); xb[k, :, f0:f0 + fw, :] = 0\n        t0 = int(torch.randint(0, 80 - 15, (1,), generator=g)); tw = int(torch.randint(0, 16, (1,), generator=g)); xb[k, :, :, t0:t0 + tw] = 0\n        xb[k] = torch.roll(xb[k], int(torch.randint(-8, 9, (1,), generator=g)), dims=2)\n    return xb\n\ndef train_aug(Xtr, ytr, Xva, yva, epochs=20, seed=0):\n    torch.manual_seed(seed); m = kws_net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)\n    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))\n    g = torch.Generator().manual_seed(1); best = -1\n    for epoch in range(epochs):\n        m.train()\n        for xb, yb in loader:\n            loss = F.cross_entropy(m(spec_augment(xb, g)), yb); opt.zero_grad(); loss.backward(); opt.step()\n        v = acc(m, Xva, yva)\n        if v > best: best, state = v, copy.deepcopy(m.state_dict())\n    m.load_state_dict(state); m.eval(); return m\n\nm3 = train_aug(XT[tr], yT[tr], XT[va], yT[va]); print(f\"official split with augmentation: test {acc(m3, XT[te], yT[te]):.1%}\")\naug = {}\nfor s in sorted(set(spk)):\n    m4 = train_aug(XT[(spk != s) & tr], yT[(spk != s) & tr], XT[(spk != s) & va], yT[(spk != s) & va])\n    aug[s] = acc(m4, XT[spk == s], yT[spk == s]); print(f\"held out {s:>9}: {aug[s]:.1%} (plain {held[s]:.1%})\")\nprint(f\"mean {np.mean(list(aug.values())):.1%} (plain {np.mean(list(held.values())):.1%})\")"),
 ("md", "## 7. CTC by hand"),
 ("code", "def ctc_collapse(path):\n    out, prev = [], None\n    for c in path:\n        if c != prev: out.append(c)\n        prev = c\n    return \"\".join(c for c in out if c != \"-\")\nfor p in (\"-ss-eev-enn-\", \"hel-lo\", \"hello\"):\n    print(f\"{p!r:>16} -> {ctc_collapse(p)!r}\")\nfor T in (3, 4):\n    n = sum(ctc_collapse(p) == \"ab\" for p in itertools.product(\"-ab\", repeat=T))\n    print(f\"paths of {T} frames that collapse to 'ab': {n}\")"),
 ("md", "## 8. Edge corner: how fast does it listen?\n\nThe lesson’s numbers come from the course machine. These are yours."),
 ("code", "def median_time(f, n):\n    for _ in range(10): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\none_second = np.random.default_rng(0).standard_normal(SR).astype(np.float32)\nprint(f\"log-mel features for 1 s of audio: {median_time(lambda: log_mel(one_second), 200) * 1e3:.3f} ms\")\npath = os.path.join(tempfile.gettempdir(), \"l29.pt\"); torch.save(model.state_dict(), path); print(\"file:\", os.path.getsize(path), \"bytes\")\nfor threads in sorted({1, torch.get_num_threads()}):\n    torch.set_num_threads(threads)\n    with torch.inference_mode():\n        print(f\"{threads} thread(s): one clip {median_time(lambda: model(XT[:1]), 200) * 1e3:.3f} ms | {int(te.sum())} clips {median_time(lambda: model(XT[te]), 10) * 1e3:.1f} ms\")"),
 ("md", "## Try changing this\n\n- Use 20 mel bands instead of 40 (change `NMEL` and the linear layer’s size). What happens to accuracy?\n- Train on two speakers only, test on the other four. How far does it fall?\n- Record yourself saying a digit at 8 kHz, run it through `log_mel` and `fix_len`, and see what the model answers."),
]

F = "../lessons/29-speech-recognition/"
TERMS = [
 dict(id="sample-rate", name="Sample rate", also="sampling rate, Hz, kHz", defn="How many times per second a signal is measured. A recording can only hold pitches up to half its sample rate.",
      phys="8,000 samples a second hold speech up to 4,000 Hz: a 0.42 s spoken digit is about 3,360 numbers.", first=(F + "#sound", "Lesson 29 · 1 Sound as numbers"), rel=["spectrogram"]),
 dict(id="spectrogram", name="Spectrogram", also="short-time Fourier transform, STFT", defn="A picture of a sound: cut it into short overlapping windows, measure each window’s frequencies with the Fourier transform, and lay the windows side by side. Time runs across, pitch up, brightness is energy.",
      phys="Vowels appear as a few bright horizontal bands; an “s” as a hiss across the top.", first=(F + "#spectro", "Lesson 29 · 2 Spectrograms"), rel=["sample-rate", "mel-spectrogram"]),
 dict(id="mel-spectrogram", name="Mel spectrogram", also="log-mel features, filter bank features", defn="A spectrogram whose frequencies are grouped into bands on the mel scale, which follows how people hear pitch, with the log of each band’s energy taken.",
      phys="40 mel bands by 80 frames of 10 ms: each spoken digit becomes a 40 × 80 picture.", first=(F + "#mel", "Lesson 29 · 3 Mel and log"), rel=["spectrogram"]),
 dict(id="ctc", name="CTC (connectionist temporal classification)", also="CTC loss, CTC decoding", defn="A way to train and read sequence outputs without knowing where each symbol starts: the network outputs one symbol or a blank per frame; repeats are merged and blanks dropped, and training adds up every path that collapses to the right answer.",
      phys="“–ss–eev–enn–” collapses to “seven”; the blank in “hel–lo” keeps both l’s.", first=(F + "#ctc", "Lesson 29 · 6 From words to sentences"), rel=["recurrent-neural-network", "attention"]),
 dict(id="keyword-spotting", name="Keyword spotting", also="wake-word detection, KWS", defn="Recognising a small, fixed set of spoken words or commands, usually with a small model that listens all the time on the device itself.",
      phys="A 30,058-parameter CNN reads one second of audio in about 1 ms on a laptop processor.", first=(F + "#edge", "Lesson 29 · 7 Edge corner"), rel=["mel-spectrogram", "convolutional-network"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l29_yt.py"))
