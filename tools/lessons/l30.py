"""Lesson 30 · Text-to-speech and an offline voice loop. NumPy only; runs in the in-browser lab. Code in l30_core.py, also in the notebook.
Vowels from a 120 Hz buzz through three formant resonances (Peterson and Barney, adult male; bandwidths 90, 110, 170 Hz):
"a" (father) 730/1090/2440, "i" (see) 270/2290/3010, "u" (boot) 300/870/2240. For "a", the loudest harmonics after the fundamental are at 720 and 1,080 Hz (spectrum peaks 719 and 1,094 Hz).
Griffin-Lim on 0.5 s of "a" (16 kHz, 25 ms windows, 10 ms hop, FFT 512), spectral error: random phase 0.60, 10 rounds 0.21, 50 rounds 0.12, 100 rounds 0.10.
Voice activity: 0.5 s noise, 0.5 s "i", 0.3 s pause, 0.4 s "u", 0.6 s noise; noise about -50 dB, speech about -16 dB, threshold -35 dB.
Hold 10 ms: segments 500-1,000 and 1,300-1,700 ms. Hold 200 ms: 500-1,190 and 1,300-1,890 ms. Hold 500 ms: one segment 500-2,190 ms.
Edge corner, course machine (cloud VM, Intel Xeon 2.10 GHz, 4 cores, NumPy 2.5), four runs, per second of audio:
formant synthesis 11-12 ms; voice activity 0.028-0.029 ms; Griffin-Lim 10 rounds 17-18 ms, 100 rounds 158-275 ms. Spoken-digit model 0.6-0.9 ms per 0.8 s clip (Lesson 29); every other row is per second of audio."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
CORE = open(os.path.join(HERE, "l30_core.py")).read()
DUREF = open(os.path.join(HERE, "l30_duplex_ref.py")).read()
G = "../../glossary/#"
S = []
S.append(dict(id="pipeline", toc="From text to sound", h2="From text to sound, in four steps", body=f'''
  <p><a href="{G}text-to-speech">Text-to-speech</a>, TTS, runs Lesson 29 backwards. Every system, from a 1980s talking calculator to a modern neural voice, has the same four steps:</p>
  <ol class="work">
   <li><b>Normalise the text.</b> “Turn left in 200 m at 5:30” becomes “turn left in two hundred metres at five thirty”. Numbers, units, dates and abbreviations must be spelled out, and the right reading depends on context: “Dr.” is doctor or drive.</li>
   <li><b>Turn words into <a href="{G}phoneme">phonemes</a></b>, the sound units of a language. “turn left” becomes T ER N · L EH F T. A pronunciation dictionary covers common words; a small model guesses the rest.</li>
   <li><b>Predict the sound’s picture.</b> An acoustic model decides how long each phoneme lasts, where the pitch rises and falls, and outputs a mel spectrogram, the picture of Lesson 29.</li>
   <li><b>Turn the picture into a wave.</b> A <a href="{G}vocoder">vocoder</a> makes the actual air-pressure numbers.</li>
  </ol>
  <p>This lesson builds the physical core of steps 3 and 4 by hand, in NumPy, so you can hear why they are hard, and then puts listening and speaking together into a voice loop that runs with no network.</p>'''))

S.append(dict(id="source", toc="How voices work", h2="How a voice works: a buzz and a filter", body=f'''
  <p>Speech is a source and a filter. The vocal folds in the throat open and close about 120 times a second for a typical adult male voice, more for women and children: a buzz rich in harmonics, at 120, 240, 360 Hz and so on.</p>
  <p>The throat, mouth and lips then act as a filter with a few resonances, the <a href="{G}formant">formants</a>, which make some harmonics loud and others quiet. Moving the tongue and lips moves the formants, and that is the difference between vowels. The pitch is the buzz; the vowel is the filter.</p>
  <h3>Worked example: the vowel in “father”</h3>
  <ul class="work">
   <li>Measured formants for an adult male (Peterson and Barney, 1952): F1 = 730 Hz, F2 = 1,090 Hz, F3 = 2,440 Hz.</li>
   <li>With a 120 Hz buzz, the harmonics nearest F1 and F2 are the 6th, 720 Hz, and the 9th, 1,080 Hz. They come out loudest, which is exactly what the notebook’s spectrum shows.</li>
   <li>The vowel in “see” has F1 = 270 Hz and F2 = 2,290 Hz: the tongue high and forward, a small space at the back and a large resonance at the front.</li>
  </ul>
  <p>Old formant synthesisers, still used in screen readers because they are tiny and fast, build speech exactly this way.</p>
  {quizbox("q1")}'''))

S.append(dict(id="lab", toc="The vowel lab", h2="Try it: make vowels", body='''
  <p>This is a formant synthesiser. The curve is the filter; the vertical lines are the harmonics of the buzz, their heights set by the curve. Press a vowel to load its formants, move the sliders, and press Play to hear it. The sound is computed in your browser by the same formula as the notebook.</p>
  <div class="btns" id="vwpre" role="group" aria-label="Vowel"></div>
  <div class="ctl"><label for="vwf1">F1 (Hz)</label><input id="vwf1" type="range" min="200" max="1000" step="10" value="730"><output id="vwf1o">730</output></div>
  <div class="ctl"><label for="vwf2">F2 (Hz)</label><input id="vwf2" type="range" min="600" max="2600" step="10" value="1090"><output id="vwf2o">1090</output></div>
  <div class="ctl"><label for="vwp">Pitch of the buzz (Hz)</label><input id="vwp" type="range" min="80" max="300" step="5" value="120"><output id="vwpo">120</output></div>
  <div class="btns"><button id="vwplay" aria-pressed="false">Play</button></div>
  <svg id="vw" class="fig2" viewBox="0 0 520 200" role="img" aria-label="Formant filter curve and the harmonics of the buzz"></svg>
  <div class="res" id="vwres" aria-live="polite"></div>
  <p>Raise the pitch from 120 to 250 Hz: the vowel stays the same but the harmonics spread out, so the filter is sampled more coarsely. That is why children’s and sopranos’ vowels are harder to tell apart. Slide F2 from 2,290 down to 870 Hz with F1 low and you glide from “ee” to “oo”, moving your own tongue backwards as you listen. These two numbers carry most of what makes a vowel.</p>'''))

S.append(dict(id="vocoder", toc="Picture to wave", h2="From picture back to wave: the vocoder", body=f'''
  <p>A spectrogram keeps how strong each frequency is in each window, but throws away the phase: where in its cycle each wave is. To play the picture, the phase must be invented again. The classic method, Griffin-Lim, guesses a random phase, turns the picture into a wave, measures that wave’s spectrogram, keeps its phase but puts back the right strengths, and repeats.</p>
  <h3>Measured: rebuilding half a second of “father”</h3>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>rounds</th><th>0 (random phase)</th><th>10</th><th>50</th><th>100</th></tr></thead><tbody>
   <tr><td>spectral error</td><td>0.60</td><td>0.21</td><td>0.12</td><td>0.10</td></tr>
  </tbody></table></div>
  <p>The error is how far the rebuilt wave’s spectrogram is from the target, relative to the target. Random phase sounds like whispering through a fan; after 100 rounds it is close, but with a metallic buzz that ears notice easily.</p>
  <p>Neural vocoders such as HiFi-GAN learn to produce the wave directly from a mel spectrogram, sound far more natural, and need one pass instead of a hundred. In modern open systems the acoustic model and vocoder are trained together, as in VITS, the model family behind the open Piper voices.</p>
  {quizbox("q2")}'''))

STEP = stepper_html("loopsteps", "Worked example: one turn of an offline voice loop",
    "Someone says a command and stops talking. Times are measured on the course machine. Press Play, or use Back and Next.",
    "Step-through of a voice loop timeline from end of speech to first sound of the reply", "0 0 440 230")
S.append(dict(id="loop", toc="The voice loop", h2="The voice loop: listen, decide, speak", body=f'''
  <p>A voice assistant that works with no network is a loop of the pieces from this stage:</p>
  <ul class="work">
   <li><a href="{G}voice-activity-detection">Voice activity detection</a> watches the microphone and marks when someone is speaking;</li>
   <li>speech recognition (Lesson 29) turns the spoken part into text or a command;</li>
   <li>something decides what to do and what to say: a rule for a simple device, a language model later in the course (Stage 6 and 10);</li>
   <li>text-to-speech says the reply.</li>
  </ul>
  <p>The simplest voice detector compares each 10 ms frame’s energy with a threshold. Here, background noise is about −50 dB and speech about −16 dB, so −35 dB separates them. The hard part is deciding the person has finished, not that they have paused. The detector keeps “speaking” on for a hold time after the sound stops:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>hold time</th><th>two words with a 300 ms pause between</th><th>decided finished</th></tr></thead><tbody>
   <tr><td>10 ms</td><td>two separate pieces</td><td>at once, 10 ms after the end</td></tr>
   <tr><td>200 ms</td><td>still two pieces</td><td>190 ms after the end</td></tr>
   <tr><td>500 ms</td><td>one utterance</td><td>490 ms after the end</td></tr>
  </tbody></table></div>
  {STEP}
  <p>The lesson of the timeline: the computing takes a few milliseconds, and the waiting takes hundreds. Every voice system trades cutting people off mid-sentence against making them wait.</p>
  {quizbox("q3")}'''))

MC_REPO = "https://github.com/OpenBMB/MiniCPM-o"
MC_DOC = "https://openbmb.cn/docs/en/models/minicpm-o/minicpm-o-5.5"
MC_PAPER = "https://arxiv.org/abs/2604.27393"
DU = __import__("json").load(open(os.path.join(HERE, "l30_duplex.json")))
def drow(c):
    v = DU["chunks"][c]; return f'<tr><td>{c} s</td><td class="num">{v["decisions_per_s"]:g}</td><td class="num">{v["react_mean_ms"]:,} ms (at most {v["react_max_ms"]:,})</td><td class="num">{v["talkover_mean_ms"]:,} ms</td></tr>'
S.append(dict(id="duplex", toc="Full duplex", h2="Another way to build the loop: listen while speaking", body=f'''
  <p>Our loop takes turns, like a walkie-talkie: it listens, waits out the hold time, then speaks, and while it speaks it does not listen. That is <a href="{G}full-duplex">half duplex</a>. Say “stop” in the middle of its reply and it talks on to the end. A phone call is <b>full duplex</b>: both sides can talk and hear at once, so you can cut in, and the other person can say “mm-hm” while you talk.</p>
  <p>A newer kind of open model does the whole loop itself. One model takes sound, and often video, in all the time, and gives text and speech out, on one shared timeline cut into short chunks. The MiniCPM-o 4.5 report (<a href="{MC_PAPER}">Cui and others, 2026</a>) explains how its model decides. In each chunk it first predicts one control token, <b>listen</b> or <b>speak</b>, and only then the content; a silent chunk holds just the listen token. The team tried chunks of 1.0, 0.2 and 0.1 s and write that 1.0 s “provides the best balance”. Because the model decides in every chunk, from what it hears and understands, it leans less on a separate voice detector with a fixed hold time.</p>
  <h3>Worked example: what the chunk length costs</h3>
  <ul class="work">
   <li>The model can start, stop or change course only at a chunk boundary. If you stop talking at a random moment inside a 1.0 s chunk, it can react 0 to 1.0 s later: 0.5 s on average, because on average you stop halfway through.</li>
   <li>With 0.2 s chunks, it reacts 0 to 0.2 s later, 0.1 s on average, but it must make 5 decisions a second instead of 1, each a step of a large model.</li>
   <li>If you cut in while it is talking, it hears you in the next chunk. With a 2 s reply, our turn-taking loop talks over you for the rest of the reply, about 1 s on average; a model with 1.0 s chunks, for about 0.5 s.</li>
  </ul>
  <p>The notebook checks these sums by simulation: {DU["trials"]:,} random stop times and {DU["trials"]:,} random interruptions of a {DU["reply_s"]:g} s reply (worked out, not timed on a device).</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>chunk</th><th>decisions a second</th><th>reacts after you stop</th><th>talks over you, on average</th></tr></thead><tbody>
   <tr><td>our loop, hold 200 ms</td><td class="num">—</td><td class="num">190 ms</td><td class="num">{DU["half_talkover_mean_ms"]:,} ms</td></tr>
   {"".join(drow(c) for c in DU["chunks"])}
  </tbody></table></div>
  <h3>An example: MiniCPM-o 5.5</h3>
  <p>OpenBMB, from Tsinghua University’s NLP lab and the company ModelBest, released MiniCPM-o 5.5 as open weights on 29 December 2026; its page says the code and weights are under <b>Apache-2.0</b> (<a href="{MC_REPO}">the model’s code page</a>). It is a <a href="{G}mixture-of-experts">mixture of experts</a> with 35 billion parameters in all, of which about 3 billion work on each token, written “35B-A3B”. It takes text, images, audio and video in, and gives text and speech out. The rest of this paragraph is the maker’s own claim, not checked by us (<a href="{MC_DOC}">its guide</a>): it keeps watching and talking while a tool it called is still running; it runs in real time on an M4 iPad; and their scheduling of experts cuts its memory on a device from 42.4 to 7.58 GiB. They list llama.cpp, vLLM and SGLang among the programs that run it, with GGUF files among its formats. We could not open its Hugging Face model card from the course machine, so read the card and its licence yourself before you use it.</p>
  <h3>Which loop to build</h3>
  <ul>
   <li><b>Taking turns</b>, as in this lesson: a few milliseconds of computing on any small board, easy to test, and it speaks only when its rules say so. It cannot be cut in on unless you add that.</li>
   <li><b>One full-duplex model:</b> natural to talk to, can be interrupted, and judges the end of a turn from meaning, not from silence. It needs gigabytes of memory and a fast chip, and because it decides for itself when to speak, test it with real people before you trust it.</li>
   <li><b>In between:</b> keep the turn-taking loop and let the voice detector keep listening while it speaks, so “stop” can cut the reply short. The speaker then needs echo cancelling, or the loop hears its own voice and interrupts itself.</li>
  </ul>
  {quizbox("q4")}'''))
S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: the loop’s time budget", body='''
  <div class="note edge">
  <p><b>Measured</b> with NumPy on the course machine (cloud virtual machine, Intel Xeon 2.10 GHz, 4 cores), four separate runs, for each second of audio; the machine is shared, so times spread:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>piece</th><th>time</th></tr></thead><tbody>
   <tr><td>energy voice detection</td><td>0.028 to 0.029 ms</td></tr>
   <tr><td>spoken-digit model (Lesson 29), one 0.8 s clip</td><td>0.6 to 0.9 ms</td></tr>
   <tr><td>formant synthesis</td><td>11 to 12 ms</td></tr>
   <tr><td>Griffin-Lim, 10 rounds</td><td>17 to 18 ms</td></tr>
   <tr><td>Griffin-Lim, 100 rounds</td><td>158 to 275 ms</td></tr>
  </tbody></table></div>
  <p>Everything here runs far faster than speech, so a small board can keep up, but notice where the time goes: the voice detector’s hold time, 200 to 500 ms, outweighs all the computing.</p>
  <p>A good loop starts speaking as soon as the first part of the reply is ready instead of waiting for the whole sentence, and some can be interrupted. Real neural recognisers and voices cost much more than these hand-built pieces; measure the ones you choose, on your board, with the same kind of table.</p>
  <p>A full-duplex model of section 6 has another budget: no hold time, but a step of a large model in every chunk. For MiniCPM-o 5.5 the maker’s own figure is 7.58 GiB of memory on a device after their optimisations; we have not measured it.</p>
  </div>'''))

S.append(dict(id="meaning", toc="Real world", h2="Where offline voices speak", body='''
  <div class="ex">
   <div><h3>Screen readers</h3><p>Blind users often prefer fast, clear formant voices such as eSpeak NG (GPL-3.0) at high speed over natural-sounding ones.</p></div>
   <div><h3>Open neural voices</h3><p>Piper (MIT code) speaks with VITS voices on a Raspberry Pi; each voice has its own licence, from its training recordings, so read the voice’s card before shipping it.</p></div>
   <div><h3>Machines that report</h3><p>A drone or a factory controller announcing “battery low” or “door open” with no network and no screen.</p></div>
   <div><h3>Care</h3><p>Voice-banking lets people who will lose their voice record it, so a synthesiser can later speak as them; check consent carefully when copying any real voice.</p></div>
  </div>'''))

S.append(dict(id="prosody", toc="Prosody", num=False, fold=True, h2="Prosody: what the words alone do not say", body='''
  <p>“You’re coming.” and “You’re coming?” have the same phonemes; only the pitch at the end differs. Pitch, timing and loudness together, the prosody, carry questions, emphasis and emotion. Early systems added prosody with hand-written rules; neural acoustic models learn it from recordings, which is why they sound natural, and why they sometimes stress the wrong word in a long sentence. Some systems accept markup, such as SSML, to set pauses and emphasis by hand.</p>'''))

ROUTE = [("The idea", "Sections 1–2 · the four steps of TTS, and how a voice works", ["pipeline", "source"]),
         ("Hear it", "Sections 3–4 · the vowel lab, and rebuilding a wave from its picture", ["lab", "vocoder"]),
         ("Close the loop", "Sections 5–7 · voice detection, the loop’s timeline, listening while speaking, the edge corner", ["loop", "duplex", "edge"]),
         ("Use it and prove it", "Section 8, the quiz, then the notebook", ["meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["With a 120 Hz buzz, which harmonic lies nearest a formant at 730 Hz?", ["The 6th, at 720 Hz", "The 1st, at 120 Hz", "The 7th, at 730 Hz", "None"], 0, "6 × 120 = 720.",
   [None, "That is the fundamental.", "7 × 120 is 840.", "Every formant has a nearest harmonic."]],
  ["What makes the vowel in “see” different from the vowel in “father”?", ["The pitch of the buzz", "The formants", "The loudness", "The speed"], 1, "The formants are set by the shape of the mouth and tongue: the pitch is the buzz, the vowel is the filter.",
   ["The same pitch can say any vowel.", None, "Loudness changes neither.", "Speed changes length, not the vowel."]],
 ],
 "q2": [
  ["Why does turning a spectrogram back into sound need a vocoder?", ["The spectrogram is too small", "Phases are lost and must be rebuilt", "Every speaker needs a vocoder of their own", "It is faster than any other way"], 1, "The spectrogram keeps only strengths, not phases: phase is thrown away when the picture is made.",
   ["Size is not the issue.", None, "It is about the numbers, not the speaker.", "It is the slow part."]],
  ["Griffin-Lim’s error fell from 0.60 to 0.10 in 100 rounds. What did it cost for one second of audio on the course machine?", ["About 0.03 ms", "About 0.2 s", "About 1 ms", "About 10 s"], 1, "158 to 275 ms: fine for short replies, slow for long ones.",
   ["That is voice detection.", None, "That is the digit model.", "Far less than that."]],
 ],
 "q3": [
  ["Why do voice detectors keep “speaking” on for a while after the sound stops?", ["To save battery power", "So short pauses don’t end the turn", "To measure the loudness", "Because microphones lag"], 1, "So a short pause inside a sentence does not end the turn: with 500 ms the two words became one utterance.",
   ["It costs time, not power.", None, "Loudness is measured every frame.", "It is a choice, not a delay in the hardware."]],
  ["In the measured loop, what took the most time between the end of speech and the reply?", ["Running speech recognition", "The detector’s hold time", "Normalising the reply text", "The voice detector’s maths"], 1, "Waiting out the voice detector’s hold time: hundreds of milliseconds of waiting against a few of computing.",
   ["About 1 ms.", None, "Microseconds.", "0.03 ms per second of audio."]],
 ],
 "q4": [
  ["Our loop is speaking a 2 s reply and you say “stop”. What happens?", ["It stops at the next 10 ms frame", "It talks on to the end of its reply", "It stops at the next chunk boundary", "It lowers its voice and keeps going"], 1, "Half duplex: it does not listen while it speaks.",
   ["It is not listening then.", None, "That is a full-duplex model.", "It has no rule for that."]],
  ["A full-duplex model uses 1.0 s chunks. You stop talking at a random moment. How long until it can react, on average?", ["About 10 ms", "About 0.5 s", "About 2 s", "About 1.5 s"], 1, "Half a chunk, on average.",
   ["That is one voice-detector frame.", None, "More than a whole chunk.", "More than a whole chunk."]],
 ],
 "final": [
  ["What are the four steps of text-to-speech, in order?", ["Vocoder, phonemes, text, spectrogram", "Text, phonemes, spectrogram, vocoder", "Phonemes, text, wave, spectrogram", "Spectrogram, vocoder, text, phonemes"], 1, "Normalise the text, turn it into phonemes, an acoustic model makes a spectrogram, a vocoder makes the wave: text in, wave out.",
   ["That is backwards.", None, "The wave comes last.", "Text comes first."]],
  ["Why must “200 m” be normalised?", ["It is too short to read", "Digits must become words first", "So it can be translated", "It need not be normalised"], 1, "Numbers and units must be spelled out as words before they can be turned into sounds: “two hundred metres”, read by context.",
   ["Length is not the issue.", None, "It stays in English.", "A phoneme step cannot read digits."]],
  ["What is a phoneme?", ["A letter of the alphabet", "A sound unit of a language", "A whole word, as it is spoken", "A formant of the speaker’s voice"], 1, "Such as the T and ER in “turn”: spelling and sound differ, “turn” has four letters and three phonemes.",
   ["Letters are spelling.", None, "Words contain several.", "Formants are resonances."]],
  ["Why can a full-duplex model be interrupted when our loop cannot?", ["It talks more quietly than our loop", "It listens in every chunk, even while it speaks", "It uses a longer hold time", "It has no vocoder"], 1, "Half duplex takes turns; full duplex hears all the time.",
   ["Loudness is not it.", None, "It needs no fixed hold time.", "It still makes sound."]],
  ["What does Griffin-Lim do?", ["Removes background noise", "Rebuilds the missing phase", "Detects when someone speaks", "Normalises the input text"], 1, "It rebuilds the missing phase by repeatedly converting between wave and spectrogram: a classic vocoder.",
   ["It does not denoise.", None, "That is voice detection.", "That is step 1."]],
  ["What does a hold time of 500 ms cost, compared with 200 ms?", ["Nothing at all, it is free", "About 300 ms more wait", "Lower recognition accuracy", "Twice as much memory"], 1, "Decided 490 ms after the end instead of 190 ms, in return for not splitting a sentence at a short pause.",
   ["It costs time.", None, "It is about timing.", "Memory is unchanged."]],
  ["Why read a voice model’s card before shipping an open neural voice?", ["To learn its speed", "Each voice has its own licence", "To check its colour", "It is not needed"], 1, "Each voice carries its own licence from its training recordings, and copying a real voice needs consent; code and voice licences can differ.",
   ["Speed is measured, not licensed.", None, "There is no colour.", "Licences matter."]],
  ["All the measured pieces ran far faster than speech. What still limits a small board?", ["Nothing: it will all be fine", "Bigger neural models", "The speed of the microphone", "Normalising the text"], 1, "Bigger neural recognisers and voices cost much more and must be measured on the board: the hand-built pieces are a floor, not a forecast.",
   ["Real models are heavier.", None, "The microphone is fast.", "It is cheap."]],
 ],
}

LOOPJS = r'''
const EV=[['user stops talking',0,'var(--ink)'],['detector waits its hold time',200,'var(--acc)'],['recognise (Lesson 29)',201,'var(--hot)'],['decide the reply',201,'var(--hot)'],['synthesise 0.5 s of reply',207,'var(--hot)'],['first sound plays',207,'var(--ok)']];
function draw(st){let h='';const x0=30,W=380,X=t=>x0+t/250*W;
 h+=`<line x1="${x0}" y1="190" x2="${x0+W}" y2="190" style="stroke:var(--line2);stroke-width:1.5"/>`;
 [0,50,100,150,200,250].forEach(t=>h+=`<text x="${X(t)}" y="208" text-anchor="middle" style="font:500 12px var(--f-mono);fill:var(--mute)">${t}</text>`);
 h+=`<text x="${x0+W}" y="224" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">ms after the end of speech</text>`;
 EV.slice(0,st+1).forEach(([n,t,c],i)=>{const prev=i?EV[i-1][1]:0,y=20+i*28;
  if(t>prev)h+=`<rect x="${X(prev)}" y="${y-10}" width="${Math.max(2,X(t)-X(prev))}" height="14" rx="3" style="fill:${c};opacity:0.85"/>`;
  else h+=`<circle cx="${X(t)}" cy="${y-3}" r="5" style="fill:${c}"/>`;
  h+=`<text x="${X(t)+8}" y="${y+1}" style="font:600 12px var(--f-body);fill:var(--ink)">${n}</text>`;
  h+=`<line x1="${X(t)}" y1="${y+6}" x2="${X(t)}" y2="190" style="stroke:${c};stroke-dasharray:2 3;opacity:0.6"/>`});
 return h}
const SS=[['The end of speech','The person stops. The loop does not know yet whether this is a pause or the end.','t = 0'],
 ['Waiting','With a 200 ms hold time, the detector declares the turn over at about 190 ms.','<mark>about 200 ms of waiting</mark>'],
 ['Recognise','The spoken-digit CNN reads the clip.','under 1 ms'],
 ['Decide','For a simple device, a rule: “three” means set the fan to speed 3.','microseconds'],
 ['Synthesise','Half a second of reply by formant synthesis.','about 6 ms'],
 ['Speak','The first sound leaves the speaker about 0.2 s after the person stopped.','<mark>almost all of it was waiting</mark>']];
AM.stepper('loopsteps',{steps:SS,draw});
'''

LAB = r'''
const $=id=>document.getElementById(id);const BW=[90,110,170];const PRE={'a (father)':[730,1090,2440],'i (see)':[270,2290,3010],'u (boot)':[300,870,2240]};let F3=2440,ctx=null;
function env(f,F){let a=1;F.forEach((Fi,i)=>{a/=Math.sqrt(Math.pow(1-(f/Fi)**2,2)+Math.pow(f*BW[i]/(Fi*Fi),2))});return a}
$('vwpre').innerHTML=Object.keys(PRE).map((k,i)=>`<button data-k="${k}" aria-pressed="${i===0}">${k}</button>`).join('');
$('vwpre').querySelectorAll('button').forEach(b=>b.onclick=()=>{const p=PRE[b.dataset.k];$('vwf1').value=p[0];$('vwf2').value=p[1];F3=p[2];$('vwpre').querySelectorAll('button').forEach(c=>c.setAttribute('aria-pressed',c===b));draw()});
function cur(){return {F:[+$('vwf1').value,+$('vwf2').value,F3],f0:+$('vwp').value}}
function draw(){const {F,f0}=cur();$('vwf1o').textContent=F[0];$('vwf2o').textContent=F[1];$('vwpo').textContent=f0;
 const x0=40,W=460,y0=170,H=150,fmax=4000,X=f=>x0+f/fmax*W,dB=a=>20*Math.log10(a),Y=d=>y0-Math.max(0,Math.min(H,(d+40)/70*H));let h='';
 [0,1000,2000,3000,4000].forEach(f=>h+=`<line x1="${X(f)}" y1="${y0}" x2="${X(f)}" y2="${y0-H}" style="stroke:var(--line);stroke-width:0.6"/><text x="${X(f)}" y="${y0+14}" text-anchor="middle" style="font:500 12px var(--f-mono);fill:var(--mute)">${f}</text>`);
 h+=`<text x="${x0+W}" y="${y0+28}" text-anchor="end" style="font:500 12px var(--f-body);fill:var(--mute)">Hz</text>`;
 for(let k=1;k*f0<=fmax;k++){const f=k*f0,d=dB(env(f,F)/k);h+=`<line x1="${X(f).toFixed(1)}" y1="${y0}" x2="${X(f).toFixed(1)}" y2="${Y(d).toFixed(1)}" style="stroke:var(--acc);stroke-width:1.6"/>`}
 let p='';for(let f=20;f<=fmax;f+=10)p+=(f===20?'M':'L')+X(f).toFixed(1)+' '+Y(dB(env(f,F))).toFixed(1);h+=`<path d="${p}" style="fill:none;stroke:var(--hot);stroke-width:2.4"/>`;
 F.forEach((Fi,i)=>h+=`<text x="${X(Fi)}" y="${y0-H-4}" text-anchor="middle" style="font:700 12px var(--f-mono);fill:var(--hot)">F${i+1}</text>`);
 $('vw').innerHTML=h;
 let best=null,bd=1e9;Object.entries(PRE).forEach(([k,p])=>{const d=Math.hypot((p[0]-F[0])/100,(p[1]-F[1])/300);if(d<bd){bd=d;best=k}});
 const loud=[];for(let k=1;k*f0<4000;k++)loud.push([k*f0,env(k*f0,F)/k]);loud.sort((a,b)=>b[1]-a[1]);
 $('vwres').innerHTML=`<div><span>Loudest three harmonics</span><b class="num">${loud.slice(0,3).map(x=>x[0]).sort((a,b)=>a-b).join(', ')} Hz</b></div><div><span>Closest of the three vowels</span><b class="num">${best}</b></div>`}
function play(){const {F,f0}=cur();ctx=ctx||new (window.AudioContext||window.webkitAudioContext)();const sr=16000,n=Math.round(0.6*sr),buf=ctx.createBuffer(1,n,sr),d=buf.getChannelData(0);
 const K=Math.floor(sr/2/f0),amp=[];for(let k=1;k<=K;k++)amp.push(env(k*f0,F)/k);let m=0;
 for(let i=0;i<n;i++){let s=0;const t=i/sr;for(let k=1;k<=K;k++)s+=amp[k-1]*Math.sin(2*Math.PI*f0*k*t);d[i]=s;m=Math.max(m,Math.abs(s))}
 for(let i=0;i<n;i++){const fade=Math.min(1,i/400,(n-i)/400);d[i]=0.5*d[i]/m*fade}
 const src=ctx.createBufferSource();src.buffer=buf;src.connect(ctx.destination);src.start()}
['vwf1','vwf2','vwp'].forEach(id=>$(id).oninput=draw);$('vwplay').onclick=play;draw();
'''

LESSON = dict(
    num=30, slug="30-text-to-speech", stage=5, stage_name="Vision, sequences and speech", concept="tts",
    title="Text-to-speech and an offline voice loop", short="Text-to-speech and a voice loop",
    lede="Make a machine talk back, with no network. You will follow text through normalisation and phonemes, build vowels from a buzz and a filter and hear them, rebuild a wave from its spectrogram, detect when someone has finished speaking, time a whole listen-decide-speak loop to see where the delay really comes from, and meet open models that listen while they speak.",
    minutes=58, needs="needs Lesson 29",
    sections=S, route=ROUTE, quiz=QUIZ, js=[LOOPJS, LAB],
    notebook="lesson-30-text-to-speech.ipynb",
    nb_intro="Now type it yourself, in plain NumPy. The notebook normalises a sentence and looks up its phonemes, synthesises and plays the three vowels, rebuilds a wave with Griffin-Lim and measures its error, runs a voice detector with three hold times, and times every piece of the loop on your machine.",
    keyterms=[("text-to-speech", "text-to-speech"), ("phoneme", "phoneme"), ("formant", "formant"), ("vocoder", "vocoder"), ("voice-activity-detection", "voice activity detection"), ("full-duplex", "full duplex")],
    prev=("Lesson 29 · Speech recognition offline", "From sound to words.", "../29-speech-recognition/"),
    next=("Lesson 31 · The transformer block", "Stage 6 begins.", "../31-transformer/"),
    next_text="This finishes Stage 5. Next, Stage 6 opens with the transformer block: the attention of Lesson 28 with position, normalisation and a small network, stacked into the design behind every open language model, with the first paper walk-through.",
    read='<a href="../../sources/#src-slp3">Jurafsky & Martin, Speech and Language Processing</a>, chapter 17, Text-to-Speech (text normalisation, grapheme-to-phoneme conversion, acoustic models and vocoders). Free; read it after the lesson. For section 6, the <a href="https://arxiv.org/abs/2604.27393">MiniCPM-o 4.5 report</a>, on how one model listens and speaks in chunks.',
)

CHEAT = dict(
    lede="The four steps of TTS, the source-filter model and formants, vocoders and phase, voice activity and hold time, and the loop’s time budget. Prints on one sheet.",
    key_aria="a voice is a buzz of harmonics at multiples of the pitch, shaped by the formant filter",
    key=[(None, "speech(f)", "What you hear", "at each harmonic k × f₀"), ("=", "buzz(k f₀) × filter(f; F1, F2, F3)", "Source × filter", "pitch from the buzz, vowel from the filter")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p><a href="../../../glossary/#text-to-speech">Text-to-speech</a>: normalise text, map to <a href="../../../glossary/#phoneme">phonemes</a>, predict a spectrogram, and turn it into a wave with a <a href="../../../glossary/#vocoder">vocoder</a>. A voice loop adds <a href="../../../glossary/#voice-activity-detection">voice detection</a> and recognition, and its delay is mostly waiting.</p>'),
     dict(h="Worked numbers", body='<table><tr><td>“father”</td><td class="eq">F1 730 · F2 1,090 Hz</td></tr><tr><td>“see”</td><td class="eq">F1 270 · F2 2,290 Hz</td></tr><tr><td>Loud harmonics, 120 Hz buzz</td><td class="eq">720 and 1,080 Hz</td></tr><tr><td>Griffin-Lim error</td><td class="eq">0.60 → 0.21 → 0.10</td></tr></table>'),
     dict(h="Voice detection", body='<table><tr><td>Noise · speech</td><td class="eq">−50 · −16 dB</td></tr><tr><td>Threshold</td><td class="eq">−35 dB per 10 ms frame</td></tr><tr><td>Hold 200 ms</td><td class="eq">decided 190 ms after</td></tr><tr><td>Hold 500 ms</td><td class="eq">two words merge; 490 ms</td></tr></table>'),
     dict(h="Edge corner (measured)", body='<ul><li>Course machine, NumPy, per second of audio: detection 0.03 ms, formant synthesis 11 to 12 ms, Griffin-Lim 100 rounds 158 to 275 ms.</li><li>The hold time outweighs all computing.</li><li>Measure real models on your board.</li></ul>'),
     dict(h="Full duplex", body='<table><tr><td>Our loop</td><td class="eq">takes turns; deaf while speaking</td></tr><tr><td>One omni model</td><td class="eq">listen or speak token per chunk</td></tr><tr><td>1.0 s chunks</td><td class="eq">reacts 0.5 s later on average</td></tr><tr><td>MiniCPM-o 5.5</td><td class="eq">35B-A3B, Apache-2.0 (maker)</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Numbers and abbreviations need context.</li><li>Each open voice has its own licence.</li><li>Copying a real voice needs consent.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>k = np.arange(1, int(8000 // f0) + 1)                 # harmonics of the buzz\namp = envelope(k * f0, (730, 1090, 2440)) / k         # formant filter, buzz falls off\nx = (amp[:, None] * np.sin(2 * np.pi * f0 * k[:, None] * t)).sum(0)\nenergy_db = 10 * np.log10((frames ** 2).mean(1)); speaking = energy_db > -35</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). It uses only NumPy and matplotlib, so it runs in the browser lab too; the audio players work there as well. "
          "It follows the lesson: text to phonemes, vowels from a buzz and a filter, Griffin-Lim, voice detection, and the loop’s time budget. The quiz is at the end.")

NOTEBOOK = [
 ("md", "## 1. Text to phonemes\n\nA tiny normaliser for numbers up to 999 and a few units, and a hand-made pronunciation dictionary in ARPAbet symbols. Real systems use a large dictionary (such as the public CMU Pronouncing Dictionary) plus a model for unknown words."),
 ("code", "ONES = \"zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen\".split()\nTENS = \"_ _ twenty thirty forty fifty sixty seventy eighty ninety\".split()\ndef say_number(n):\n    if n < 20: return ONES[n]\n    if n < 100: return TENS[n // 10] + (\"\" if n % 10 == 0 else \" \" + ONES[n % 10])\n    return ONES[n // 100] + \" hundred\" + (\"\" if n % 100 == 0 else \" and \" + say_number(n % 100))\nUNITS = {\"m\": \"metres\", \"km\": \"kilometres\", \"kg\": \"kilograms\"}\ndef normalise(text):\n    out = []\n    for w in text.lower().replace(\",\", \"\").split():\n        if \":\" in w and all(p.isdigit() for p in w.split(\":\")):\n            h, m = map(int, w.split(\":\")); out.append(say_number(h) + (\"\" if m == 0 else \" \" + say_number(m)))\n        elif w.isdigit(): out.append(say_number(int(w)))\n        else: out.append(UNITS.get(w, w))\n    return \" \".join(out)\nLEX = {\"turn\": \"T ER N\", \"left\": \"L EH F T\", \"in\": \"IH N\", \"two\": \"T UW\", \"hundred\": \"HH AH N D R AH D\", \"metres\": \"M IY T ER Z\",\n       \"at\": \"AE T\", \"five\": \"F AY V\", \"thirty\": \"TH ER T IY\"}\ns = \"Turn left in 200 m at 5:30\"\nn = normalise(s); print(\"normalised:\", n)\nprint(\"phonemes:  \", \" · \".join(LEX.get(w, \"?\") for w in n.split()))"),
 ("md", "## 2. Vowels from a buzz and a filter"),
 ("code", CORE.split("def stft(")[0].strip() + "\nfrom IPython.display import Audio, display\nfig, ax = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)\nfor a, (name, F_) in zip(ax, VOWELS.items()):\n    x = vowel(F_); spec = np.abs(np.fft.rfft(x[:4096] * np.hanning(4096))); f = np.fft.rfftfreq(4096, 1 / SR)\n    a.plot(f, 20 * np.log10(spec / spec.max() + 1e-6), lw=0.7); a.set_xlim(0, 4000); a.set_title(name); a.set_xlabel(\"Hz\")\n    k = np.arange(2, 30); loud = sorted(int(v) for v in (k * 120)[np.argsort(-(envelope(k * 120.0, F_) / k))[:2]])\n    print(f\"{name}: formants {F_} | loudest harmonics after the fundamental {loud} Hz\")\n    display(Audio(x, rate=SR))\nax[0].set_ylabel(\"dB\"); plt.show()"),
 ("md", "## 3. From spectrogram back to wave: Griffin-Lim"),
 ("code", CORE.split("def stft(")[1].split("def frame_energy_db(")[0].join(["def stft(", ""]).strip() + "\nx = vowel(VOWELS[\"a (father)\"]); mag = np.abs(stft(x))\nfor rounds in (0, 10, 50, 100):\n    y, err = griffin_lim(mag, rounds, length=len(x))\n    print(f\"{rounds:>3} rounds: spectral error {err:.2f}\")\nprint(\"original, then rebuilt with 0 and 100 rounds:\")\ndisplay(Audio(x, rate=SR)); display(Audio(griffin_lim(mag, 0, length=len(x))[0], rate=SR)); display(Audio(griffin_lim(mag, 100, length=len(x))[0], rate=SR))"),
 ("md", "## 4. Voice activity detection and the hold time\n\nA made-up recording: noise, the vowel “ee” for 0.5 s, a 0.3 s pause, “oo” for 0.4 s, noise."),
 ("code", CORE[CORE.index("def frame_energy_db("):].strip() + "\nrng = np.random.default_rng(0)\nnoise = lambda s: 0.003 * rng.standard_normal(int(s * SR))\nsig = np.concatenate([noise(.5), 0.3 * vowel(VOWELS[\"i (see)\"], secs=.5) + noise(.5), noise(.3), 0.3 * vowel(VOWELS[\"u (boot)\"], secs=.4) + noise(.4), noise(.6)])\ntruth = np.r_[np.zeros(50), np.ones(50), np.zeros(30), np.ones(40), np.zeros(60)].astype(bool)\ne, _ = vad(sig)\nprint(f\"median energy: noise {np.median(e[~truth]):.1f} dB | speech {np.median(e[truth]):.1f} dB\")\nfig, ax = plt.subplots(figsize=(9, 2.4)); ax.plot(np.arange(len(e)) * 10, e, lw=1)\nfor hold in (1, 20, 50):\n    _, on = vad(sig, hang_frames=hold)\n    starts = np.where(np.diff(np.r_[0, on.astype(int)]) == 1)[0]; ends = np.where(np.diff(np.r_[on.astype(int), 0]) == -1)[0] + 1\n    print(f\"hold {hold * 10:>3} ms: speech pieces {[(int(a) * 10, int(b) * 10) for a, b in zip(starts, ends)]} ms\")\nax.axhline(-35, color=\"tab:red\", ls=\"--\"); ax.set_xlabel(\"ms\"); ax.set_ylabel(\"dB\"); plt.show()"),
 ("md", "## 5. Edge corner: the loop’s time budget\n\nThe lesson’s numbers come from the course machine. These are yours; in the browser lab expect them to be slower, and its clock counts in steps of about 0.1 ms, so very short times show as 100 or 200 µs. The spoken-digit model’s time is in Lesson 29."),
 ("code", "import time, platform\ndef median_time(f, n):\n    for _ in range(2): f()\n    t = []\n    for _ in range(n):\n        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)\n    return float(np.median(t))\nprint(\"machine:\", platform.machine(), \"| NumPy\", np.__version__)\none = noise(1.0); x1 = vowel(VOWELS[\"a (father)\"], secs=1.0); mag1 = np.abs(stft(x1))\nprint(f\"per second of audio: voice detection {median_time(lambda: vad(one), 50) * 1e3:.3f} ms | formant synthesis {median_time(lambda: vowel(VOWELS['a (father)'], secs=1.0), 10) * 1e3:.1f} ms\")\nprint(f\"Griffin-Lim: 10 rounds {median_time(lambda: griffin_lim(mag1, 10, length=len(x1)), 3) * 1e3:.0f} ms | 100 rounds {median_time(lambda: griffin_lim(mag1, 100, length=len(x1)), 3) * 1e3:.0f} ms\")"),
 ("md", "## 6. Taking turns, or listening while speaking\n\nA full-duplex model can start or stop only at a chunk boundary. This works out, by simulation, how long it waits after you stop and how long it talks over you when you cut in, for three chunk lengths, against our turn-taking loop. Nothing here is timed; it is arithmetic on random times."),
 ("code", "import json\nimport numpy as np\n" + DUREF.split('import numpy as np\n', 1)[1].split('if __name__', 1)[0].strip()),
 ("md", "## Try changing this\n\n- Add a fourth formant at 3,300 Hz to every vowel. Can you hear the difference?\n- Raise the noise in section 4 until −35 dB no longer works. What threshold would you choose, and how would you pick it automatically?\n- Start Griffin-Lim from zero phase instead of random. Does it converge faster?"),
]

F = "../lessons/30-text-to-speech/"
TERMS = [
 dict(id="text-to-speech", name="Text-to-speech", also="TTS, speech synthesis", defn="Turning written text into spoken audio: normalise the text, convert words to phonemes, predict a spectrogram with an acoustic model, and make the wave with a vocoder.",
      phys="“Turn left in 200 m” becomes “turn left in two hundred metres”, then T ER N · L EH F T …, then sound.", first=(F + "#pipeline", "Lesson 30 · 1 From text to sound"), rel=["phoneme", "vocoder", "mel-spectrogram"]),
 dict(id="phoneme", name="Phoneme", also="speech sound, ARPAbet, IPA", defn="One of the distinct sound units of a language. Spelling and sound differ, so TTS converts words to phonemes before predicting sound.",
      phys="“turn” is four letters but three phonemes: T ER N.", first=(F + "#pipeline", "Lesson 30 · 1 From text to sound"), rel=["text-to-speech"]),
 dict(id="formant", name="Formant", also="vocal-tract resonance, F1, F2", defn="A resonance of the throat and mouth that makes harmonics near it louder. The first two formants largely decide which vowel is heard; moving the tongue and lips moves them.",
      phys="“father” has formants near 730 and 1,090 Hz; “see” near 270 and 2,290 Hz.", first=(F + "#source", "Lesson 30 · 2 How voices work"), rel=["spectrogram", "text-to-speech"]),
 dict(id="vocoder", name="Vocoder", also="neural vocoder, Griffin-Lim, HiFi-GAN", defn="The step that turns a spectrogram back into an audio wave. A spectrogram keeps strengths but not phases, so the vocoder must rebuild them, by repeated estimation (Griffin-Lim) or with a trained network.",
      phys="Griffin-Lim cut the spectral error from 0.60 to 0.10 in 100 rounds, at 0.16 to 0.28 s per second of audio on the course machine.", first=(F + "#vocoder", "Lesson 30 · 4 Picture to wave"), rel=["spectrogram", "text-to-speech"]),
 dict(id="voice-activity-detection", name="Voice activity detection", also="VAD, endpointing", defn="Deciding, frame by frame, whether someone is speaking, and when they have finished. A hold time keeps short pauses from ending a turn, at the cost of waiting.",
      phys="With a 500 ms hold, two words separated by a 300 ms pause became one utterance, decided 490 ms after the end.", first=(F + "#loop", "Lesson 30 · 5 The voice loop"), rel=["keyword-spotting", "full-duplex"]),
 dict(id="full-duplex", name="Full duplex", also="half duplex, barge-in, full-duplex omni model", defn="Both sides can talk and hear at the same time, as on a phone call; half duplex takes turns, as on a walkie-talkie. A full-duplex voice model listens in every short chunk of time, even while it speaks, so it can be interrupted.",
      phys="With 1.0 s chunks a full-duplex model reacts 0.5 s after you stop on average; our turn-taking loop talked over an interruption for about 1 s on average.", first=(F + "#duplex", "Lesson 30 · 6 Full duplex"), rel=["voice-activity-detection", "mixture-of-experts"]),
]

from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(os.path.dirname(os.path.abspath(__file__)), "l30_yt.py"))
