# Video script: LUNG/HX project video (9:33)

The video is rendered and silent: `LUNG-HX-presentation.mp4` (1920×1080, 60 fps). You record the voice-over by
reading the lines below while it plays. Each block starts at the time shown. Every on-screen action happens at that
time, so reading at a calm pace (about 140 words a minute) keeps you in sync. The narration is about 1,100 words
(roughly 7:50 of speech); the rest is breathing room while things animate. The matching subtitle file
`LUNG-HX-presentation.srt` holds the same lines with the same timings: open it in your player to use it as a
teleprompter.

Every number was checked against `docs/model_card.md`, `docs/methodology.md` and the demo itself (same frozen
model, synthetic files from `examples/demo/`).

| Part | Time | On screen |
| --- | --- | --- |
| A. Idea | 0:00–1:30 | opening animation, slides 1–3 |
| B. Pipeline and workflow | 1:30–3:50 | slides 4–6 |
| C. Code and implementation | 3:50–5:05 | slides 7–8 |
| D. Dashboard demo | 5:05–9:03 | slide 9, then the recorded dashboard |
| E. Wrap-up | 9:02–9:33 | slide 10 |

---

## A. The idea · 0:00–1:30

**0:00 · Opening animation (no voice for the first 3 seconds).** A terminal types out the facts: 5 NHIS files,
139,527 adults, 570 lung-cancer histories, the frozen model. 245 pixels appear with one pink pixel ("1 adult in
~245"). At 0:05 they burst apart, the 3D lung forms, and the title builds itself as pixel blocks.

> **0:03** Five years of a national health survey. 139,527 adults. And 570 of them say a doctor once told them they
> had lung cancer.

**0:09 · Title slide.** The cursor rotates the lung and clicks the tumour to send a pulse.

> **0:10** Hi, we are *[your names]*, and this is our data science project: a lung-cancer history model built on the
> US National Health Interview Survey. Our question: can everyday survey answers identify adults who report
> having had lung cancer, and honestly, how well?

**0:25 · Slide 2, "The question".**

> **0:26** Our data: 139,527 adults interviewed between 2019 and 2023. Five hundred and seventy said a doctor had
> ever told them they had lung cancer. That is 0.41 percent, one adult in about 245: that pink square. Our target
> is exactly that, a self-reported lifetime history. And this rarity is the whole challenge: a model that always
> says "no" is 99.6 percent accurate and finds nobody. So we never use accuracy. We use average precision, recall
> and calibration.

**1:00 · Slide 3, "What we built".**

> **1:01** We built three things. A research pipeline that takes raw survey files to one frozen, verified model. An
> inference service in FastAPI that loads that exact model, packaged with Docker. And a dashboard on top of it.
> To be clear about what this is not: not a diagnosis, not screening, not early detection, and not a prediction of
> future risk.

---

## B. Pipeline and workflow · 1:30–3:50

**1:30 · Slide 4, "The pipeline".** Stage 01 lights up, then one stage at each time below.

> **1:31** Here is the pipeline: one command per stage. First, we download the five public NHIS files.
>
> **1:37** *(stage 02)* build-cohort keeps one row per adult. It removes 10,401 re-interview rows and checks the
> exact counts, so nothing can change silently.
>
> **1:45** *(stage 03)* Then the split: 111,565 adults for training, and 27,962 held out and locked away.
>
> **1:51** *(stage 04)* On the training rows only, we run nested cross-validation: five folds, repeated five
> times, grouped so the same person is never on both sides. Inside, we choose the regularisation by log-loss and
> pick the threshold that finds 60 percent of cases.
>
> **2:04** *(stage 05)* Then we refit once on all training rows and freeze the model, with a manifest and a SHA-256
> hash.
>
> **2:12** *(stage 06, pink)* The test set is evaluated exactly once: a lock file refuses a second run.
>
> **2:19** *(stage 07)* And that same file is what the API and the dashboard serve.

**2:30 · Slide 5, "The model".**

> **2:31** The model uses 11 inputs a person can actually answer: age, sex, race and ethnicity, education, income,
> whether they ever smoked, e-cigarettes, and four health conditions. Missing answers stay explicit as "Unknown".
> It is one scikit-learn pipeline: derive ever-smoking, fill in a missing age, one-hot encode, standardise, then an
> L2 logistic regression. We chose it in advance because it is well calibrated and readable. XGBoost was not
> better, 13 class-imbalance strategies did not improve average precision, and we left out COPD, self-rated health
> and BMI because they can follow a diagnosis.

**3:10 · Slide 6, "Results, held-out test set".**

> **3:11** On the held-out test set, average precision is 0.025. That sounds tiny, but chance is 0.004, so it is
> about six times better than chance, and cross-validation had predicted 0.024. ROC-AUC is 0.867 and the
> calibration slope is 1.05, close to ideal. At our threshold the model finds 62 percent of cases while flagging
> 12.4 percent of adults; a simple age-and-smoking rule flags 21.8 percent. But precision is about 2 percent: 98 of
> every 100 flagged adults are not cases. It is modest, and we say so.

---

## C. Code and implementation · 3:50–5:05

**3:50 · Slide 7, "How the code is organised".**

> **3:51** All the methodology lives in one Python package: config holds every fixed setting, data builds the cohort
> and guards the test set, model defines the single pipeline, and cv, final and metrics run the experiments.
> FastAPI sits on top in api/main.py, and the dashboard is plain JavaScript with three.js. A request goes from the
> browser, through FastAPI, into predict.py, and down to the frozen model. Dependencies are locked, and 140
> automated tests cover it.

**4:25 · Slide 8, "The path of one prediction".**

> **4:26** This is the path of one prediction. Before the model loads, we hash the file and compare it with the
> manifest. If one byte differs, it refuses to load, and it also checks that the library versions match training.
> Then predict.py validates every field, runs the pipeline, compares the score with the frozen threshold, and
> always returns the disclaimer. The command line, the API and the dashboard all use this one path. Around it: the
> test-set lock, safe loading, uploads read only in memory, and a governed process for any new model.

---

## D. Dashboard demo · 5:05–9:03

**5:05 · Slide 9, "Dashboard / demo".**

> **5:05** Now let's see the dashboard in action.

**5:10 · Demo 01, Dashboard** (a caption at the bottom left names each part). The cursor rotates and pulses the lung,
then the page scrolls to the numbers and the tools, and a tool card tilts under the cursor.

> **5:11** This is the dashboard. The lung is only an illustration: you can rotate it and pulse it. Below are the
> headline numbers, 139,527 adults and 570 cases, and how much signal there is: at the frozen threshold, about one
> in 50 flagged adults is a case. And here are the tools.

**5:35 · Demo 02, Performance.** The page scrolls through the results, then the threshold slider is dragged left
and right.

> **5:36** On the Performance page, every figure is tagged with its source. Moving the threshold, recall falls as
> precision rises, but precision stays around 2 or 3 percent wherever recall is still useful. That is the honest
> trade-off.

**6:00 · Demo 03, Score answers.** The pre-filled example (62-year-old woman, former smoker) is scored.

> **6:03** Here we score one set of answers: 0.74 percent, 1.8 times the average, below the threshold. The bars show
> how each answer moved the score. That is the model's arithmetic, not a cause.
>
> **6:12** *(smoking set to Never)* The same person as a never-smoker: 0.16 percent.
>
> **6:21** *(Current smoker, age 74; the bar turns pink)* A 74-year-old current smoker: 1.5 percent, now above the
> threshold. Age and smoking carry most of the signal.

**6:45 · Demo 04, Read a document.** `person_document.docx` is uploaded and extracted.

> **6:49** Now a document. The server reads it in memory and suggests values: eight are explicit, two are inferred
> and need checking, and the income is ambiguous, so it is left empty. COPD and pack-years were found but are not
> used, and it says why.
>
> **7:07** *(income set to Middle; the score button is still grey; "reviewed" is ticked)* Nothing is scored until a
> person reviews every field. Once the income is filled in and confirmed, it scores: 0.99 percent.

**7:30 · Demo 05, Score a dataset.** `batch_unlabelled.csv` is validated and scored.

> **7:34** A whole dataset: 300 rows. 297 are usable, and the 3 excluded rows are listed with the reason, never
> dropped silently. The ID column is ignored and never returned. 297 rows are scored, 30 above the threshold. Here
> is the distribution, and the scores can be downloaded.

**8:05 · Demo 06, Governance.** Contribute `training_labelled.csv`, then Admin.

> **8:07** Labelled data can be contributed, but submitting changes nothing: it is stored as pending.
>
> **8:18** *(Admin: token, approve)* An administrator approves it into a fixed snapshot and trains a separate
> candidate model. *(training is sped up)*
>
> **8:30** *(experiment report)* The candidate scores higher on its own synthetic data, 0.092 against 0.058, but the
> interval of the difference includes zero, and it says nothing about NHIS adults. This demonstrates governance,
> not a better model.
>
> **8:44** *(approve, deploy; the model label at the top right changes; then roll back)* Every step is explicit:
> approve, deploy, and one click back to the frozen model.

---

## E. Wrap-up · 9:02–9:33

**9:02 · Slide 10, "What we take away".**

> **9:04** To sum up: age and smoking carry most of the signal, and a careful model is modest but honest. What makes
> it trustworthy is the engineering: one frozen, hashed model, a test set used once, and 140 tests. The limits: the
> survey answers come after diagnosis, the model is miscalibrated under 50, and validation is internal only. Our
> next step is a one-time temporal validation on NHIS 2024 and 2025; the protocol is already written.
>
> **9:29** Thank you.

---

## Recording and adding the voice

1. Play the video with the `.srt` subtitles on (VLC: Subtitle → Add subtitle file) and read along. Record with any
   voice recorder (Audacity, Windows Voice Recorder) into one file, ideally in one take per part.
2. Line the voice up with the video in any editor (CapCut, Clipchamp, DaVinci Resolve, Premiere), or with ffmpeg
   if the recording already starts at 0:00:

   ```powershell
   ffmpeg -i LUNG-HX-presentation.mp4 -i voice.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest LUNG-HX-final.mp4
   ```

3. Optional: a quiet background track at about −25 dB under the voice.

## Words to avoid on camera

Do not say "predicts lung cancer", "early detection works", "95% accurate", "the candidate is better", "the model is
fair", "clinically validated" or "production ready". The target is a **self-reported lifetime history** in a survey;
say exactly that.
