# PRISM — A Cost-Aware Framework for Synthetic Data Detection

**Samsung PRISM Project 26TS08**

This repository holds one track of a larger four-part project: detecting whether text, images,
audio, or video are real (human/camera-made) or synthetic (AI-generated), in a way that stays
cheap enough to run at scale. **Only the text track is built.** Image, audio, and video are
architected for — the API and dashboards already have a place for them — but no model, no
training code, and no data exist for those three yet. This document says so explicitly
wherever relevant instead of glossing over it.

Everything below is a description of what the code in this repository actually does today,
verified against the source directly. Where something is planned but not built, it is labeled
as future work, not described as if it already exists.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Goals](#project-goals)
3. [System Architecture](#system-architecture)
4. [Why This Architecture?](#why-this-architecture)
5. [Text Detection Module](#text-detection-module)
6. [Image Module](#image-module)
7. [Audio Module](#audio-module)
8. [Video Module](#video-module)
9. [Cost-Aware Framework](#cost-aware-framework)
10. [Model Selection](#model-selection)
11. [Datasets](#datasets)
12. [Technology Stack](#technology-stack)
13. [Folder Structure](#folder-structure)
14. [API Documentation](#api-documentation)
15. [Model Pipeline](#model-pipeline)
16. [Error Handling](#error-handling)
17. [Security](#security)
18. [Performance](#performance)
19. [Limitations](#limitations)
20. [Future Work](#future-work)
21. [Installation](#installation)
22. [Running the Project](#running-the-project)
23. [Contributing](#contributing)
24. [License](#license)

---

## Project Overview

### The problem

Generative AI can now produce text, images, audio, and video that are hard to tell apart from
the real thing. That's a problem anywhere data quality matters: a research dataset that's
secretly full of AI-written survey answers, a photo evidence pipeline that can't tell a real
photo from a diffusion-model output, a hiring platform full of AI-generated essays. Once
synthetic content mixes into a pipeline without being flagged, everything built on top of that
data — statistics, models, decisions — inherits the contamination.

### Why this matters enough to build a whole framework around it

Two things make this harder than "just train a classifier":

1. **The generators keep improving.** A detector tuned to catch today's ChatGPT will not
   automatically catch tomorrow's model. A framework built around one clever trick (one
   metric, one fingerprint) goes stale fast. This repository's [Limitations](#limitations)
   section is honest about the fact that its own text detector has this exact risk.
2. **Detection has to be affordable to actually get used.** A detector that needs a GPU
   cluster to check a single document will not get deployed at the scale a real data
   pipeline needs. This is why "cost-aware" is in the project's title, not a footnote — see
   the dedicated [Cost-Aware Framework](#cost-aware-framework) section.

### What this repository contributes

A working, explainable text-synthetic-data detector, built as three independent, mostly-cheap
signals combined into one score, plus a demo web application that a Samsung mentor (or anyone
else) can open in a browser to test the detector, see per-signal reasoning instead of a bare
score, see the real measured cost of running it, and see exactly which parts of the four-modality
vision are done versus still pending.

---

## Project Goals

[PROJECT_BRIEF.md](PROJECT_BRIEF.md) lays out the goals for the whole 26TS08 project. Here is
what it asks for, in plain English, and how this repository does or doesn't meet each one.

| Goal (from the brief) | What it means | Status here |
|---|---|---|
| Detect real vs. AI-generated data across image, audio, text, video | One detector per modality, each giving a synthetic-probability score | **Text only.** Image/audio/video are placeholders — see their sections below. |
| Data upload → metadata extraction → modality splitting → parallel detectors → fusion → dashboard | A pipeline architecture where each modality's detector runs independently and a fusion layer combines them | The upload → route-by-file-type → detector step exists for text (and stubs for the other three). **The fusion/weighted-aggregation layer across modalities does not exist** — there's only one modality with a real score to fuse. |
| Accuracy/F1 > 92%, false-positive rate < 5% | Concrete success thresholds | The text model's last recorded run hit 95.3% accuracy, 92.8% F1, and a 3.2% false-positive rate (`artifacts/enhanced/metrics.json`) — meets the bar *on its own held-out test set*, which is not the same as meeting it on new, unseen models or domains (see [Limitations](#limitations)). |
| Latency < 5 seconds per sample | Fast enough for real use | The cheap signal path (stylometry + linguistic rules) runs in roughly 10 ms; the full three-signal path (adding the perplexity model) takes roughly 300 ms. Both are comfortably under the 5-second target — see [Cost-Aware Framework](#cost-aware-framework) for how this was actually measured, not estimated. |
| Explainability score > 85% | Users should understand *why* a verdict was given | There's no numeric "explainability score" implemented (the brief doesn't define how to compute one), but every verdict does come with a written explanation, a per-signal breakdown, flagged phrases, and sentence-level highlighting — see [Text Detection Module](#text-detection-module). |
| Stretch: 1 paper or patent | Research output | Not attempted in this repository; this documentation identifies where the more original ideas are (the cost-aware routing concept, mainly) in [Future Work](#future-work). |
| Use HC3 as the first dataset | Practical, already-available starting dataset | Done — see [Datasets](#datasets). |

---

## System Architecture

### High-level view

```mermaid
flowchart TB
    subgraph Browser
        UI[Static HTML/CSS/JS pages]
    end

    subgraph FastAPI["FastAPI app (website/backend/app.py)"]
        Routes["Page routes<br/>(serve HTML files)"]
        API["/api/* JSON endpoints"]
    end

    subgraph ModelLayer["Model layer (src/prism_text_detector)"]
        Ensemble["PrismEnsemble<br/>(3 signals + combiner)"]
        Stylo["Stylometric model<br/>(sklearn Pipeline, model.pkl)"]
        Perp["Perplexity analyzer<br/>(DistilGPT-2, optional)"]
        Ling["Linguistic pattern rules"]
    end

    subgraph Storage
        Artifacts["artifacts/*/model.pkl<br/>+ ensemble_meta.json"]
        Feedback["artifacts/feedback/reviewed.jsonl"]
    end

    UI <--> Routes
    UI <--> API
    API --> Ensemble
    Ensemble --> Stylo
    Ensemble --> Perp
    Ensemble --> Ling
    Stylo -.loaded from.-> Artifacts
    API -->|POST /api/feedback| Feedback
    Feedback -.reusable as training data.-> Artifacts
```

There is no separate microservice per modality, no message queue, and no database. It's a
single FastAPI process that serves both the web pages and the JSON API, and loads one trained
model into memory when it starts. This is a deliberate choice for a project at this stage — see
[Why This Architecture?](#why-this-architecture).

### Text inference flow (what happens when you click "Analyze")

```mermaid
sequenceDiagram
    participant U as User (browser)
    participant A as FastAPI /api/analyze
    participant E as PrismEnsemble.analyze()
    participant S1 as Stylometric signal
    participant S2 as Perplexity signal
    participant S3 as Linguistic signal
    participant C as Combiner

    U->>A: POST { text }
    A->>E: analyze(text)
    E->>S1: predict_proba(text)
    E->>S2: DistilGPT-2 forward pass (if available)
    E->>S3: rule-based phrase/pattern scan
    S1-->>E: score (0-1)
    S2-->>E: score (0-1) or "unavailable"
    S3-->>E: score (0-1)
    E->>C: combine 3 scores
    C-->>E: synthetic_probability
    E->>E: build explanation, sentence highlights, verdict, confidence
    E-->>A: full result dict
    A-->>U: JSON response
    U->>U: render verdict, gauge, signal bars, radar chart, sentence highlights
    U->>A: POST /api/feedback (optional human confirmation/correction)
```

### Training flow

```mermaid
flowchart LR
    Data["HC3 file(s)<br/>(--data flag)"] --> Load["load_hc3()<br/>parse + normalize"]
    Load --> Sample["balanced_sample()<br/>(optional)"]
    Sample --> Split["Grouped split<br/>by source question<br/>(prevents leakage)"]
    Split --> Train["Fit model<br/>(baseline or enhanced pipeline)"]
    Train --> Threshold["Tune decision threshold<br/>on validation set<br/>(target false-positive rate)"]
    Threshold --> Combiner["Fit ensemble combiner<br/>on validation signals<br/>(enhanced mode only)"]
    Combiner --> Eval["Evaluate on held-out test set"]
    Eval --> Save["Save model.pkl,<br/>metrics.json,<br/>ensemble_meta.json"]
```

### Folder-level architecture

```
src/prism_text_detector/   The actual detector: features, models, training, CLI
website/backend/           FastAPI app, model loading, cost measurement, feedback storage
website/frontend/          Static HTML/CSS/JS pages served by the backend
artifacts/                 Trained model.pkl + metrics.json per training run
examples/                  A 4-question toy dataset for local testing
tests/                     pytest suite (53 tests)
```

---

## Why This Architecture?

This section explains the reasoning behind the major structural decisions, honestly, including
the downsides.

### One FastAPI process, not a microservice per modality

**Chosen:** a single backend process that will eventually host all four modality detectors as
Python functions called from one API layer, rather than four separate services behind a
gateway.

**Why:** at this project's current scale — one working modality, three empty ones — a
microservice architecture would add real operational cost (four deployments, four health
checks, network calls between services) for no present benefit. A monolith is simpler to run
locally, simpler to reason about, and simpler for a single-person track to maintain.

**Alternative considered and rejected:** separate FastAPI services per modality behind a
gateway/router. This is the more "correct" architecture *once each modality has its own team,
its own deployment cadence, and its own resource needs* (e.g. video detection needing a GPU
that text detection doesn't). Building that now would be premature — there's nothing to
separate yet.

**Trade-off being accepted:** if/when the image, audio, and video tracks land real models with
very different resource needs (e.g. a GPU-bound video model), the monolith will need to be
split up. That's flagged in [Future Work](#future-work), not treated as solved.

### A vanilla HTML/CSS/JS frontend, not React/Next.js/Vite

**Chosen:** static HTML pages with plain JavaScript, served directly by FastAPI's
`StaticFiles` mount — no build step, no bundler, no framework.

**Why:** FastAPI can serve these files with zero extra tooling, so there is one process to run,
one `pip install`, and no separate `npm install` / build / dev-server story. For a demo site
whose job is to show a working detector to a small number of reviewers, this removes an entire
category of setup friction.

**Alternative considered:** React + Next.js/Vite + TypeScript + Tailwind, which was explicitly
proposed at one point during this project's development. It was not adopted because the
resulting UI complexity (component architecture, state management, a build pipeline) buys
very little for a site with about seven pages and no complex client-side state, while making
the project harder for a new contributor to run locally.

**Trade-off being accepted:** the current frontend duplicates some markup across pages (the
navigation bar is repeated in every HTML file, for instance) and has no component reuse. That's
a real maintainability cost that would matter more if the site grew significantly larger.

### `scikit-learn` models, not a deep-learning classifier, for the main text signal

Covered in depth in [Model Selection](#model-selection) — the short version is that this is a
direct expression of the cost-aware objective: a small CPU-only classifier trains in seconds and
runs in milliseconds, while a fine-tuned transformer classifier (the more "standard" approach in
recent detection research) would need a GPU to train in reasonable time and cost meaningfully
more per request to serve.

### Ensemble of three signals, not one model

**Chosen:** combine three independently-computed signals (stylometric classifier, perplexity,
rule-based linguistic patterns) rather than relying on a single method.

**Why:** research on detector robustness (cited in depth in
[Text Detection Module](#text-detection-module)) consistently shows that single-signal
detectors are the easiest to defeat — an adversary only has to beat one thing. Requiring
several independent signals to agree raises the bar, and if one signal becomes obsolete (e.g.
future models stop using today's "moreover, in conclusion"-style AI phrasing), the system
degrades gracefully instead of breaking outright, because the other signals still contribute.

**Trade-off:** the perplexity signal is the expensive one (it runs a small language model),
so the ensemble is only as cheap as its cheapest *required* signal. This is exactly why the
cost dashboard reports a "cheap path" and "full ensemble" latency separately, and why a
future two-stage router (only run perplexity when the cheap signals are unsure) is flagged as
the natural next optimization.

### The ensemble's combining weights are learned, not hand-picked

Originally, the three signal scores were combined using constants someone had picked by hand
(`0.45 / 0.30 / 0.25`). This repository now fits those weights with a small logistic-regression
model trained on the validation set (see `fit_combiner()` in `ensemble.py`), which is a standard
technique called *stacked generalization* — a lightweight second model that learns how much to
trust each base signal, instead of a person guessing. The reasoning and a specific citation for
this choice is in [Text Detection Module](#text-detection-module).

### Pickle for model storage

**Chosen:** Python's built-in `pickle` module to save and load the trained scikit-learn
pipeline.

**Why:** it's the path of least resistance for serializing an arbitrary scikit-learn `Pipeline`
object (which contains several nested transformers) with zero extra dependencies.

**Downside, stated honestly:** pickle files are not safe to load from an untrusted source
(loading a pickle can execute arbitrary code), and they're not guaranteed to be portable across
different scikit-learn versions. This repository's model files are only ever loaded from its
own `artifacts/` folder, which limits the practical risk today, but it is a real weakness of
the approach — see [Security](#security) and [Future Work](#future-work).

---

## Text Detection Module

This is the one fully-implemented modality. It lives in `src/prism_text_detector/`.

### How it works, in plain English

Imagine three different reviewers reading the same piece of text and each giving their own
opinion on whether it was written by a person or a machine:

- **Reviewer 1** doesn't read for meaning at all — they just count things. How much does
  sentence length vary? How repetitive is the vocabulary? How "readable" is it by standard
  formulas? They've seen thousands of labeled examples before, so they've learned which
  patterns of these numbers tend to belong to human writing versus AI writing.
- **Reviewer 2** feeds the text into a small, generic language model and asks "how surprised
  are you by this text?" AI-generated text tends to be *less* surprising to another AI model
  than human writing is, because AI models tend to pick the statistically likely next word,
  while humans are comfortable with the "wrong" but not implausible word.
- **Reviewer 3** just looks for AI writing habits directly: does it say "in conclusion,"
  "moreover," "it is important to note"? Is it suspiciously well-organized with bullet points
  and numbered lists?

Their three opinions are combined into a single verdict, and the tool also explains *why* it
reached that verdict — not just a score.

### The pipeline, technically

```mermaid
flowchart TD
    Input["Raw text input"] --> WordCheck{"≥ 50 words?"}
    WordCheck -- No --> TooShort["Verdict: 'Text Too Short'<br/>(not enough signal to be reliable)"]
    WordCheck -- Yes --> Sig1["Signal 1: Stylometric model<br/>TF-IDF + LSA + 30 stats → classifier"]
    WordCheck -- Yes --> Sig2["Signal 2: Perplexity<br/>DistilGPT-2 forward pass"]
    WordCheck -- Yes --> Sig3["Signal 3: Linguistic patterns<br/>rule-based phrase/structure scan"]
    Sig1 --> Combine["Combine via learned<br/>logistic-regression meta-model<br/>(falls back to fixed weights<br/>if no combiner or signal mismatch)"]
    Sig2 --> Combine
    Sig3 --> Combine
    Combine --> Prob["synthetic_probability (0-1)"]
    Prob --> Verdict["Verdict + confidence<br/>(thresholds in explainability.py)"]
    Prob --> Explain["Natural-language explanation"]
    Prob --> Highlight["Sentence-level highlighting<br/>(leave-one-out contribution)"]
```

### Signal 1: Stylometric model — what and why

There are two versions of this signal, selected with `--mode`:

**`baseline` mode** (`features.py`): word-level TF-IDF (1-2 word sequences), character-level
TF-IDF (3-5 character sequences), and 14 simple statistics (average word length, punctuation
ratio, etc.), combined and fed into a **Logistic Regression** classifier.

*Why Logistic Regression:* it's the simplest classifier that gives a genuine probability output
(not just a label), trains on this small feature set in well under a second, and is completely
transparent about which features drove a decision — useful for a project whose brief explicitly
asks for explainability.

**`enhanced` mode** (used by the model the live web app actually loads): the same idea taken
further — 30 richer stylometric/readability features (burstiness, hapax legomena ratio, MATTR,
Yule's K, Flesch-Kincaid grade, Coleman-Liau index, and more — see the table below), plus two
semantic-summary blocks built by running TF-IDF through Truncated SVD (a standard dimensionality
reduction technique, sometimes called Latent Semantic Analysis) to get 128 word-level and 128
character-level "topic" dimensions. All 286 numbers together feed a **Histogram-based Gradient
Boosting Classifier**.

*Why gradient boosting over logistic regression here:* with 286 features including
non-obviously-linear relationships (e.g. how burstiness interacts with sentence length),
a tree-based ensemble can pick up interactions a linear model can't, at the cost of losing
some of the direct feature-weight interpretability logistic regression has. This is a real
trade-off, made deliberately for the richer feature set.

*Why HistGradientBoostingClassifier specifically, not XGBoost/LightGBM:* it ships inside
scikit-learn already (no extra dependency), and its histogram-based binning makes it fast
enough on CPU for this dataset size (tens of thousands of rows) without needing a specialized
gradient-boosting library.

| Feature (of 30) | What it measures | Why it's useful for this task |
|---|---|---|
| `burstiness_coefficient` | How much sentence length varies | Human writing tends to alternate short and long sentences more than AI writing does |
| `hapax_legomena_ratio` | Fraction of words used exactly once | A rough proxy for vocabulary richness/originality |
| `mattr_50` | Moving-average type-token ratio (vocabulary diversity in a 50-word sliding window) | More stable than a single global vocabulary-diversity number for texts of different lengths |
| `yules_k` | A classic lexical-diversity statistic from corpus linguistics | An independent, differently-computed diversity signal from MATTR |
| `flesch_kincaid_grade`, `coleman_liau_index`, `automated_readability_index` | Standard readability formulas | AI text often reads at a very consistent, "average" grade level; readability scores summarize that in one number |
| `discourse_marker_density` | How often words like "however," "furthermore" appear | Overlaps conceptually with the linguistic-pattern signal, but measured statistically rather than by exact phrase match |
| `compression_ratio` | How much a zip-style compressor shrinks the text | More repetitive/predictable text compresses more — a cheap proxy for "how surprising is this text," computed without running any model |

*(The full list of all 30 features is defined in `advanced_features.py`'s `FEATURE_NAMES`.)*

### Signal 2: Perplexity — what and why

This signal runs the text through **DistilGPT-2**, a distilled (smaller, faster) version of
OpenAI's GPT-2, and measures how "surprised" that model is by the text — technically, the
exponentiated average negative log-likelihood of the text under the model, computed with a
sliding window so long texts don't need to fit in one forward pass.

*Why DistilGPT-2 specifically:* it's small (about 82 million parameters), runs fast on CPU, is
free to download and run locally (no API cost, no rate limit, no internet dependency once
cached), and needs no fine-tuning — it's used purely as a "how predictable is this" measuring
instrument, not trained on this project's data at all. This is a direct cost-aware choice: a
larger, more accurate reference model (e.g. a full-size GPT-2 or something bigger) would give a
sharper signal but at meaningfully higher latency and memory cost for a project that has to run
this on CPU by default.

*Why this signal is optional:* `torch` and `transformers` are heavy dependencies. The whole
ensemble is written to detect their absence and just skip this signal, redistributing its
weight to the other two (see `FALLBACK_WEIGHTS` in `ensemble.py`) — so the system still works,
just with one less opinion, on a machine that doesn't want the extra install.

### Signal 3: Linguistic patterns — what and why

A fixed set of rules (`linguistic_patterns.py`) scanning for: AI-style transition phrases
("in conclusion," "moreover"), overconfident absolute language ("always," "definitely,"
"100%"), vague-source claims ("experts say," "studies show"), sensational language, hedging
phrases, heavily structured formatting (numbered/bulleted lists), and formulaic sentence
openings.

*Why include a rule-based signal at all, when the other two are statistical/learned:* it's the
cheapest signal by far (a handful of string searches, no model), and it catches a specific,
easy-to-explain category of AI "tells" that the other two signals don't directly target. It's
also the signal that's explicitly acknowledged as the *least* future-proof one — see
[Limitations](#limitations) — because it's tied to phrasing habits of today's models
specifically.

### Combining the three signals

The three scores are combined by a small **logistic regression meta-model**, fit on the
validation set during training (`fit_combiner()` in `ensemble.py`) — a technique sometimes
called *stacked generalization*: instead of guessing how much to trust each signal, a second,
very small model learns it from data. This directly mirrors a 2026 published approach to this
exact problem (a logistic-regression meta-classifier stacked over diverse detection signals) —
see Ansary et al., *"A Multirepresentation Stacked Ensemble for AI-Generated Text Detection,"*
International Journal of Intelligent Systems, 2026.

If no combiner is available for a given model (e.g. it was trained before this feature existed),
or the combiner expects a signal (perplexity) that isn't available right now, the system falls
back to a fixed weighted average instead of crashing or silently using a signal it was never
calibrated for.

**Important honesty note:** the two model artifacts currently checked into this repository
(`artifacts/enhanced/` and `artifacts/hc3_text_baseline/`) both predate this feature and still
use the old fixed weights, because retraining them requires the full HC3 dataset, which lives
outside this repository (see [Datasets](#datasets)). The *code* to learn the weights exists and
is tested; the *shipped models* haven't been retrained with it yet.

### Training

Run via `python -m prism_text_detector.train_baseline`. Key steps, and why each one exists:

- **Data loading** (`data_hc3.py`) reads HC3-format or already-normalized JSON/JSONL/CSV,
  strips very short answers (default: under 30 characters), and requires both a human (0) and
  synthetic (1) label to be present.
- **Grouped train/validation/test split**: rows are split so that the human and AI answer to
  the *same* question always end up on the same side of the split (`GroupShuffleSplit`, in
  `train_baseline.py`). *Why:* a plain random row split can put a question's human answer in
  training and its AI answer in testing (or vice versa), which leaks topic-specific vocabulary
  across the split and inflates test accuracy without the model actually learning anything
  general about writing style. This was a real bug found and fixed during this project's
  development, not a design that was always correct.
- **Threshold tuning** (`choose_threshold()`): rather than using a flat 0.5 cutoff, the code
  searches for the threshold that gets the best F1 score *while keeping the false-positive
  rate under a target* (e.g. 5%, matching the project brief's stated priority that a real
  document wrongly flagged as fake is the costly mistake to avoid).
- **Combiner fitting**: described above.
- **Evaluation**: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, false-positive
  and false-negative rates, training time, and per-sample latency — all written to
  `metrics.json`.

### Inference

Two ways to run a trained model:

- **CLI**: `python -m prism_text_detector.predict --ensemble --model-dir artifacts/enhanced --text "..."`
- **Web API**: `POST /api/analyze` (see [API Documentation](#api-documentation))

### Output and confidence

Every result includes: a verdict (`Likely AI-Generated`, `Possibly AI-Generated`,
`Likely Human`, `Uncertain — Needs Review`, or `Text Too Short`), a confidence level based on
how far the score is from the 50/50 midpoint, an authenticity score (0-100, the inverse of the
synthetic probability), a natural-language explanation built from all three signals, the raw
per-signal scores and labels, any linguistic flags found, and sentence-by-sentence AI-likelihood
highlighting.

### Human-in-the-loop feedback

Every result in the web UI includes a "Was this correct?" prompt. Confirmations and corrections
are sent to `POST /api/feedback` and appended to `artifacts/feedback/reviewed.jsonl` in the same
`{"text", "label"}` shape the training loader already understands — so accumulated feedback can
be pointed at directly with `--data` for a future retraining run. This is a deliberately manual
loop: a person decides when there's enough reviewed data to justify retraining. There is no
automatic retraining trigger.

**Why human-in-the-loop and not reinforcement learning from human feedback (RLHF):** RLHF is a
technique for aligning a *generative* model's outputs with human preference, using a reward
model and a policy-optimization step (e.g. PPO or DPO). This project's text detector is a
*discriminative* classifier — it labels input, it doesn't generate anything — so there is no
generation policy for RLHF to optimize. Applying RLHF here would not map onto any real problem
this system has. Simple human-in-the-loop feedback (confirm/correct, feed back into
supervised retraining) is the technique that actually fits a classifier.

### Limitations specific to text detection

See the project-wide [Limitations](#limitations) section — most of the substantive limitations
belong to this module, since it's the only one that exists.

---

## Image Module

**Status: not implemented.** There is no image model, no image feature extraction code, no
image training script, and no image dataset anywhere in this repository.

What *does* exist: `POST /api/upload` recognizes `.jpg`/`.jpeg`/`.png` files and returns a
structured "pending integration" response (verdict: `"Model Pending Integration"`), and
`GET /api/system-info` reports the image modality's status as `"pending"`. The frontend
renders this as a distinct "not yet integrated" panel rather than pretending to have analyzed
the image.

This is intentional: the placeholder exists so the *rest* of the system (upload flow, response
contract, dashboards) is ready for an image detector to be dropped in, without claiming image
detection capability that doesn't exist. See [guide.html](website/frontend/guide.html) (served
at `/guide` when the app is running) for the exact response shape a real image detector would
need to return to plug in.

---

## Audio Module

**Status: not implemented.** Same situation as the image module: `.mp3`/`.wav` uploads get the
same structured "pending integration" placeholder response, and `/api/system-info` reports
`"pending"` honestly.

---

## Video Module

**Status: not implemented.** Same situation again: `.mp4` uploads get the placeholder response,
reported as `"pending"`.

---

## Cost-Aware Framework

"Cost-aware" is not a slogan in this repository — every claim in this section is something that
was actually measured on the running system, via `GET /api/cost` (implemented in
`website/backend/cost_metrics.py`), not estimated or assumed.

### What costs exist here, and how each is handled

| Cost type | Where it shows up | What this project does about it |
|---|---|---|
| **GPU cost** | Training a deep classifier, or running a large language model for perplexity | **Avoided entirely.** Nothing in this pipeline requires a GPU. The stylometric classifier is a scikit-learn model (CPU-only by nature); the perplexity signal uses a small model (DistilGPT-2, ~82M parameters) that runs acceptably on CPU. `/api/cost` reports `"gpu_used": false` and explains why in `"gpu_note"`. |
| **CPU cost / inference latency** | Every `/api/analyze` call | Measured directly: the cheap signals (stylometric + linguistic) take roughly 10 ms combined; adding the perplexity signal brings the total to roughly 300 ms. Both numbers come from `measure_signal_latencies()` running a real benchmark sentence through the real loaded model at request time — not a guess. |
| **Memory** | Running the web server, holding the model and (optionally) DistilGPT-2 in memory | Reported live via `psutil` as the server process's resident memory. The bulk of it is the optional perplexity model (`torch`/`transformers`), not the sklearn classifier — the classifier's on-disk size is roughly 1 MB. |
| **Storage** | Saved model artifacts | Each `model.pkl` is on the order of 1 MB — small enough to check into version control without special handling (large-file storage, etc.), unlike a fine-tuned transformer checkpoint, which would typically be hundreds of megabytes. |
| **Training time** | Running `train_baseline.py` | Training the enhanced-mode model on tens of thousands of rows takes well under a minute on CPU (see `train_seconds` in `artifacts/enhanced/metrics.json` — about 55 seconds for ~55,000 training rows). |
| **API/external costs** | Calls to a paid LLM API | **None.** Every signal runs locally; there is no dependency on OpenAI, Anthropic, or any other paid API for detection itself. |
| **Deployment cost** | Running the web app | One process, one machine, no GPU requirement, no database, no message queue — the simplest possible deployment footprint for what it does. |
| **Maintenance cost** | Keeping the detector accurate over time | Addressed by the human-in-the-loop feedback loop (cheap to run, no automatic retraining infrastructure needed) rather than a more expensive continuous-training pipeline. |

### The "cheap path vs. full ensemble" distinction

The single most important cost-aware design fact in this repository: **two of the three
detection signals are ~30x cheaper than the third.** Stylometry and linguistic-pattern
matching together run in about 10 milliseconds; adding the perplexity signal (which requires a
full language-model forward pass) pushes that to roughly 300 milliseconds. This split is
surfaced explicitly on the `/cost` dashboard page specifically so that this trade-off is visible,
not hidden inside a single "it's fast" claim.

*Why this matters for the future:* the project brief mentions a "two-stage cost-aware router" —
run the cheap signals first, and only pay for the perplexity signal when the cheap signals
disagree or are unsure. **That router is not built yet** (every request currently runs all
available signals), but the architecture already separates the signals cleanly enough that
adding it would not require restructuring the ensemble — see [Future Work](#future-work).

### Cost-reducing decisions made throughout the project

- Using scikit-learn instead of a deep-learning framework for the primary classifier (no GPU,
  faster CPU training, smaller model file).
- Using a distilled, 82M-parameter language model for the perplexity signal instead of a full-size
  model.
- Making the perplexity signal optional at the dependency level (`torch`/`transformers` are an
  "extra," not a required dependency) so a deployment that doesn't want that cost can skip it
  entirely.
- Batching sentence-level explainability scoring into a single model call instead of one call
  per sentence (a real optimization made during this project — previously, a 30-sentence
  document triggered 31 separate model calls just to generate highlighting).
- Sub-sampling validation data (capped at 500 rows by default) when fitting the ensemble
  combiner, since the perplexity signal is the expensive part of that computation and a few
  hundred rows are enough to reliably fit three coefficients.

---

## Model Selection

| Component | Model chosen | Why chosen | Main alternative considered | Why the alternative wasn't used |
|---|---|---|---|---|
| Baseline stylometric classifier | Logistic Regression | Fast, transparent, gives calibrated probabilities, trivial to train on CPU | A small neural network | No accuracy benefit at this feature-set size to justify losing interpretability and adding training complexity |
| Enhanced stylometric classifier | HistGradientBoostingClassifier (scikit-learn) | Captures feature interactions a linear model can't; ships in scikit-learn already; fast on CPU via histogram binning | XGBoost / LightGBM | Would add an extra dependency for a marginal speed/accuracy gain at this dataset size; scikit-learn's implementation is fast enough |
| | | | A fine-tuned transformer (e.g. RoBERTa) classifier | This is the most common approach in published detection research and would likely score higher, but needs a GPU to fine-tune in reasonable time, produces a much larger model file, and costs meaningfully more per inference — directly against the cost-aware objective. Flagged as a possible future addition specifically for use cases where the extra cost is justified. |
| Perplexity reference model | DistilGPT-2 | Free, small (~82M params), fast enough on CPU, needs no fine-tuning | GPT-2 (full size) or a larger open model | Would give a somewhat sharper perplexity signal, but at higher memory and latency cost for a signal that's already the ensemble's most expensive part |
| | | | A paid API (e.g. an OpenAI model) for perplexity | Would introduce per-request monetary cost, an internet dependency, and rate limits — unacceptable for a "runs locally, no API cost" design goal |
| Ensemble combiner | Logistic Regression (scikit-learn) | Tiny, fast to fit even on a few hundred rows, gives an interpretable weight per signal | A larger stacking model (e.g. a small neural network or gradient-boosted meta-model) | Three input features is far too few to benefit from a more complex meta-model; logistic regression is the textbook-correct choice at this scale |
| Linguistic pattern detector | Hand-written rule set | Zero training cost, instantly explainable, catches a specific known failure mode of AI writing | A trained text classifier for "AI-style phrasing" | Would duplicate what the stylometric signal is already doing with learned features, at higher cost, for a category of signal that's meant to be the cheap, obviously-explainable one |

**Expected behavior and scalability:** the two scikit-learn classifiers scale roughly linearly
with dataset size for training and are essentially constant-time per request at inference (a
few milliseconds regardless of how much training data was used). The perplexity signal's cost
per request is driven by text length, not training data size, since it does no training at all.
None of the three signals require re-architecting to handle a larger dataset — the main
constraint on scaling up training data is wall-clock time for the TF-IDF/SVD fitting step, which
is still on the order of a minute for tens of thousands of rows.

---

## Datasets

### HC3 (Human ChatGPT Comparison Corpus) — the only dataset used

**What it is:** a public dataset of questions answered by both real human experts and ChatGPT
(the 2023, GPT-3.5-era version), spanning domains like open-domain Q&A, finance, medicine, law,
and Reddit-style questions. Introduced in Guo et al., *"How Close is ChatGPT to Human Experts?
Comparison Corpus, Evaluation, and Detection,"* 2023.

**Why it was selected:** it's the dataset the project brief explicitly names, it's freely
available, and it's already structured as matched human/AI pairs to the same question — exactly
the shape this project's training pipeline expects.

**Strengths:** large (the model in `artifacts/enhanced/` was trained on 79,291 rows), diverse
in topic domain, a recognized standard benchmark for this exact human-vs-ChatGPT comparison
task.

**Weaknesses, stated plainly:**
- **Single AI source.** Every synthetic example in this dataset came from one model
  (ChatGPT-3.5, 2023). The trained detector has never seen output from GPT-4/5-class models,
  Claude, Gemini, Llama, or any open-source model — its accuracy against those is unverified.
- **English only.** No multilingual coverage.
- **No adversarial examples.** No paraphrased or "humanized" AI text is included, so the
  detector's robustness to paraphrase attacks (a well-documented weakness of detectors in
  general — see the citations in [Limitations](#limitations)) has not been tested at all.
- **A single snapshot in time.** As models evolve, this dataset does not update itself.

**The dataset itself is not included in this repository.** Training scripts expect it to be
provided via `--data <path>`; the actual HC3 files were used from a Google Drive-mounted Colab
environment during development (per `PROJECT_BRIEF.md`), not committed here.

### `examples/tiny_hc3.jsonl` — a toy fixture, not a real dataset

A 4-question file in the same format as HC3, used purely for local testing (fast pipeline
smoke-tests, unit tests for the data loader) — not meant to produce a usable model.

### Human feedback log (`artifacts/feedback/reviewed.jsonl`)

Not a pre-built dataset — it's generated over time as reviewers use the "Was this correct?"
widget in the web app. Stored in the same shape as HC3 data so it can be used as additional
`--data` input for a future training run. Empty until someone actually submits feedback through
the running app.

### Datasets that would be needed for future work

A second (and third) AI-generator source for cross-model evaluation, a multilingual corpus, and
a set of adversarially paraphrased examples (e.g. built the way Krishna et al.'s DIPPER paper
constructs them) to actually measure — rather than assume — how well this detector resists
paraphrase attacks.

---

## Technology Stack

| Technology | What it is (plain English) | Why used here | Alternative | Why not chosen |
|---|---|---|---|---|
| **Python** | The programming language everything is written in | Dominant language for data science/ML tooling; every library below is Python-native | — | — |
| **FastAPI** | A Python web framework for building APIs | Async support, automatic request validation via Pydantic, and it auto-generates interactive API documentation (visible at `/docs` when the server runs) with no extra work | Flask, Django | Flask has no built-in request validation or auto-docs; Django is a much heavier framework built around features (ORM, admin panel) this project doesn't need |
| **scikit-learn** | A general-purpose machine learning library | Provides TF-IDF vectorization, Truncated SVD, Logistic Regression, and Gradient Boosting all in one dependency, all CPU-native | PyTorch/TensorFlow for the classifiers | Would require GPU-oriented tooling and much more code for models that don't need a neural network at all |
| **pandas** | Tabular data handling | Used throughout `data_hc3.py` and `train_baseline.py` for loading, filtering, splitting, and saving tabular data | — | Standard choice, no real alternative considered |
| **NumPy** | Numerical array computation | Underlies scikit-learn and is used directly for things like the sliding-window feature calculations | — | — |
| **textstat** | Readability-formula library | Declared as a dependency, though the current readability metrics (Flesch-Kincaid, Coleman-Liau, ARI) are actually computed manually in `advanced_features.py` rather than via this library | — | *(Note: this is a real inconsistency worth being aware of — the dependency is declared but the code doesn't import it. Not fixed as part of documentation-only work.)* |
| **PyTorch + Transformers (Hugging Face)** | Deep learning framework + pretrained model library | Used only to load and run DistilGPT-2 for the perplexity signal; kept as an *optional* dependency specifically so the rest of the system works without it | A hosted LLM API | Would add per-request monetary cost and an internet dependency; against the local-first, cost-aware design |
| **SciPy** | Scientific computing library | Used for statistical functions (skewness, kurtosis) in the perplexity signal's surprisal statistics | — | — |
| **psutil** | System/process monitoring | Used to report real server memory usage on the `/cost` dashboard | — | — |
| **python-docx / PyPDF2** | Document text extraction | Let `/api/upload` pull text out of `.docx` and `.pdf` files before analyzing it | `pypdf` (PyPDF2's actively maintained successor) | PyPDF2 was already in use; noted as a future migration since PyPDF2 is deprecated upstream |
| **pytest** | Testing framework | Standard Python testing tool; used for all 53 tests in this repository | `unittest` (standard library) | pytest's fixtures and simpler assertion syntax reduce test boilerplate |
| **Vanilla HTML/CSS/JavaScript** | The frontend | See the architecture discussion above — no build step, no framework | React/Next.js/Vite/TypeScript/Tailwind | Considered and explicitly rejected for this project's current size — see [Why This Architecture?](#why-this-architecture) |
| **Chart.js** (loaded via CDN, `analyzer.html` only) | JavaScript charting library | Renders the feature-comparison radar chart on the analyzer page | — | Lightweight, no build step needed since it's loaded from a CDN `<script>` tag |
| **Font Awesome** (loaded via CDN, `index.html` only) | Icon font library | Icons on the homepage | — | *(Note: `analyzer.html` and `batch.html` use Font Awesome icon classes but do not load the Font Awesome script themselves — icons on those two pages will not render. This is a real, currently-unfixed bug, documented here rather than silently left out.)* |

---

## Folder Structure

```
PRISM/
├── PROJECT_BRIEF.md              # The Samsung 26TS08 research brief this project is scoped against
├── README.md                     # This file
├── pyproject.toml                # Python package definition + optional dependency groups
├── requirements.txt              # Minimal core dependencies (no web, no perplexity)
├── src/
│   └── prism_text_detector/      # The actual detector package
│       ├── data_hc3.py           #   Loads and normalizes HC3-format data
│       ├── features.py           #   Baseline-mode TF-IDF + 14-stat feature pipeline
│       ├── advanced_features.py  #   Enhanced-mode 30-feature extractor
│       ├── text_utils.py         #   Shared word/sentence/paragraph regexes (used by both feature modules)
│       ├── linguistic_patterns.py#   Rule-based AI-phrasing detector
│       ├── perplexity.py         #   DistilGPT-2-based perplexity signal (optional dependency)
│       ├── ensemble.py           #   PrismEnsemble: combines the 3 signals, fits/loads the combiner
│       ├── explainability.py     #   Verdict/confidence thresholds, explanation text, sentence highlighting
│       ├── train_baseline.py     #   CLI training script (both baseline and enhanced modes)
│       └── predict.py            #   CLI inference script
├── website/
│   ├── backend/
│   │   ├── app.py                #   FastAPI app: page routes + JSON API
│   │   ├── model_loader.py       #   Finds and loads the trained model; tracks recent predictions
│   │   ├── cost_metrics.py       #   Live latency/memory/model-size measurement for /api/cost
│   │   ├── feedback_store.py     #   Human-in-the-loop feedback storage
│   │   └── requirements.txt      #   Web-specific dependencies
│   ├── frontend/                 #   Static HTML/CSS/JS, one file per page
│   └── run.py                    #   Launches the app with `python website/run.py`
├── artifacts/                    # Trained models (model.pkl, metrics.json, ensemble_meta.json)
│   ├── enhanced/                 #   The model the live web app loads by default (79,291 rows)
│   └── hc3_text_baseline/        #   A small 400-row smoke-test run (despite the folder name, also enhanced mode)
├── examples/
│   └── tiny_hc3.jsonl            # 4-question toy dataset for local testing
└── tests/                        # pytest suite (53 tests across 9 files)
```

---

## API Documentation

All endpoints are served by the single FastAPI app in `website/backend/app.py`. Base URL when
running locally: `http://localhost:8000`.

### Page routes (return HTML)

| Route | Page |
|---|---|
| `GET /` | Homepage |
| `GET /analyzer` | Single-text/file analyzer |
| `GET /batch` | Batch analysis (multiple texts at once) |
| `GET /dashboard` | Model metrics + human feedback dashboard |
| `GET /cost` | Cost/resource-usage dashboard |
| `GET /guide` | Architecture, API, and integration documentation (named "guide" rather than "docs" specifically so it doesn't collide with FastAPI's own `/docs`) |
| `GET /about` | Explanation of the detection approach |
| `GET /docs` | **Not a project page** — FastAPI's auto-generated interactive Swagger UI for the JSON API below |

### JSON API

**`GET /api/health`**
Returns whether a model is loaded and whether the perplexity signal is available.
```json
{ "status": "ok", "model_loaded": true, "perplexity_available": true }
```

**`POST /api/analyze`**
Analyze one block of text.
Request: `{ "text": "..." }`
Response: verdict, confidence, authenticity_score, synthetic_probability, per-signal breakdown,
linguistic flags, explanation, feature highlights, sentence-level highlights.

**`POST /api/upload`**
Analyze an uploaded file. `.txt`/`.pdf`/`.docx` are extracted and analyzed like normal text.
`.jpg`/`.png`/`.mp3`/`.wav`/`.mp4` return the pending-integration placeholder described in
their respective module sections above.

**`POST /api/analyze/batch`**
Request: `{ "texts": ["...", "..."] }`. Returns a result summary per text plus aggregate counts.

**`POST /api/feedback`**
Record a human reviewer's confirmation or correction.
Request: `{ "text": "...", "correct_label": "human" | "ai", "model_verdict": "...", "model_probability": 0.0-1.0, "note": null }`
Response: `{ "status": "ok", "total": N, "agreed": N, "corrected": N, "file": "..." }`

**`GET /api/feedback/summary`**
Aggregate counts of feedback collected so far.

**`GET /api/metrics`**
The trained model's evaluation metrics (accuracy, F1, ROC-AUC, false-positive rate, confusion
matrix) plus recent predictions made through the web app (in-memory, resets on restart).

**`GET /api/cost`**
Live-measured cost/resource figures: per-signal latency, model file size, feature
dimensionality, process memory, throughput estimate, and an explicitly-labeled energy estimate
(not a hardware measurement).

**`GET /api/system-info`**
Per-modality status (`"active"` or `"pending"`) for text/image/audio/video, plus text-model
load status.

**`GET /api/model-info`**
The ensemble's signal weights (derived from the learned combiner if present, otherwise the
fixed defaults) and decision threshold.

---

## Model Pipeline

End to end, from a user's input to a final answer, for the one modality that's implemented:

1. User pastes text or uploads a file on the `/analyzer` page (or calls `/api/analyze`
   directly).
2. If a file was uploaded, `python-docx`/`PyPDF2` extract raw text (or the file type is
   recognized as an unimplemented modality and routed to the placeholder response instead).
3. The text is handed to `PrismEnsemble.analyze()`.
4. If it's under 50 words, the pipeline short-circuits and returns "Text Too Short" — none of
   the three signals are computed, since none of them are considered reliable on that little
   text.
5. Otherwise, all three signals run (stylometric model, perplexity model if available,
   linguistic rule scan).
6. The three scores are combined by the learned combiner (or the fixed-weight fallback).
7. The combined probability is converted into a verdict and confidence level using fixed
   thresholds (`explainability.py`).
8. A natural-language explanation, per-signal labels, sentence-level highlights, and feature
   comparisons (for the radar chart) are generated from the same scores.
9. The full result is returned as JSON, and — for `/api/analyze`/`/api/upload` — also logged
   to the in-memory "recent predictions" list shown on the dashboard.
10. The user can optionally submit feedback confirming or correcting the verdict, which is
    appended to the feedback log for future retraining.

---

## Error Handling

- **Input validation** is handled by FastAPI's Pydantic request models (`AnalyzeRequest`,
  `BatchAnalyzeRequest`, `FeedbackRequest`) — malformed JSON or missing required fields are
  rejected automatically with a 422 response before any application code runs.
- **File upload errors**: unsupported file extensions return a `400` with an explicit message
  listing supported formats; files that produce no extractable text return a `400` as well.
- **Model/analysis errors**: any exception raised while analyzing text is caught, logged to the
  server console (`traceback.print_exc()`), and returned to the client as a `500` with the
  exception message — not a silent failure.
- **Feedback validation**: `correct_label` is checked against the two valid values
  (`"human"`/`"ai"`) and rejected with a `400` if it's anything else.
- **Graceful degradation, not hard failure**: if the perplexity model isn't installed, or a
  request's signal availability doesn't match what the ensemble combiner was trained on, the
  system falls back to a simpler computation instead of raising an error. This is a deliberate
  design pattern used in several places (`ensemble.py`, `perplexity.py`), not just an
  afterthought.

---

## Security

Written honestly, including what has **not** been addressed:

**Addressed:**
- CORS is configured with `allow_credentials=False` (paired with a wildcard origin, this is
  the only spec-compliant combination — the two together used to be misconfigured, and were
  fixed during this project's development).
- Two stored-XSS vulnerabilities were found and fixed: `batch.js` and `analyzer.js` used to
  inject user-submitted text into the page via `innerHTML` without escaping; both now use safe
  DOM construction (`textContent`, `createElement`) instead.
- Two missing-dependency crashes were found and fixed (the perplexity signal's `scipy` import,
  and the file-upload endpoint's `python-docx`/`PyPDF2` imports, were both usable in code
  without being declared as installable dependencies).

**Not addressed — stated plainly, not hidden:**
- **No authentication or rate-limiting** on any API endpoint. Anyone who can reach the server
  can call any endpoint, including the batch and feedback endpoints, with no limit.
- **Pickle-based model loading** is not safe against a maliciously crafted model file. This is
  a real risk *if* a `model.pkl` from an untrusted source were ever loaded; today, only files
  produced by this repository's own training script are loaded, which limits but does not
  eliminate the risk.
- **No upload size limit** is enforced by the web framework itself before a file is read into
  memory, beyond the application-level 200,000-character cap applied *after* text extraction —
  a very large malicious file could still consume memory during extraction before that cap is
  reached.
- **No HTTPS/TLS configuration** — this is left to whatever reverse proxy or hosting platform
  the app is eventually deployed behind; nothing in this repository handles it.

---

## Performance

All figures below are **measured**, via the live `/api/cost` endpoint, not estimated:

| Path | Latency | What runs |
|---|---|---|
| Cheap path | ~10 ms | Stylometric classifier + linguistic pattern rules |
| Full ensemble | ~300 ms | Cheap path + DistilGPT-2 perplexity forward pass |

| Other measured/derived figures | Value |
|---|---|
| Model file size (`artifacts/enhanced/model.pkl`) | ~1.08 MB |
| Feature dimensionality (enhanced mode) | 286 |
| Cheap-path throughput (single process, sequential) | ~85 requests/second |
| Full-ensemble throughput (single process, sequential) | ~3 requests/second |
| Training time, enhanced mode, ~55,000 rows | ~55 seconds (CPU) |

**Note on throughput:** these are single-process, single-worker figures for sequential requests
— they describe the cost of one analysis, not a load-tested maximum for a production
deployment with multiple workers.

**Note on memory:** the reported process memory includes whatever the perplexity model
(`torch`/`transformers`) has loaded, which dominates the total — the sklearn classifier itself
is small (consistent with its ~1 MB file size).

---

## Limitations

Stated directly, not softened:

1. **The detector has only ever seen one AI writer.** All synthetic training examples came from
   ChatGPT-3.5 (2023, via HC3). Accuracy against GPT-4/5-class models, Claude, Gemini, Llama, or
   any other model family is unverified.
2. **No adversarial robustness testing.** The detector has not been tested against paraphrased
   or "humanized" text. Published research shows this is a serious, general weakness of text
   detectors: Sadasivan et al. (*"Can AI-Generated Text be Reliably Detected?"*, 2023) show a
   motivated adversary can defeat essentially every class of detector; Krishna et al.
   (*"Paraphrasing evades detectors of AI-generated text, but retrieval is an effective
   defense,"* NeurIPS 2023) built a dedicated paraphrasing model that drops a strong detector's
   accuracy from 70% to under 5%. Nothing in this repository has been checked against that kind
   of attack.
3. **English only, and domain-limited.** HC3 covers a handful of topic domains in English; no
   multilingual, code, or highly technical-writing evaluation has been done.
4. **The linguistic-pattern signal is tied to current phrasing habits.** It looks for specific
   AI "tells" ("moreover," "in conclusion") that could stop being representative the moment
   models — or humanizing tools — change how they phrase things.
5. **No calibration evaluation.** The system reports a "probability," but no calibration
   curve, Brier score, or expected calibration error has been computed to verify that a
   reported 80% actually corresponds to being right 80% of the time.
6. **The shipped models predate two of this repository's own fixes.** Both
   `artifacts/enhanced/` and `artifacts/hc3_text_baseline/` were trained before the
   group-aware train/test split fix and before the learned-combiner feature existed. Their
   reported metrics may be somewhat optimistic due to the topic-leakage issue described in
   [Text Detection Module](#text-detection-module), and they use fixed, not learned, signal
   weights. Retraining requires the full HC3 dataset, which is not included in this
   repository.
7. **Three of the four planned modalities do not exist.** Image, audio, and video detection are
   architecture placeholders only.
8. **No fusion layer.** With only one working modality, there's nothing to fuse yet — the
   brief's described fusion/weighted-aggregation step across modalities is not built.
9. **No authentication, rate-limiting, or production-grade file-upload protection** — see
   [Security](#security).
10. **A known, unfixed UI bug**: the Analyzer and Batch pages use Font Awesome icon classes
    without loading the Font Awesome script, so their icons don't render.
11. **`textstat` is a declared but unused dependency** — the readability metrics are computed
    manually instead.
12. **This repository is not under version control** (no `.git` directory) — there is no commit
    history, and none of the fixes or features described in this document have individual,
    inspectable change records.

---

## Future Work

Realistic next steps that build directly on what exists, not generic ideas:

- **Retrain the shipped models** on the full HC3 dataset using the now-fixed grouped split and
  the learned combiner, to get metrics that are actually trustworthy rather than potentially
  inflated by the topic-leakage issue described above.
- **Build the two-stage cost-aware router** the project brief describes: run the cheap signals
  first, and only pay for the perplexity signal's ~30x extra cost when the cheap signals
  disagree or land near the decision threshold.
- **Add a second (and third) AI-generator source** to the training data for cross-model
  evaluation, since the current model has only ever seen ChatGPT-3.5 output.
- **Adversarial/paraphrase-robustness evaluation**, following the DIPPER-style methodology
  cited in [Limitations](#limitations), to actually measure (not assume) how badly a
  paraphrase attack degrades this specific detector.
- **Calibration evaluation** — a Brier score or reliability diagram, so "80% probability" can
  be trusted to mean what it claims.
- **Build a real image detector** and wire it into the existing `/api/upload` placeholder and
  `/api/system-info` status — the response contract for this is already documented at `/guide`.
- **The same for audio and video.**
- **Build the fusion layer** once at least two modalities are real, combining their independent
  scores the same way the text ensemble already combines its three signals.
- **Move model persistence from `pickle` to something safer/more portable** (e.g. `joblib` with
  explicit version metadata), addressing the security and portability concerns noted above.
- **Fix the Font Awesome loading gap** on the Analyzer and Batch pages.
- **Initialize version control** for this repository so future changes have a real history.

---

## Installation

Verified against this repository's actual `pyproject.toml` and `requirements.txt` — no invented
commands.

```bash
# From the repository root

# 1. Install the text-detection package (editable install)
pip install -e .

# 2. Install the web backend's dependencies
pip install -r website/backend/requirements.txt
```

Optional extras, defined in `pyproject.toml`:

```bash
# Perplexity signal (adds torch, transformers, scipy — a heavier install)
pip install -e ".[perplexity]"

# Test suite
pip install -e ".[dev]"

# Everything (perplexity + web, via pyproject's "all" extra)
pip install -e ".[all]"
```

---

## Running the Project

### The web app (backend + frontend together)

```bash
python website/run.py
```

Then open `http://localhost:8000`. This single command starts the FastAPI server, which both
serves the static frontend pages and answers the JSON API — there is no separate frontend
process to start.

The app loads whichever trained model it finds first, checking in this order:
`artifacts/enhanced/`, then `artifacts/hc3_text_baseline/`, then
`artifacts/hc3_text_baseline_smoke/`. If none exist, it still starts, running only the
perplexity and linguistic-pattern signals (no stylometric model loaded).

### Training a model from scratch

```bash
python -m prism_text_detector.train_baseline \
    --data path/to/HC3 \
    --out artifacts/my_run \
    --mode enhanced \
    --target-fpr 0.05
```

`--mode baseline` trains the simpler TF-IDF + Logistic Regression pipeline instead.

### Running inference from the command line

```bash
python -m prism_text_detector.predict --ensemble --model-dir artifacts/enhanced --text "Some text to check..."
```

### Running the test suite

```bash
pip install -e ".[dev]"
python -m pytest
```

---

## Contributing

There is no formal contributing process (no `CONTRIBUTING.md`, no issue templates, no CI
pipeline) as of this writing. Until one exists, the practical guidelines based on how this
repository is actually organized:

- **Stay inside your track's folder** unless you're doing integration work. The text track
  lives in `src/prism_text_detector/`; the web layer that all tracks will eventually share
  lives in `website/`.
- **If you're adding a new modality**, follow the response contract documented at `/guide`
  (`website/frontend/guide.html`) so your detector plugs into the existing upload flow and
  dashboards without frontend changes.
- **Run the test suite before proposing a change** (`python -m pytest`) — 53 tests currently
  cover the data loader, both feature extractors, the linguistic-pattern rules, the
  explainability logic, the ensemble (including the combiner), the training pipeline (including
  the grouped split), the web API, and the feedback store.
- **If you change shared feature-extraction code** (`text_utils.py`, `advanced_features.py`,
  `features.py`), be aware it can silently change the numeric output of an *already-trained*
  model without retraining it — check whether a retrain is needed before merging.
- **Don't claim a capability that isn't backed by code.** This repository's documentation style
  (explicitly marking image/audio/video as "pending," not "coming soon" dressed up as done) is
  intentional — keep that standard.

---

## License

**No license has been specified for this repository.** There is no `LICENSE` file, and no
license is declared in `pyproject.toml`. Until one is added, standard copyright default rules
apply — meaning nobody outside the project has explicit legal permission to use, modify, or
redistribute this code. If this project is meant to be shared, published, or open-sourced, this
should be one of the more time-sensitive future-work items, not the last one dealt with.
