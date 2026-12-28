# TaiwanPlus News Classification — DistilBERT × Gemini Cascade

> Multi-class (9-category) topic classification for TaiwanPlus YouTube news. A fine-tuned **DistilBERT** classifies confident cases offline; low-confidence cases escalate to **Gemini few-shot** — a confidence-gated **cascade** reaching **0.81 accuracy / 0.81 macro-F1** on a *human-verified* test set.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-ee4c2c) ![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow) ![Gemini](https://img.shields.io/badge/Gemini-few--shot-4285F4)

```mermaid
flowchart LR
    A["News CSV<br/>(title + tags)"] --> B["DistilBERT<br/>local · offline · free"]
    B --> C{"confidence<br/>&ge; 0.80?"}
    C -->|"yes (~60%)"| D["keep DistilBERT label"]
    C -->|"no (~40%)"| E["Gemini few-shot<br/>(schema + examples in prompt)"]
    D --> F["final category"]
    E --> F
```

---

## TL;DR

- **0.81 accuracy / 0.81 macro-F1** on a **human-verified** test set — an honest, leakage-free number, not a number inflated by a bad split.
- **Caught and fixed a data leak.** A random train/test split inflated accuracy to a deceptive **~81%**; switching to a **time-based split** revealed the true **~75%**.
- **Used an LLM to clean the *training labels*.** Gemini few-shot relabeled a noisy category bucket; retraining DistilBERT on the cleaned labels added **+2.2 pts**.
- **Ran an honest model comparison.** On *noisy* labels DistilBERT appears to beat Gemini by 7 pts; on *clean* labels Gemini wins — the gap was a **test-label artifact**, not model quality.
- **Cascade in production.** ~60% of traffic stays offline/free on DistilBERT; only low-confidence rows hit the paid Gemini API, **matching pure-Gemini accuracy at ~1/2 the cost**.

This repo is less "I trained a classifier" and more **"how I debugged a classification pipeline I didn't trust"** — the interesting part is the three findings in [§3](#3-three-findings-that-shaped-the-solution-).

---

## 1. Problem & Context

TaiwanPlus (an English-language Taiwanese news outlet) publishes hundreds of YouTube news videos a month. Each needs a **content category** for editorial analytics — e.g., *"are we under-covering Environment vs. competitors?"* The source CMS has 50+ inconsistent category labels; the goal is to map every video into **9 clean, analysis-ready classes** from just its **title + tags**.

| The 9 classes | | |
|---|---|---|
| International Relations | US Relations | China Relations |
| Military | Politics | Social and Rights |
| Business and Economy | Environment and Climate | Culture and Lifestyle |

The boundaries are genuinely hard — *International / US / China Relations* overlap constantly (a "Pentagon arms sale to Taiwan" story is plausibly three classes at once). Human inter-annotator agreement on schemas like this is typically only ~0.80–0.85, which sets a realistic ceiling.

---

## 2. Approach at a glance

Three stages — **data prep + label cleaning** (local), **training** (Colab GPU), **cascade inference** (local):

```
data prep   →  time-based split  →  Gemini label cleaning  →  human verify
training    →  DistilBERT fine-tune on cleaned labels (9 classes, weighted loss)
inference   →  DistilBERT (confident)  +  Gemini (low-confidence)  =  cascade
```

---

## 3. Three findings that shaped the solution ⭐

> This is the core of the project. Each finding follows **symptom → diagnosis → fix → result**.

### Finding 1 — The 81% was a lie: data leakage

**Symptom.** The first model reported **~81% accuracy** — suspiciously high for a fuzzy 9-class problem.

**Diagnosis.** The train/test split was **random**. Because news comes in bursts (the same story is covered repeatedly across a few days), a random split scattered near-duplicate, same-period stories across both train and test. The model was partly **memorizing the period**, not learning the task.

**Fix.** Rebuilt the splits **chronologically** ([`scripts/build_training_data.py`](scripts/build_training_data.py)): train = 2024/07–2025/10, val = 2025/11–12, test = 2026/01+. Now the test set is genuinely *future* data the model never saw.

**Result.** The honest out-of-distribution number dropped to **~0.75**. Less flattering — but trustworthy, and every metric below is measured this way.

> **Takeaway:** an unrealistically good number is a bug to investigate, not a result to celebrate.

### Finding 2 — The model wasn't the problem, the labels were

**Symptom.** Error analysis showed the `International Relations` class behaving like a junk drawer — climate disasters, trade stories, and China/US-centric news were all landing in it.

**Diagnosis.** The labels were *derived from the source taxonomy*, which maps `Diplomacy`, `Asia-Pacific`, `International News`, etc. straight into `International Relations` — **even when the story is really about climate, trade, or a specific great power**. The model was faithfully **reproducing label noise** it was trained on.

**Fix.** Used **Gemini few-shot to clean the training labels** ([`scripts/clean_labels_gemini.py`](scripts/clean_labels_gemini.py)): re-examine every IR-bucket row, adopt Gemini's label only when it disagrees *and* is high-confidence, keep a full audit trail, then **human-verify** the relabels ([`scripts/apply_review.py`](scripts/apply_review.py)). Also **removed the catch-all `Others` class** (a label-noise sink, not a semantic category) from the training target.

**Result.** Retraining on cleaned labels: **0.731 → 0.753 (+2.2 pts)** on the human-verified test set, and class balance improved (max/min ratio 3.6× → 2.3×).

> **Takeaway:** when the model "feels wrong" but matches its labels, fix the labels — and an LLM is a force-multiplier for that.

### Finding 3 — On clean labels, few-shot Gemini beats the fine-tuned model

**Symptom.** A naive benchmark said DistilBERT (**0.76**) clearly beat Gemini few-shot (**0.69**) — case closed?

**Diagnosis.** No. That benchmark scored both models against the **noisy source labels**. DistilBERT was *trained* to reproduce those labels, so it "agreed" with them; Gemini was being **penalized for correctly re-routing mislabeled rows**. On the **human-verified** test set the order flips: **Gemini 0.81 > DistilBERT 0.75**. I controlled for circularity (the verified labels were partly Gemini-derived) by also measuring the **non-circular subset** — rows Gemini never touched — where Gemini still keeps a **+2.5 pt** edge.

| Test labels | DistilBERT | Gemini few-shot |
|---|---|---|
| Noisy (source-derived) | 0.76 | 0.69 |
| **Human-verified** | 0.75 | **0.81** |
| Non-circular subset (no inflation) | 0.77 | **0.79** |

**Result.** This reframed the architecture: the fine-tuned model is *not* strictly better — it's *cheaper*. That insight led directly to the cascade.

> **Takeaway:** a benchmark is only as trustworthy as its labels. Always ask what the "ground truth" actually is.

---

## 4. Architecture — the confidence-gated cascade

Gemini is more accurate but paid + higher-latency; DistilBERT is free + instant but weaker. The cascade gets most of the accuracy at a fraction of the cost:

- **DistilBERT scores every row** with a softmax confidence (offline, free).
- **Confident rows (≥ 0.80) keep the DistilBERT label.**
- **Low-confidence rows escalate to Gemini few-shot** (schema definitions + examples in the prompt).

**Why it works** — on the rows DistilBERT is *unsure* about, it is essentially guessing while Gemini holds up:

| DistilBERT confidence | DistilBERT acc | Gemini acc (same rows) |
|---|---|---|
| < 0.50 | 0.47 | **0.72** |
| < 0.80 | 0.56 | **0.70** |

**Cost / accuracy knob** (threshold sweep on the human-verified test set):

| Threshold | Accuracy | % routed to Gemini |
|---|---|---|
| 0.70 | 0.796 | 26% |
| **0.80** | **0.811** | 40% |
| pure Gemini | 0.807 | 100% |

> ⚠️ **Known limit:** neural nets can be *confidently wrong* on out-of-distribution text (e.g., vertical Shorts, whose titles differ stylistically from training data). There the confidence gate is unreliable — Shorts should use **pure Gemini**, not the cascade.

---

## 5. Results & diagnosis

**Headline (human-verified test, n = 1,179):**

| System | Accuracy | Macro-F1 |
|---|---|---|
| DistilBERT (cleaned-trained) | 0.75 | 0.75 |
| Gemini few-shot | 0.81 | — |
| **Cascade (τ = 0.80)** | **0.81** | **0.81** |

**Related topics** — many of those errors come from stories that belong to two classes. [`pipeline/topics.py`](pipeline/topics.py) therefore stores every topic a video is substantially about (1–3) next to the single primary label, using Gemini on the title, tags and description. The first prompt scored 0.72 precision on 40 held-out videos and was not shipped. After settling the topic definitions with the editor, a second blind set of 40 new videos scored **0.85 precision / 0.85 recall**; the primary label alone reaches 0.45 recall on the same videos.

**Confusion matrix** — the residual errors are *structural*, not random. They concentrate in the **geopolitical cluster** (International / US / China / Military), which reflects genuine real-world category overlap rather than a model defect:

![Confusion matrix](results/figures/confusion_cascade.png)

**Per-class precision / recall / F1** — the cascade specifically rescues the classes DistilBERT was weakest on (Politics & Social recall), leaving **Military recall (0.58)** as the main remaining challenge (it bleeds into China = PLA/cross-strait and US = Pentagon/arms):

![Per-class P/R/F1](results/figures/per_class_prf.png)

**Honest framing.** At ~0.81 the system is near the practical ceiling set by **label ambiguity itself** (human agreement on this schema is ~0.80–0.85). Further gains are better spent on the **distributional bias** (Military undercounted) than on chasing headline accuracy.

---

## 6. Production & MLOps

- **Single entry point:** [`scripts/classify_cascade.py`](scripts/classify_cascade.py) — `--input news.csv` runs DistilBERT locally and only calls Gemini for low-confidence rows (`--no-gemini` for fully offline).
- **Schema drift is handled by editing the prompt, not retraining.** When the source taxonomy changed in 2026 and a class definition needed fixing, the fix was a prompt edit — zero GPU retraining. DistilBERT is retrained only periodically, on Gemini-cleaned data.
- **GCP path:** package DistilBERT + this script on Cloud Run / Vertex; confident traffic stays in-container, low-confidence calls hit the Gemini API. No heavyweight drift-retrain pipeline required for routine operation.

---

## 7. Repository structure

| Script | Role |
|---|---|
| [`build_training_data.py`](scripts/build_training_data.py) | Time-based train/val/test splits (anti-leakage) |
| [`clean_labels_gemini.py`](scripts/clean_labels_gemini.py) | Gemini-assisted training-label cleaning + audit trail |
| [`apply_review.py`](scripts/apply_review.py) | Apply human verification of the relabels |
| [`distilbert_infer.py`](scripts/distilbert_infer.py) | Local CPU inference (prediction + confidence + top-3) |
| [`gemini_classify.py`](scripts/gemini_classify.py) | Gemini few-shot classifier (schema in the prompt) |
| [`hybrid_cascade.py`](scripts/hybrid_cascade.py) | Cascade analysis / threshold sweep |
| [`classify_cascade.py`](scripts/classify_cascade.py) | **Production cascade entry point** |
| [`plot_confusion.py`](scripts/plot_confusion.py) | Confusion-matrix & per-class figures |
| `news_classification_model.ipynb` | Training notebook (Colab GPU) |

---

## 8. How to run

```bash
# Local inference / cascade (CPU is fine)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers google-genai python-dotenv scikit-learn pandas tqdm
echo "GEMINI_API_KEY=your_key" > .env        # gitignored

# Gemini model: scripts default to `gemini-4-hydrogen` with thinking level
# `low` (override with --model / GEMINI_MODEL and GEMINI_THINKING_LEVEL; set the
# level to "" for models that reject it). On the human-verified sets Hydrogen
# low ties gemini-3.6-flash (0.8075 vs 0.8075 horizontal, 0.931 vs 0.937 Shorts)
# while its default "high" thinking scored lower (0.7956) and ran ~50% slower.

# Production cascade on any CSV with video_title + Tag columns
python scripts/classify_cascade.py --input data/sample_news.csv
python scripts/classify_cascade.py --input data/sample_news.csv --no-gemini   # offline only

# Reproduce the figures
python scripts/plot_confusion.py
```

Training runs in Google Colab (GPU) — see `news_classification_model.ipynb`.

---

## 9. Tech stack

`DistilBERT` (Hugging Face Transformers) · custom `WeightedTrainer` (balanced class weights, label smoothing) · `Gemini 3.5 Flash` (few-shot, structured output) · `scikit-learn` · `pandas` · Google Colab (training) · CPU/local (inference).

---

## 10. Data privacy

The real TaiwanPlus dataset is **proprietary and not included**. The only data file in this repo is a **synthetic sample generated with `faker`** ([`scripts/generate_sample_data.py`](scripts/generate_sample_data.py)) that mimics the schema (titles, tags, categories) without exposing real content or internal metrics. The **fine-tuned model weights are also excluded** (trained on proprietary data). The pipeline, scripts, and methodology are the real ones — running the cascade end-to-end requires your own data and model; the synthetic sample demonstrates the expected input/output format.

---

## 11. Future Directions

- Lift **Military recall** (the main weak spot) — targeted training data for the geopolitical cluster, or a per-class confidence threshold.
- Add a small Shorts pipeline (pure Gemini, since DistilBERT is OOD on vertical-format text).
- Wrap the cascade in a thin FastAPI service for the Cloud Run deployment described above.
