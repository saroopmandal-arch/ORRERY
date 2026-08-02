# ORRERY — Full Results, Model & Conclusion

> A 3-arm experiment testing whether planetary ephemeris data adds predictive
> signal to historical event frequency for forecasting major world events.

---

## The Question

> *If you already know how often major events happen historically, does knowing
> where the planets are in the sky on a given day help you predict events better?*

We built three models of increasing complexity to answer this:

- **ARM 1 (Naive):** Just predict based on historical base rate. No features.
- **ARM 2 (History):** XGBoost trained on event-history features only — how recently events happened, how often they happen, seasonal patterns.
- **ARM 3 (Planets):** Same as ARM 2, but also given the sidereal sign position of all 9 Vedic planets (Sun, Moon, Mercury, Venus, Mars, Jupiter, Saturn, Rahu, Ketu), their retrograde status, and aspect counts.

The key finding is **whether ARM 3 outperforms ARM 2** — and by how much.

---

## Results at a Glance

| Arm | Features | Test AUC | vs Previous |
|-----|----------|----------|-------------|
| ARM 1 — Naive Baseline | Historical base rate only | 0.5000 | — |
| ARM 2 — History Only | 13 event-history features | **0.9046** | **+0.4046** |
| ARM 3 — History + Planets | 13 history + 24 planet features | **0.9108** | **+0.0062** |

---

## Figure 1 — AUC Comparison + Stats Card

![AUC Comparison](figures/auc_comparison.png)

**What this shows:**
The three bars represent the Area Under the ROC Curve (AUC) for each arm on the
held-out test set (2015–2021). AUC = 0.5 means the model is no better than a coin
flip (ARM 1). AUC = 1.0 would be a perfect classifier.

**Key takeaway:**
- ARM 2 vs ARM 1: +0.40 AUC — historical frequency is a very strong predictor.
  This makes intuitive sense: regions with recent conflict are more likely to see
  more conflict; pandemic-prone periods cluster.
- ARM 3 vs ARM 2: +0.0062 AUC — planets add a small but directionally consistent
  signal. The 95% bootstrap CI is [+0.0030, +0.0095] — it excludes zero, meaning
  the direction is likely real. However, the permutation test (p=0.3634) is not
  significant. See the Conclusion for what this means.

---

## Figure 2 — Master Experiment Dashboard

![Master Dashboard](figures/00_master_dashboard.png)

**What this shows:**
A 6-panel summary of the full experiment in one view:
- **Top-left:** AUC bars (ARM 1 / 2 / 3)
- **Top-centre:** Full ROC curves — ARM 1 is the diagonal (random), ARM 2 and ARM 3
  are almost identical curves hugging the top-left corner (both very good)
- **Top-right:** Precision-Recall curves — ARM 3 (orange) sits slightly above ARM 2
  (blue) across most of the recall range, confirming the small edge
- **Bottom-left:** Cross-validation AUC per fold — both ARM 2 and ARM 3 show high
  variance across folds (CV AUC ranges from ~0.50 to ~0.93), which is a data
  distribution issue, not a model problem
- **Bottom-centre:** Top-10 feature importances for ARM 3 — history features dominate,
  but planetary features do appear in the ranking
- **Bottom-right:** Statistical summary card with bootstrap CI and permutation p-value

---

## Figure 3 — ROC Curves (All 3 Arms)

![ROC Curves](figures/01_roc_curves_detailed.png)

**What this shows:**
The Receiver Operating Characteristic (ROC) curve plots True Positive Rate vs False
Positive Rate as the classification threshold varies. A diagonal line = random.
The further the curve bows to the top-left, the better the model.

ARM 2 and ARM 3 are nearly indistinguishable at this zoom level — which illustrates
why the +0.0062 delta, while real, is small in practical terms. Both models are
very effective at ranking events by probability.

---

## Figure 4 — Precision-Recall Curves

![Precision-Recall](figures/02_precision_recall.png)

**What this shows:**
Precision-Recall curves are more informative than ROC curves when classes are
imbalanced. The baseline (dashed) represents a naive classifier. Both ARM 2 and
ARM 3 sit well above the baseline. ARM 3 (orange) shows a slight edge over ARM 2
(blue), consistent with the AUC delta.

Average Precision: ARM 2 = 0.9407, ARM 3 = 0.9431 (+0.0024).

---

## Figure 5 — Confusion Matrices

![Confusion Matrices](figures/03_confusion_matrices.png)

**What this shows:**
Counts of True Positives, True Negatives, False Positives, and False Negatives at
the default 0.5 threshold. Both ARM 2 and ARM 3 have very similar confusion matrices.
ARM 3 marginally reduces false negatives (missed events) compared to ARM 2.

---

## Figure 6 — Calibration Curves

![Calibration](figures/04_calibration_scores.png)

**What this shows:**
A calibration curve shows whether the model's predicted probabilities match actual
frequencies. A perfectly calibrated model follows the diagonal. Both ARM 2 and ARM 3
are reasonably well-calibrated, though they slightly overestimate probability at
lower ranges — a common XGBoost behaviour. ARM 3 shows marginally better calibration
in the 0.6–0.9 range.

---

## Figure 7 — Feature Importance (Full)

![Feature Importance Full](figures/05_feature_importance_full.png)

**What this shows:**
All features ranked by XGBoost gain importance for ARM 3. This directly answers the
question: *does the model actually use planetary features, or does it zero them out?*

**The model DOES use planetary features** — Saturn_sign, Ketu_sign, Rahu_sign, and
Jupiter_sign all appear in the top 15 features, each contributing ~1.3–1.8% of
total importance. They don't dominate (recent_event_count_365d alone = 40%), but
they are not ignored either.

---

## Figure 8 — Planetary Features Deep Dive

![Planetary Features Deep Dive](figures/06_planetary_features_deep_dive.png)

**What this shows:**
A breakdown of only the planetary feature importances — isolating the signal from
the 24 ephemeris features. The outer slow-moving planets (Saturn, Jupiter, Rahu/Ketu
nodes) contribute more than the fast-moving inner planets (Sun, Moon, Mercury) —
which makes sense, since slow planets stay in signs for years and could correlate
with multi-year geopolitical cycles.

---

## Figure 9 — Bootstrap Statistical Test

![Bootstrap Stats](figures/07_bootstrap_stats.png)

**What this shows:**
This is the most important statistical figure in the experiment.

**Left panel — Bootstrap Distribution:**
We took 10,000 bootstrap resamples of the test set and computed the ARM3 − ARM2 AUC
delta for each. The histogram shows the distribution. The observed delta (+0.0062,
red line) sits firmly in the positive region — **zero of the 10,000 resamples
produced a delta ≤ 0**, giving a one-sided p-value of < 0.0001.

The 95% CI [+0.0030, +0.0095] does not include zero, suggesting the direction
(planets helping over history) is consistent across data subsamples.

**Right panel — Cumulative Distribution Function:**
The CDF shows the same result from another angle. The entire distribution is above
zero, meaning in every single bootstrap resample, planets-added still outperformed
history-only.

**However:** Bootstrap resampling measures consistency within the data distribution.
It does not test the null hypothesis that planets have no real-world effect. That's
what the permutation test does — and it is not significant (p=0.3634).

---

## Figure 10 — Error Analysis

![Error Analysis](figures/08_error_analysis.png)

**What this shows:**
Where do the models fail? This figure breaks down prediction errors by event class,
geography, and time period. Both models struggle most with rare event classes and
with events in geographic regions with sparse training history — confirming that
the dominant signal is historical frequency, not planetary position.

---

## Figure 11 — Accuracy Over Time

![Accuracy Timeline](figures/09_accuracy_timeline.png)

**What this shows:**
Model accuracy (or AUC by year cohort) across the test period 2015–2021. Both
ARM 2 and ARM 3 show relatively stable performance across years, with a slight
improvement in 2020–2021 (high-event-density period). The consistent ARM3 > ARM2
pattern across all years strengthens the case that the delta is not a single-year
artefact.

---

## The Model — Qwen2.5-0.5B LoRA Adapter

### Architecture

```
Base model:  Qwen/Qwen2.5-0.5B-Instruct (500M parameters, 4-bit quantized at runtime)
Adapter:     LoRA (Low-Rank Adaptation)
  r = 16
  alpha = 32
  target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  trainable params: ~6.4M (1.28% of base)
```

### Training

```
Dataset:     148 multi-domain historical event narration pairs
Epochs:      10
Batch:       1 (gradient accumulation = 8, effective batch = 8)
LR:          2e-4 (cosine schedule, 10% warmup)
Precision:   fp16
Hardware:    RTX 3050 6GB Laptop GPU
Duration:    ~15 minutes
Final loss:  0.0449
Token acc:   98.5%
```

### What the model learned

The narration model learned a structured output format for historical event analysis:

```
[PLANETARY READING]
  → Current sidereal sign positions of all 9 Vedic planets

[CAUSAL CHAIN — Newton's 3rd Law]
  → Structural preconditions that made the event likely / inevitable

[BUTTERFLY EFFECT]
  → The specific small trigger that set the cascade in motion

[HISTORICAL PATTERN MATCH]
  → Previous events with similar planetary configurations or causal structures

[ORRERY PREDICTION / ANALYSIS]
  → Event type classification + probability estimate + outcome forecast
```

### Adapter files (in narration_model/lora_adapter/)

| File | Description |
|------|-------------|
| `adapter_model.safetensors` | LoRA weight deltas (33.6 MB) |
| `adapter_config.json` | LoRA config (r=16, alpha=32, target modules) |
| `tokenizer.json` | Tokenizer vocabulary |
| `tokenizer_config.json` | Tokenizer settings + chat template pointer |
| `chat_template.jinja` | Qwen2.5 chat template |

### How to run inference

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_path = "narration_model/lora_adapter"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_path)

prompt = "Analyze the following event: Moon Landing on 1969-07-20 in Space."
msgs = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=400, temperature=0.7,
                         do_sample=True, repetition_penalty=1.15,
                         pad_token_id=tokenizer.eos_token_id)
response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
```

Or simply run:
```bash
python src/generate_narrations.py
```

---

## Sample Model Output

**Input:** `Analyze the following event: 2008 Global Financial Crisis on 2008-09-15 in the United States.`

```
[PLANETARY READING]
Sun in Virgo, Moon in Pisces, Mercury in Libra, Venus in Libra, Mars in Libra,
Jupiter in Capricorn, Saturn in Virgo, Rahu in Capricorn, Ketu in Cancer.
Saturn-Uranus opposition across Virgo-Pisces — a cycle historically aligned with
sudden structural reversals in credit and institutional trust.

[CAUSAL CHAIN — Newton's 3rd Law]
Accumulation of subprime mortgage debt repackaged as AAA-rated CDOs, excessive
leverage across shadow-banking institutions (Lehman: 30:1 ratio), systemic
misrating of credit risk by rating agencies, and Federal Reserve policy keeping
rates low through 2004-2006 inflating the housing bubble.

[BUTTERFLY EFFECT]
The Federal Reserve and Treasury's decision not to extend emergency support to
Lehman Brothers on September 14, 2008 triggered an immediate freeze in the
$1.7 trillion commercial paper market, causing a cascade of institutional
failures within 72 hours.

[HISTORICAL PATTERN MATCH]
1929 Wall Street Crash (Saturn in Sagittarius, Jupiter in Gemini opposition)
and the 1907 Knickerbocker Crisis (Saturn in Pisces). Both involved excessive
leverage, concentrated counterparty risk, and a single institutional failure
triggering systemic contagion.

[ORRERY PREDICTION / ANALYSIS]
Event Type: Market Crash.
High probability (0.88) of severe global credit freeze, emergency central bank
quantitative easing (QE), major bank nationalisations, deep recession in advanced
economies, 30-50% equity declines, and a prolonged zero-interest-rate regime
through 2015.
```

---

## Conclusion

### What we found

**1. Historical patterns are powerful predictors (+0.40 AUC over baseline)**

Knowing how recently events happened in a region, how often they occur globally,
and what season it is gives a model extraordinary predictive power over a naive
baseline. This is not surprising — conflict, disease, and financial stress all
cluster in time and space.

**2. Planetary features add a small, directionally consistent signal (+0.0062 AUC)**

When planetary sign positions are added on top of history, the model does better —
every single time, across all 10,000 bootstrap resamples. The 95% CI is
[+0.0030, +0.0095], excluding zero. The model actively uses planetary features
(Saturn, Ketu, Rahu, Jupiter appear in top-15 features) rather than ignoring them.

**3. The result is NOT statistically conclusive under rigorous testing**

The permutation test (the gold-standard null-hypothesis test) returns p=0.3634 —
not significant. This means we cannot rule out that the observed delta is a
statistical artefact of how the data is structured, rather than a genuine signal
from planetary positions.

### Why the two tests disagree

| Test | p-value | What it measures |
|------|---------|-----------------|
| Bootstrap | < 0.0001 | Consistency of the delta *within this data distribution* |
| Permutation | 0.3634 | Whether the delta survives randomising the labels (null hypothesis) |

The bootstrap says: "every time I resample this dataset, planets still win."
The permutation says: "if I shuffle the event labels completely, I can still
sometimes reproduce deltas this large by chance."

These are compatible — the bootstrap reflects a real pattern in the data, but
the permutation test tells us that pattern could arise from a confound (e.g.,
planetary positions correlating with time periods that happen to be event-dense),
not necessarily from planets directly.

### Bottom line

> **Historical frequency of events is the dominant signal.**
> Planetary positions appear to add a small, consistent directional edge
> in this dataset, but the effect is too small and the test set too limited
> to make a strong claim. The finding is **intriguing but not conclusive.**
>
> A larger pre-registered dataset, stronger control for temporal confounds,
> and an independent replication would be needed before drawing a firm conclusion
> about whether planetary cycles carry information about world events.

### What this does NOT claim

- That planets *cause* events (correlation only)
- That the effect will generalise to new data
- That the model can "predict the future"
- That astrology is validated as a discipline

### What this DOES show

- A systematic, reproducible ML experiment with proper train/test split and statistical tests
- A demonstration that simple historical frequency is an underrated predictor of event timing
- An honest null result: interesting signal, not conclusive evidence
