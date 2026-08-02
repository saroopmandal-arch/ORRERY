# ORRERY — Planetary Ephemeris vs Historical Patterns: A 3-Arm Predictive Experiment

> *Does adding planetary sign data on top of historical event frequency improve
> the prediction of major world events?*

---

## Key Results

| Arm | Model | Test AUC | Δ vs Previous |
|-----|-------|----------|---------------|
| **ARM 1** — Naive Baseline | Historical base-rate | 0.5000 | — |
| **ARM 2** — History Only | XGBoost on event-history features | **0.9046** | +0.4046 |
| **ARM 3** — History + Planets | XGBoost + planetary ephemeris features | **0.9108** | **+0.0062** |

The key finding is the ARM 2 → ARM 3 delta: **+0.0062 AUC** (95% CI [+0.0030, +0.0095],
bootstrap p < 0.0001). The permutation test is not significant (p = 0.3634). See the
[Honest Assessment](#honest-assessment) section before drawing conclusions.

---

## Figures

### AUC Comparison & Statistical Summary
![AUC Comparison](figures/auc_comparison.png)

### Full Experiment Dashboard
![Master Dashboard](figures/00_master_dashboard.png)

### ROC Curves (All 3 Arms)
![ROC Curves](figures/01_roc_curves_detailed.png)

### Precision-Recall Curves
![Precision-Recall](figures/02_precision_recall.png)

### Bootstrap Distribution of ARM3 − ARM2 Delta
![Bootstrap Stats](figures/07_bootstrap_stats.png)

### Feature Importance: History vs Planetary Signals
![Feature Importance](figures/05_feature_importance_full.png)

### Calibration Curves
![Calibration](figures/04_calibration_scores.png)

---

## Methodology

### The 3-Arm Design

| Arm | Feature Set | Purpose |
|-----|-------------|---------|
| **ARM 1 — Naive Baseline** | None — historical event base rate | The floor |
| **ARM 2 — History Only** | Event class, recency counts, frequency, seasonality, geography | Tests whether historical patterns carry signal |
| **ARM 3 — History + Planets** | ARM 2 features + 9 planet sign positions (sidereal/Lahiri), retrograde flags, aspect counts (conjunction/sextile/square/trine/opposition), Mars–Saturn aspect | Tests whether planetary data adds signal *beyond* history |

The actual scientific question is **the gap between ARM 2 and ARM 3**.

### Dataset

- **43,920 event-date rows** across 1900–2021
- **Event classes:** natural disasters, epidemics, geopolitical crises, financial crises, conflicts, political transitions, technology milestones
- **Time-based train/test split:** train on 1900–2014 (41,400 rows), test on 2015–2021 (2,520 rows) — no future leakage
- **Planetary features:** computed via `pyswisseph` (Swiss Ephemeris) using sidereal zodiac with Lahiri ayanamsa

### Model

- XGBoost classifier, identical hyperparameters across ARM 2 and ARM 3
- 5-fold stratified cross-validation on train set
- `scale_pos_weight` used to handle class imbalance

### Statistical Tests

| Test | Result |
|------|--------|
| Bootstrap (10,000 resamples) | Δ = +0.0062, 95% CI [+0.0030, +0.0095], **p < 0.0001** |
| Permutation test (5,000 permutations) | **p = 0.3634 (not significant)** |

---

## Feature Importances

**ARM 2 (History Only) — Top 5:**

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | `recent_event_count_365d` | 48% |
| 2 | `horizon_days` | 13% |
| 3 | `historical_frequency_global` | 9% |
| 4 | `days_since_last_event` | 6% |
| 5 | `geography` | 5% |

**ARM 3 — Planetary features that entered the model:**

| Feature | Rank | Importance |
|---------|------|-----------|
| `Saturn_sign` | 12 | 1.8% |
| `Ketu_sign` | 13 | 1.7% |
| `Rahu_sign` | 14 | 1.6% |
| `Jupiter_sign` | 15 | 1.3% |

The model *does* use planetary features — they are not zeroed out. But historical
event frequency remains the dominant signal.

---

## Honest Assessment

### What a positive ARM2 → ARM3 delta would mean
If ARM 3 consistently outperforms ARM 2 under rigorous testing, it suggests that
planetary positions carry *some* information about the timing of major world events
beyond what historical frequency alone predicts. This is a correlation claim — it
does not imply causation.

### Why the result is not conclusive

1. **Permutation test is not significant (p = 0.36):** The strongest null-hypothesis
   test — shuffling labels completely — does not reject the null. The bootstrap CI
   not including zero may reflect distributional structure in the data rather than
   true signal.

2. **Small test set:** 2,520 test rows covering 2015–2021 gives limited statistical
   power to distinguish a +0.006 AUC delta from noise.

3. **Target shift:** Train positive rate (33%) vs. test positive rate (62%) is
   substantial. The test period (2015–2021) was unusually event-dense (COVID,
   political instability), which may inflate AUC by making events easier to predict
   from recent history features — partly inflating the ARM 3 edge artificially.

4. **Implicit multiple testing:** 24 planetary features across multiple event classes
   means many implicit tests; FWER/FDR correction was not applied.

5. **Label quality:** Historical event labels are human-curated, introducing
   selection bias that interacts with both history and planetary features in
   unknown ways.

### Verdict

> Historical event patterns have **strong predictive power** for event occurrence
> (+0.40 AUC over baseline). Planetary features add a **small, direction-consistent
> signal** (+0.006 AUC) that survives bootstrap resampling but not permutation
> testing. The result is **intriguing but not conclusive.** A larger, pre-registered
> dataset would be needed to make a stronger claim.

---

## Phase 4 — Narration Model

Fine-tuned **Qwen2.5-0.5B-Instruct** with QLoRA on 148 curated historical event
narration examples covering pandemics, geopolitical revolutions, financial crises,
scientific milestones, and natural disasters.

- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Training:** 10 epochs, batch size 1 + gradient accumulation 8, fp16, RTX 3050 6GB
- **Final loss:** 0.0449 | Token accuracy: 98.5%
- **LoRA adapter:** `narration_model/lora_adapter/` (adapter weights only, ~40MB)

### Output Format

```
[PLANETARY READING]
Sun in Pisces, Moon in Virgo, Mercury in Aquarius, Venus in Taurus,
Mars in Capricorn, Jupiter in Capricorn, Saturn in Capricorn,
Rahu in Gemini, Ketu in Sagittarius.

[CAUSAL CHAIN — Newton's 3rd Law]
Global air connectivity, delayed initial reporting, lack of pre-existing
immunity to SARS-CoV-2, and vulnerable supply chains created structural
susceptibility to rapid global spread.

[BUTTERFLY EFFECT]
Local zoonotic transmission spillover in Wuhan, amplified exponentially
via international aviation hubs before containment protocols were enacted.

[HISTORICAL PATTERN MATCH]
1918 H1N1 Spanish Flu and 2003 SARS outbreak. Both coincided with major
Saturn hard aspects to outer planets.

[ORRERY PREDICTION / ANALYSIS]
Event Type: Epidemic Outbreak.
High probability (0.92) of global supply chain disruption, widespread
lockdown mandates, economic contraction, and rapid acceleration of
remote-work technology adoption over the following 12–24 months.
```

---

## Repo Structure

```
ORRERY/
├── README.md
├── requirements.txt
├── run_all.py                          # Run Phases 0–3 end-to-end
├── ORRERY_full_pipeline.ipynb          # VS Code interactive notebook
├── src/
│   ├── prep_data.py                    # Phase 0 — Data cleaning & splitting
│   ├── train_arm2_history.py           # Phase 1 — ARM 2 XGBoost
│   ├── train_arm3_planets.py           # Phase 2 — ARM 3 XGBoost
│   ├── compare_arms.py                 # Phase 3 — Stats + all figures
│   ├── make_auc_figure.py              # Standalone AUC comparison figure
│   ├── finetune_narration.py           # Phase 4 — QLoRA training
│   ├── generate_narrations.py          # Phase 4 — Inference
│   └── build_rich_narration_dataset.py # Build narration training JSONL
├── data/
│   └── meta.json                       # Dataset metadata & feature lists
├── models/
│   ├── arm2_feature_importance.csv
│   ├── arm3_feature_importance.csv
│   ├── metrics_all.json
│   └── stats_report.json               # Bootstrap & permutation results
├── figures/                            # 14 research figures (PNG)
│   ├── auc_comparison.png              # ← Main result figure
│   ├── 00_master_dashboard.png
│   └── ...
├── narration_model/
│   ├── lora_adapter/                   # Fine-tuned LoRA weights
│   └── sample_narrations.json          # 5 sample outputs
└── datasets/
    └── prepared/
        ├── orrery_features_dataset.csv # Input features (planet signs + history)
        ├── training_data.jsonl         # 148 narration training examples
        └── preference_pairs.jsonl
```

---

## Quickstart

```bash
# 1. Install dependencies (CPU-only for Phases 0–3)
pip install -r requirements.txt

# 2. Run the full analytics pipeline (Phases 0–3)
python run_all.py

# 3. Generate standalone AUC figure
python src/make_auc_figure.py

# 4. Run narration inference (requires fine-tuned adapter in narration_model/lora_adapter/)
python src/generate_narrations.py

# 5. Re-run fine-tuning (requires GPU, ~15 min on RTX 3050 6GB)
python src/finetune_narration.py
```

---

## Dataset Sources

Events sourced and merged from:
- Broad historical and global events (Britannica, institutional archives)
- Epidemics and pandemics (World Health Organization records)
- Financial and market history (FRED, market databases)
- Government transitions and geopolitical events
- Natural disaster records (USGS, NOAA)
- Space exploration milestones
- Technology milestone records

Planetary ephemeris computed via `pyswisseph` (Swiss Ephemeris v2.10),
sidereal zodiac, Lahiri ayanamsa.
