# AI Agent Instructions: Rewrite Chapter 4 (`Experimental Evaluation`)

You are an academic editor rewriting **Chapter 4 (`Experimental Evaluation`)** of Ruben Kaya Seitz's bachelor thesis: *"Preventing Representation Collapse in Deep Forward-Only Architectures: An Analysis of Residual Cascade Targets to Address Lazy-Depth in Forward-Only Neural Networks"*.

Your goal is to rewrite Chapter 4 so that it presents a **scientifically honest, crisp, and defensible research narrative** that accurately reflects the newly updated experimental results in `thesis_2.pdf`—especially the crucial finding from the RGL ablations.

---

## 1. The Core Scientific Truth (Do NOT Hide or Spin This)

The thesis now includes:
1. **Mini-batch `Adam-Base` ($B=32$)** (outlier seeds eliminated; mean nRMSE `0.386`).
2. **No-validation-holdout RGL** (all methods train on the full 80% training portion; `n_fit` is matched).
3. **Two RGL ablations** (`RGL-NoRes`, `RGL-NoSkip`).
4. **Budget-aware reporting** (Table 4.7: GFLOPs, update count, inference kFLOPs, state size, peak heap).

### Key Empirical Findings to Anchor the Entire Chapter
- **Basic FF mechanism test (`FF-Base` $\rightarrow$ `FF-RCT`):** Adding input skip connections + residual cascade targets *alone* lowers MSE by **21%** (geometric mean ratio `0.79`, median `0.80`, better on **12/14** targets; >20% margin on 7 targets). This is the clean, valid causal evidence for the two principles.
- **Big jump to `RGL` (`FF-RCT` $\rightarrow$ `RGL`):** MSE drops by **47%** further (ratio `0.53`, better on `11/14`; `FF-Base` $\rightarrow$ `RGL` is `0.42`, mean nRMSE `0.568` $\rightarrow$ `0.417`).
- **Crucial Ablation Result (Falsifying the Naive RGL Claim):**
  - **`RGL` $\rightarrow$ `RGL-NoRes`:** Geometric mean MSE ratio **`0.82`** (median `0.87`), better on **11/14** targets! Mean nRMSE drops from `0.417` to **`0.389`**, essentially matching `Adam-Base` (`0.386`, ratio `1.09`, **93%** logarithmic gap closed!). Removing residual targets improves **5 targets beyond the 20% margin** (Machine Tool Wear `0.46`, UJIIndoorLoc lat. `0.50` / long. `0.49`, Concrete `0.78`, heating load `0.79`), and hurts beyond margin only on Auto MPG (`1.48`).
  - **`RGL` $\rightarrow$ `RGL-NoSkip`:** Geometric mean MSE ratio **`0.99`** (median `1.00`), better on **7/14** targets (better >margin on cooling, heating, Concrete; worse >margin on Auto MPG `1.50`, UJIIndoorLoc long. `1.92`).
  - **What this means:** Inside `RGL`, the massive gain over `FF-RCT` is **NOT** driven by residual cascade targets or input skip connections (`FF-RCT` $\rightarrow$ `RGL-NoRes` is `0.44`; `FF-RCT` $\rightarrow$ `RGL-NoSkip` is `0.53`). It is driven by the **non-ablated components** (candidate-grid scoring, Gaussian population code $K=16$, LayerNorm, softmax cross-entropy, Adam).
- **Budget-aware reality (Table 4.7):**
  - Default `RGL` is **Pareto-dominated inside its own family**: `RGL-NoRes` achieves *lower* error (`0.324` vs `0.338` median nRMSE) with **~19% fewer training FLOPs** (`35.4` vs `41.2` GFLOPs) and identical inference cost (`173.6` kFLOPs). `RGL-NoSkip` matches error at `34.0` GFLOPs.
  - Relative to `Adam-Base` (`0.306` median nRMSE, `12.5` GFLOPs, `6.7` kFLOPs inference), no FF variant is on the global compute–accuracy frontier.
- **Lazy depth & effective rank (Table 4.6, Figures 4.1–4.4):**
  - `L3/L1` median effective rank increases monotonically: `FF-Base` `0.28` $\rightarrow$ `FF-RCT` `0.56` $\rightarrow$ `RGL` `0.94`.
  - **Critical nuance:** `Adam-Base` also shows a dropping effective rank (`12.07` $\rightarrow$ `8.76` $\rightarrow$ `5.31`, ratio `0.44`), yet has **no lazy depth** (median `MSE(1)/MSE(L) = 2.16`). Therefore, **low/shrinking effective rank alone does not cause or predict lazy depth**.

---

## 2. Hard Rules & Tone Constraints for the Agent

1. **DO NOT say** *"residual cascade targets and input skip connections are for sure only helpful for basic forward-only networks."* That overclaims beyond the tested scope (3 layers, small tabular datasets, 1 architecture).
2. **DO say** that the two principles *consistently help the basic scalar-error FF baseline (`FF-Base` $\rightarrow$ `FF-RCT`), but do not yield a net accuracy gain inside the candidate-scoring `RGL`*.
3. **DO NOT spin or bury `RGL-NoRes`.** Highlight it cleanly as a strong, informative **negative ablation result** that separates the thesis's two findings: (a) residual cascade targets + skip connections work in basic FF, and (b) candidate-grid contrastive scoring carries the bulk of `RGL`'s accuracy.
4. **Preserve every exact number from `thesis_2.pdf`** (do not invent numbers).
5. **Flag stale cross-chapter numbers** if you notice mismatches (for example, Chapter 5 still has old numbers like `0.78`, `0.40`, `0.51`, `1.15`, `86%` that must be flagged in a short note at the end for the author to sync).

---

## 3. Specific Section-by-Section Rewrite Plan for Chapter 4

### Chapter 4 Opening & Research Questions
- Frame the five research questions tightly around **evidence, not confirmation bias**.
- Change Question 2 phrasing slightly so it reads naturally for a neutral test:
  > *"2. Do residual cascade targets and input skip connections remain necessary for predictive performance inside the RGL, as tested by single-component ablations (Section 4.2.1)?"*
- In **Purpose of the experiments**, explicitly separate the **two roles** of the FF methods:
  - `FF-Base` $\rightarrow$ `FF-RCT`: clean minimal test of the two principles.
  - `RGL` + ablations (`RGL-NoRes`, `RGL-NoSkip`): tests whether those principles still drive performance once candidate-grid scoring, population coding, LayerNorm, and Adam are introduced.

### Section 4.1 (`Experimental Settings`)
- Keep **4.1.1 (Datasets)** and **4.1.2 (Compared Methods)** concise and accurate.
- In **4.1.3 (Protocol and Metrics)**, emphasize clearly:
  - Mini-batch $B=32$ is matched between `Adam-Base` and `RGL` (eliminating batch-size variance confounds).
  - No validation holdout is used anywhere (`n_fit` is matched across all methods).
  - Define the 20% MSE margin clearly before Section 4.2.

### Section 4.2.1 (`Predictive Performance`)
Reorganize for maximum clarity and scientific punch:
1. **Minimal Principle Test (`FF-Base` $\rightarrow$ `FF-RCT`):** Lead with the clean positive result (`0.79` MSE ratio, `12/14` targets). Explicitly state that *all causal evidence for the two principles rests on this pair*.
2. **Step to Candidate Scoring (`FF-RCT` $\rightarrow$ `RGL`):** State plainly that error drops sharply (`0.53` MSE ratio; `0.42` vs `FF-Base`), strongest on deterministic/smooth targets and vanishing on noise-dominated ones.
3. **Ablation Surprise (`RGL` vs `RGL-NoRes` vs `RGL-NoSkip`):** Make this a **standout analytical subsection/paragraph**:
   - Report `RGL-NoRes` (`0.82`, `11/14`, mean nRMSE `0.389`, 93% gap closed vs `Adam-Base`) and `RGL-NoSkip` (`0.99`, `7/14`) prominently.
   - Analyze *where* `RGL-NoRes` wins most (high-dimensional datasets: Machine Tool Wear `0.46`, UJIIndoorLoc `0.49`/`0.50`, plus Concrete `0.78`, heating `0.79`) vs. where it loses (Auto MPG `1.48`).
   - Offer **two clearly labeled hypotheses** (not proven facts):
     1. *Implicit redundancy:* Candidate-grid cross-entropy is already a proper scoring rule; each layer learns a full regressor of `y`, so averaging them acts as a low-variance ensemble without noisy moving residual targets.
     2. *Target stationarity:* `RGL-NoRes` targets fixed `y`, whereas `RGL` targets a moving residual whose distribution shifts every epoch.
   - Note the remaining confound: `RGL-NoRes` uses the **mean** instead of the **sum** of layer predictions.
4. **Comparison with Mini-Batch `Adam-Base`:** Note that $B=32$ eliminated the extreme outlier seeds (e.g., Machine Tool Wear `0.13–0.14`, UJIIndoorLoc lat. `0.24–0.38`), giving a fair, stable reference (`0.386` mean nRMSE vs `0.417` for `RGL` and `0.389` for `RGL-NoRes`).

### Section 4.2.2 (`Lazy Depth and Dimensional Collapse`)
- Keep the strong empirical description of `L3/L1` effective rank (`0.28` $\rightarrow$ `0.56` $\rightarrow$ `0.94`) and `MSE(1)/MSE(L)` (`0.88` $\rightarrow$ `1.04` $\rightarrow$ `1.06`, vs `2.16` for `Adam-Base`).
- **Sharpen the theoretical nuance:** Emphasize that `Adam-Base` proves **dimensional collapse and lazy depth are separable** (`L3/L1 = 0.44` with *no* lazy depth, `MSE(1)/MSE(L) = 2.16`), because global gradients couple upstream and downstream weights.
- Explicitly note that **no layer-wise/spectral metrics were recorded for `RGL-NoRes` and `RGL-NoSkip`**, so the chapter does not claim whether rank stays high without residual targets.

### Section 4.2.3 (`Computational Cost and Budget-Aware Analysis`)
- Present Table 4.7 as a **clean Pareto analysis**:
  - **Global frontier:** `Adam-Base` dominates every FF variant (`0.306` median nRMSE at `12.5` GFLOPs and `6.7` kFLOPs inference).
  - **FF-family frontier:** `FF-Base` (cheapest) $\rightarrow$ `FF-RCT` (+22% FLOPs, −21% MSE) $\rightarrow$ `RGL-NoRes` (lowest error at `35.4` GFLOPs).
  - State plainly that **default `RGL` is dominated by `RGL-NoRes`** (`+19%` more training FLOPs for higher error) and that the ~25× inference overhead (`173.6` kFLOPs) is the primary practical bottleneck of candidate scoring.

### Section 4.3 (`Comparison with FFR`)
- Keep the balanced protocol critique (Appliances Energy within split noise; Machine Tool Wear random split of dependent tool segments; UJIIndoorLoc lookup vs. cross-session validation).
- **Connect directly to the new ablation:** Highlight that `RGL-NoRes` cuts the gap to FFR roughly in half on both Machine Tool Wear (`30.0` $\rightarrow$ `20.4 µm`) and UJIIndoorLoc (`0.100` $\rightarrow$ `0.071`), because **FFR also trains every layer on the full target `y`** rather than a moving residual.

### Section 4.4 (`Discussion and Limitations`)
- Structure as:
  1. **What the evidence supports** (clean 3–4 sentence summary: `FF-Base` $\rightarrow$ `FF-RCT` works; `RGL`'s big gain comes from candidate scoring, not cascade/skip; `RGL-NoRes` nearly ties `Adam-Base`; rank does not explain lazy depth alone).
  2. **Why the default RGL was kept in the thesis** (conceptual alignment with Chapter 3's additive decomposition, not superior empirical error).
  3. **Tight, non-redundant Limitations bullet list** (5 seeds, no val-based early stopping, non-ablated `RGL` internals + mean-vs-sum output rule, asymmetric learning rules `FF-Base`/`FF-RCT` vs `Adam`, missing ablation spectra, scope = 3 layers & small tabular datasets, FFR published-only comparison).

---

## 4. Data Integrity Check (Fix Before Rendering Final PDF)
While rewriting Chapter 4, inspect **Table 4.3** and **Table 4.5** in `thesis_2.pdf` for any column/cell formatting swaps (e.g., where `nRMSE` and `MAE` appear swapped on rows like California Housing `FF-RCT`, Concrete `FF-RCT`/`FF-RGL`, Airfoil `FF-Base`, Diabetes `FF-RGL`, Energy Eff. heating `FF-RGL`, Bike Sharing `FF-RGL`, Machine Tool Wear `FF-RGL`, UJIIndoorLoc `FF-RGL`, and the `Mean` row of `Adam-Base`). **Always verify every cell against the raw CSV/JSON results** before finalizing the LaTeX tables.