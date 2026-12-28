# AI Agent Instructions: Restructure Thesis into Two Clean Contributions (Chapter 2, Chapter 3, Chapter 4)

## Goal
Restructure the thesis argumentation across `@latex/tex/chapters/chapter2.tex`, `@latex/tex/chapters/chapter3.tex`, and `@latex/tex/chapters/chapter4.tex` so that **Contribution A** and **Contribution B** are presented as two distinct, complementary remedies addressing the same core problem (*lazy depth and dimensional collapse in greedy forward-only regression*), and **Chapter 4** evaluates both remedies individually, combined (`RGL`), and via ablations (`RGL-Core`, `RGL-NoRes`, `RGL-NoSkip`).

---

## 1. The New Thesis Framing (Two Distinct Contributions)

* **Shared Problem (Intro & Ch. 2 Problem Statement):** Standard scalar-error Forward-Forward (`FF-Base`) suffers from lazy depth and dimensional collapse in multi-layer tabular regression because greedy local objectives drop variance across depth.
* **Contribution A — Chapter 2 (`FF-RCT`): Structural & Target-Level Remedy**
  * *Topic:* **Residual Cascade Targets & Input Skip Connections** applied to the basic scalar-error FF baseline.
  * *Role:* A minimal, architecture-level intervention that forces deeper layers to remain informative by changing *what* each layer predicts (residuals) and *what* it sees (skip connections to raw input `x`).
* **Contribution B — Chapter 3 (`RGL-Core`): Objective-Level & Representational Remedy**
  * *Suggested Chapter 3 Topic Title:* **Candidate-Grid Contrastive Scoring with Population Coding** (or: *Distributional Local Objectives for Forward-Only Regression*).
  * *Core Idea:* Instead of asking a weak scalar-error goodness function to regress `y` directly, **replace the local learning objective itself** with a proper distributional scoring rule over a discretized grid of candidate target values, paired with Gaussian population coding ($K=16$), LayerNorm, softmax cross-entropy, and mini-batch Adam.
  * *Why this is a strong standalone contribution:* Standard FF relies on a binary positive-vs-negative goodness contrast that carries very little gradient signal for continuous regression. `RGL-Core` reframes local regression goodness as **multi-way contrastive discrimination over candidate values** using a smooth population code—turning each layer into a calibrated, standalone probabilistic regressor trained purely locally.
* **Chapter 4 (`Experimental Evaluation`): Synthesis, Combination & Ablations**
  * *Role:* Tests **Contribution A alone** (`FF-Base` $\rightarrow$ `FF-RCT`), **Contribution B alone** (`RGL-Core`), their **combination** (`RGL`), and **single-component ablations** (`RGL-NoRes`, `RGL-NoSkip`), alongside `Adam-Base` and budget-aware compute/rank analyses.

---

## 2. Specific Editing Instructions by File

### A. `@latex/tex/chapters/chapter2.tex` (Contribution A: `FF-RCT`)
* Keep Chapter 2 self-contained as **Contribution A**: diagnosing lazy depth in scalar-error `FF-Base` and introducing **input skip connections** + **residual cascade targets** (`FF-RCT`).
* Do not treat Chapter 2 as merely a "rough draft" of Chapter 3. It is a complete, minimal mechanism contribution.

### B. `@latex/tex/chapters/chapter3.tex` (Contribution B: `RGL-Core`)
* **Strip out** all descriptions of *residual cascade targets* and *input skip connections* as core design requirements of Chapter 3.
* **Reframe Chapter 3** exclusively around **`RGL-Core`**—the candidate-grid contrastive scoring method without input skips or residual targets.
* Emphasize the **three pillars of Contribution B**:
  1. **Gaussian Population Coding ($K=16$):** Encoding continuous scalar targets `y` into smooth, distributed representations so local layers have a richer target geometry than a single scalar.
  2. **Candidate-Grid Contrastive Scoring (Softmax Cross-Entropy):** Evaluating a discrete grid of candidate target values per layer and training each layer with cross-entropy to distinguish the true target from competing candidates (a proper scoring rule).
  3. **Representation Stabilization & Optimization (LayerNorm + Mini-Batch Adam):** Keeping local activations well-conditioned across layers without requiring global backpropagation.
* Keep the **forward pass / prediction rule** aligned with `RGL-Core` (layers predict the full target `y`, aggregated by mean or final layer as implemented in code—verify exact formula in code before writing).
* Add a brief 2–3 sentence **bridge note at the end of Chapter 3** stating: *"In Chapter 4, we evaluate `RGL-Core` on its own and test whether combining it with Contribution A's residual cascade targets and input skip connections (yielding the combined `RGL` variant) provides complementary gains."*

### C. `@latex/tex/chapters/chapter4.tex` (Combined Evaluation & Ablations)
* Update method taxonomy and tables to include **`RGL-Core`** cleanly alongside `FF-Base`, `FF-RCT`, `RGL` (Contribution A + B combined), `RGL-NoRes`, `RGL-NoSkip`, and `Adam-Base`.
* Structure the empirical narrative around **four crisp questions**:
  1. **Does Contribution A work alone?** (`FF-Base` $\rightarrow$ `FF-RCT`: clean minimal test of residual cascades + skip connections).
  2. **Does Contribution B work alone?** (`FF-Base` $\rightarrow$ `RGL-Core`: clean test of candidate-grid contrastive scoring + population coding).
  3. **Do Contributions A and B complement each other when combined?** (`RGL-Core` vs. `RGL-NoRes` vs. `RGL-NoSkip` vs. `RGL`: the ablation test).
  4. **How do both remedies compare to `Adam-Base` in accuracy, effective rank, lazy depth, and compute/memory budget?**
* **Tone & Honesty Rule:** Do not hide or spin negative ablation results. State clearly that Contribution A helps the basic scalar-error FF baseline, while inside the candidate-scoring architecture, `RGL-Core` (and `RGL-NoRes`) carry the bulk of the accuracy gain—showing that the two remedies act as **substitutes rather than complements** at this depth and dataset scale.

---

## 3. Consistency Checks Before Finishing
* Make sure **Introduction / Chapter 1** and **Conclusion / Chapter 5** reflect the new two-contribution framing (`Contribution A = FF-RCT`, `Contribution B = RGL-Core`, `Combined = RGL`).
* Ensure no lingering text in Chapter 3 refers to "residual targets" or "skip connections" as part of `RGL-Core`.
* Verify every metric and table cell against the raw experiment logs (especially `RGL-Core` results once added).