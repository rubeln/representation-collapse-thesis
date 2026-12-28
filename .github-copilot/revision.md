# AI Agent Instructions: Shorten Thesis from 119 Pages to 60–65 Total Pages

## Target Page Budget

Current draft length: **119 total PDF pages** (23 front matter + 78 body + 18 back matter).
**Primary target: 60–65 total PDF pages** (including front and back matter).

| Section | Current Pages | Target Pages | Delta | Primary Levers |
| :--- | ---: | ---: | ---: | :--- |
| Front matter | 23 pp (`i–xxiii`) | **11 pp** | −12 pp | Cut generic symbols from 9-page List of Symbols; shorten ToC/LoF/LoT |
| Ch. 1: Introduction | 8 pp | **4 pp** | −4 pp | Cut repetition, meta-text, and redundant notation overview |
| Ch. 2: Contribution A (`FF-RCT`) | 17 pp | **9 pp** | −8 pp | Trim textbook prose, repeated caveats, and redundant transitions |
| Ch. 3: Contribution B (`RGL-Core`) | 28 pp | **11 pp** | −17 pp | Remove cascade/skip text, toy examples, extra figures, and repeated disclaimers |
| Ch. 4: Experiments & Ablations | 22 pp | **17 pp** | −5 pp | Keep all core tables/results; stop narrating table cells; tighten FFR prose |
| Ch. 5: Conclusion | 3 pp | **2 pp** | −1 pp | Merge 5.1 into 5.2; tighten Outlook to concise bullets |
| Bibliography | 7 pp | **6 pp** | −1 pp | Tighter bibliography spacing |
| Appendix A (Math Operators) | 8 pp | **0 pp (DELETE)** | −8 pp | Remove textbook math definitions; define `erank` and `Q_α` inline |
| Appendix B (Extra Tables) | 3 pp | **2 pp** | −1 pp | Compact layout for Tables B.1–B.2 |
| **Total PDF** | **119 pp** | **62 pp** | **−57 pp** | *(Body alone: 78 pp → 43 pp)* |

> **Alternative note:** If TH Mannheim counts *body pages only* (excluding front/back matter) and allows 60–65 body pages, you can relax the body targets to: Ch. 1 = 6 pp, Ch. 2 = 13 pp, Ch. 3 = 19 pp, Ch. 4 = 19 pp, Ch. 5 = 2 pp (**59 body pp**). Still delete Appendix A and shrink the List of Symbols.

---

## Global Editing Rules (Apply Everywhere)

1. **Preserve every technical fact, equation, and empirical number.** Do NOT drop experimental findings, negative results, or core mathematical proofs. Cut *redundancy, textbook hand-holding, and meta-commentary*.
2. **State each caveat ONCE.** Currently, disclaimers like *"no validation selection"*, *"fixed number of epochs"*, *"this is plausible, not proven"*, and *"small tabular datasets of 3 layers"* are repeated 4–6 times across Chapters 1–5. State each once where it belongs and refer back concisely if needed.
3. **Never narrate what a table or figure already shows.** Keep prose focused on the *takeaway, pattern, and interpretation*—not reading rows aloud.
4. **Use compact LaTeX layout tweaks (without hurting readability):**
   - Use short captions for lists: `\caption[Short caption for LoF/LoT]{Full caption.}`
   - Set `\setcounter{tocdepth}{2}` so subsubsections don't bloat the Contents.
   - Pair related figures side-by-side with `subfigure` / `minipage`.
   - Use tighter `\itemsep` in lists and the bibliography.
   - Prefer crisp paragraphs (4–6 lines) over sprawling 15-line blocks.

---

## Chapter-by-Chapter Cutting Instructions

### Front Matter (23 pp → 11 pp)
- **Title / Metadata / Declarations (3 pp → 3 pp):** Keep as required by TH Mannheim.
- **Abstract & Zusammenfassung (2 pp → 2 pp, or tight 1.5 pp):** Keep both languages; tighten to ~200–250 words each so each fits comfortably with room to spare.
- **Contents (3 pp → 1.5–2 pp):** Set `\setcounter{tocdepth}{2}` to remove `1.6.1`-level clutter.
- **List of Abbreviations (1 pp → 0.5–1 pp):** Keep, compact layout.
- **List of Figures & List of Tables (5 pp → 2 pp):** Switch to short captions `[short title]{...}` so each entry is 1 line instead of 4–6 lines.
- **List of Symbols (9 pp → 2 pp — BIGGEST front-matter win):**
  - **DELETE** all generic Appendix A placeholders (`A, b, M, J, ψ, γ, f, g, w`) and standard textbook operators (`arg min`, `clip`, `floor`, `Cov`, `Corr`, `Var`, `std`, `exp`, `log`, `I_d`, `1`, `MSE`, `ReLU`, `softmax`, `σ`, `softplus`, `H`, `D_KL`, `||·||_2`, `||·||_F`, `rank`, `∂`).
  - **KEEP** only thesis-specific symbols (`x`, `y`, `ŷ`, `t^(l)`, `r^(l)`, `u^(l)`, `h^(l)`, `a^(l)`, `z^(l)`, `W_ctx`, `W_cand`, `v_m`, `Δ^(l)`, `M`, `K`, `χ`, `φ`, `ϖ`, `G^(l)`, `erank`, `nRMSE`, `nMAE`).

---

### Chapter 1: Introduction (8 pp → 4 pp)
- **1.1 Motivation (2 pp → 0.75 pp):** Keep the core contrast between backpropagation and forward-only learning + regression motivation. Cut general AI filler sentences.
- **1.2 Problem Statement (2 pp → 0.75 pp):** Keep the two-problem split (negative data for continuous targets; lazy depth / dimensional collapse). Cut repetition of the previewed Chapter 4 numbers—save detailed numbers for Chapter 4.
- **1.3 Contributions (2 pp → 0.75 pp):** Keep as a crisp bullet list framing **Contribution A (`FF-RCT`, Ch. 2)**, **Contribution B (`RGL-Core`, Ch. 3)**, and **Combined Evaluation & Ablations (Ch. 4)**. Move "Main findings" down to 3–4 tight sentences.
- **1.4 Scope & Delimitation (1 pp → 0.5 pp):** Condense into 5 single-line bullets (keep: small tabular setting / 3 layers, no claim of solving collapse, no causal claim for rank, coarse multi-seed variance, no hardware/biological plausibility claims).
- **1.5 Structure (1 pp → 0.25 pp):** Replace with one tight 4–5 sentence paragraph.
- **1.6 Notation & Background (4 pp → 1 pp):**
  - Cut most of **1.6.1** (redundant with List of Symbols; keep 3–4 lines on vector/matrix/layer-index conventions only).
  - Keep **1.6.2 (Forward-Forward Algorithm)** and **1.6.3 (L2 Normalization)** crisp with Eq. (1.1)–(1.3).

---

### Chapter 2: Limitations & Contribution A — `FF-RCT` (17 pp → 9 pp)
- **2.1.1 From Classification to Regression (2 pp → 1 pp):** Compress the three binning drawbacks (precision loss, ordinality loss, no extrapolation) into one tight paragraph or 3 concise bullets. Cut repeated examples (`10.0 to 10.5`, `cat/dog/car`).
- **2.1.2 Greedy Representation Learning (4–5 pp → 2.5 pp):**
  - Place **Fig. 2.1 and Fig. 2.2 side-by-side** (saves ~1 page).
  - Cut duplicated explanations of "greedy layer-wise training" vs. "lazy depth" vs. "dimensional collapse".
  - Keep Eq. (2.1) and the Jing et al. (2022) mechanism summary crisp.
- **2.1.3 Implications for FF (3–4 pp → 1.5 pp):**
  - Keep the 3-step transfer argument and **Eq. (2.2)** rank inequality.
  - Trim repeated meta-caveats ("this is plausible, not proven") to **one** clear sentence.
- **2.2 From Greedy Objectives to Residual Boosting (3 pp → 1.25 pp):**
  - Condense **2.2.1** (3 requirements) and **2.2.2** (boosting) into compact paragraphs.
  - Shorten **2.2.3** (DFA, TP, EBMs, Cascade-Correlation, local layer-wise learning) to 2–3 sentences per method, plus 1 concise mention each for **Lorberbom et al. (2024)**, **PEPITA (2022)**, and **FOTON (2025)**.
- **2.3 Counteracting Lazy Depth (7 pp → 2.75 pp):**
  - Keep **Eq. (2.3)–(2.7)** for residual cascade targets and **Eq. (2.8)–(2.9)** for input skip connections.
  - Trim narrative filler around each equation by ~40%; delete repeated "the argument requires..." restatements after you state the assumption once.
  - Close Chapter 2 cleanly as **Contribution A (`FF-RCT`)**—do not tease Chapter 3 as merely "optimizing Chapter 2".

---

### Chapter 3: Contribution B — `RGL-Core` (28 pp → 11 pp)
*(Biggest cut in the thesis! Also aligns with the new two-contribution structure.)*

- **REMOVE all residual-cascade and input-skip content** from Chapter 3 (those belong exclusively to Chapter 2 and the combined `RGL` experiment in Chapter 4):
  - Simplify **Fig. 3.1** to show `RGL-Core` only (no residual targets `t^(l)`, no input skip arrows).
  - Cut **Sec. 3.2.2** input skip connection derivation (replace with a 2-line definition `u^(1) = x`, `u^(l) = h^(l-1)`).
  - Cut **Sec. 3.4.2** residual cascade construction entirely.
- **Ch. 3 Intro & Overview (3 pp → 0.75 pp):** Cut paragraphs repeating Chapter 2; jump directly into the `RGL-Core` idea and a compact **Fig. 3.1**.
- **3.1 Data, Candidates and Contrast (7 pp → 2.5 pp):**
  - **Fig. 3.2** (70/10/20 split diagram): **DELETE** (a 1-sentence description suffices, especially if matching `n_fit` with no val holdout).
  - Trim standardization & missing-value textbook text to 1 short paragraph.
  - Keep **Eq. (3.1)–(3.4)** (quantile range, equidistant grid, one-hot target, `Δ/2` bound).
  - Delete verbose walkthrough of the toy `M=7, t=2.3` example if **Fig. 3.3** is kept (or keep the 2-line caption and cut prose).
  - Trim the "Relation to discretization" essay to 1 tight paragraph.
- **3.2 Structure of a Layer (6 pp → 2.25 pp):**
  - **KEEP** the convexity proof (**Eq. 3.5**) — it is one of the strongest proofs in the thesis. Tighten surrounding prose slightly.
  - **KEEP** Gaussian population coding (**Eq. 3.6**) and **Fig. 3.4** (shrink height). **DELETE** the half-page `K=5` worked numerical example.
  - **KEEP** pre-activation factorization & goodness (**Eq. 3.8–3.9**) and candidate-free hand-over (**Eq. 3.10**). Trim the "choice of representation" discussion to 1 short paragraph.
- **3.3 Local Training of a Layer (10 pp → 3.5 pp):**
  - **KEEP** softmax cross-entropy & symmetric loss (**Eq. 3.11–3.13**) and explicitly credit **SymBa** (Lee & Song, 2023).
  - **CONSOLIDATE figures:**
    - **DELETE Fig. 3.6** (threshold vs. symmetric loss) and **Fig. 3.7** (softmax temperature) — standard ML basics; explain in 2 sentences (or shrink both into one tiny 2-panel figure if strongly desired).
    - **DELETE Fig. 3.8** (gradient bar plot) — redundant with Eq. (3.16)–(3.17).
    - Keep **Fig. 3.5** (learning progression across epochs) at compact height, or combine with **Fig. 3.4**.
  - **KEEP** KL proper-scoring-rule proof (**Eq. 3.14**) and local gradient derivation (**Eq. 3.15–3.18**), fixing the `∂l_i/∂G_{i,m}` typo in Eq. (3.16).
  - **CUT** the repeated FLOP estimate paragraph in 3.3.3 (belongs in Chapter 4's cost table).
  - Tighten **3.3.4 Optimization** to 1 crisp paragraph (He init, Adam, `B=32`, fixed epochs—state "no validation selection" once here).
- **3.4 Readout, Training Loop & Inference (5 pp → 1.5–2 pp):**
  - Keep readout equation (**Eq. 3.19**) and efficient matrix-factorization note (3 lines).
  - Replace the verbose prose of **3.4.3** with one compact **Algorithm box** (`algorithmic` / `algorithm2e`, ~12 lines).
  - Shorten **3.4.4 Inference** to 1 short paragraph with the aggregation rule of `RGL-Core` (and add the 2-sentence bridge to Chapter 4).

---

### Chapter 4: Experimental Evaluation & Ablations (22 pp → 17 pp)
*(Protect rigor here! Trim prose bloat, NOT evidence.)*

- **Ch. 4 Intro (2 pp → 0.5 pp):** Cut paragraphs repeating Chapter 1 and Section 4.1. List the 4 research questions crisply.
- **4.1 Experimental Settings (6 pp → 3.5 pp):**
  - Keep **Table 4.1** (datasets) and **Table 4.2** (methods, updated with `RGL-Core`, `RGL-NoRes`, `RGL-NoSkip`, mini-batch `Adam-Base`).
  - Condense **UJIIndoorLoc** text to 1 tight paragraph.
  - In **4.1.3**, delete standard textbook equations for RMSE/MAE if short inline formulas suffice; keep the geometric-mean MSE ratio formula and the 20% margin definition clearly.
- **4.2 Results (9 pp → 7.5 pp):**
  - **KEEP all core tables and figures:** main error table (**Table 4.3** — regenerated with no swapped columns!), pairwise MSE/ablation table (**Table 4.4**), `erank` table (**Table 4.5**), budget-aware cost table (**Table 4.6**).
  - **Cut prose that just reads numbers aloud.** Keep only key ratios, anomalies, and scientific interpretations (especially the `RGL-Core` / `RGL-NoRes` / `RGL-NoSkip` ablation insight).
  - Place **Fig. 4.1 and Fig. 4.2** tightly on one page (or shrink figure margins). Keep **Fig. 4.3** and **Fig. 4.4** compact.
- **4.3 Comparison with FFR (7 pp → 4 pp):**
  - Keep **Table 4.7** (reconciling `0.234` vs `0.237` and UJI combined RMSE).
  - Condense **4.3.1–4.3.4** by eliminating repetition across subsections. Present the three dataset protocol mismatches (*Appliances Energy*, *Machine Tool Wear*, *UJIIndoorLoc*) as 3 crisp, sharp paragraphs or bullets—no repeating the same caveat in 3 different subsections.
- **4.4 Discussion & Limitations (2 pp → 1.5 pp):**
  - Tight synthesis paragraph + crisp bullet list of remaining limitations (no re-summarizing every table).

---

### Chapter 5: Conclusion (3 pp → 2 pp)
- **Merge 5.1 (FFR summary)** as a 3-sentence paragraph inside **5.2 (Conclusion)** (saves ~0.5–0.75 pp).
- Keep **5.2** to one tight summary of the empirical findings (Contribution A alone, Contribution B alone, their combination/ablations, rank vs. lazy depth, compute trade-off).
- Tighten **5.3 Outlook** to 4–5 crisp bullet points.

---

### Back Matter (18 pp → 7–8 pp)
- **Bibliography (7 pp → 6 pp):** Reduce item spacing (`\setlength{\itemsep}{1pt}` / slightly smaller font if permitted by TH template). Keep all citations accurate.
- **Appendix A: Mathematical Functions and Operators (8 pp → 0 pp — DELETE ENTIRELY):**
  - Standard math definitions (transpose, Hadamard product, `L2`/`Frobenius` norm, eigendecomposition, SVD, `ReLU`, `softmax`, mean, variance, covariance, entropy, KL divergence, chain rule, convexity) do not belong in a Computer Science B.Sc. thesis.
  - Move only the 2 non-obvious definitions (`erank` and linear-interpolated empirical quantile `Q_α`) to brief 1–2 line definitions/footnotes where first used in the main text.
- **Appendix B: Additional Tables (3 pp → 1–2 pp):**
  - Fit **Table B.1** and **Table B.2** tightly onto 1–2 pages with `\small` or `\footnotesize` and 2-line captions. Fix Table B.2's caption (*"after ReLU (before layer normalization)"*).

---

## Verification Checklist After Shortening
- [ ] Total PDF page count is **60–65 pages** (or body count is 59–65 pages if using the alternative budget).
- [ ] No dangling `\ref{}` links remain (especially to deleted Appendix A sections or removed figures like Fig. 3.2, 3.6, 3.7, 3.8).
- [ ] All core math remains intact: Eq. (2.2), (2.8)–(2.9), (3.5), (3.6), (3.8)–(3.19).
- [ ] Every number in Tables 4.3–4.7 and prose matches raw experiment logs.
- [ ] All Chapter 3 references to residual targets / skip connections are cleanly moved out to Chapters 2 and 4.