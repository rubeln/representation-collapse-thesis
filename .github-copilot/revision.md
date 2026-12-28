# AI Agent Instructions: Shorten Thesis Body from 78 Pages to 60–65 Pages

## Target Page Budget (Body Chapters 1–5 Only)

Current body length: **78 pages** (front and back matter are excluded from this count).
**Target body length: 60–65 pages** (aim for **~60–62 pp**, leaving 3–5 pp of headroom for new ablation tables/figures in Chapter 4).

| Chapter | Current Body Pages | Target Body Pages | Delta | Primary Levers |
| --- | --- | --- | --- | --- |
| Ch. 1: Introduction | 8 pp (`1–8`) | **6 pp** | −2 pp | Trim repeated previews and overlap in 1.6.1 notation |
| Ch. 2: Contribution A (`FF-RCT`) | 17 pp (`9–25`) | **13 pp** | −4 pp | Pair Fig. 2.1/2.2; trim repeated caveats and textbook prose |
| Ch. 3: Contribution B (`RGL-Core`) | 28 pp (`26–53`) | **19 pp** | −9 pp | Remove cascade/skip content, repeated disclaimers, and toy walkthroughs |
| Ch. 4: Experiments & Ablations | 22 pp (`54–75`) | **20 pp** | −2 pp | Trim prose repetition & tighten FFR section (room left for `RGL-Core`/ablations) |
| Ch. 5: Conclusion | 3 pp (`76–78`) | **2 pp** | −1 pp | Merge 5.1 into 5.2; keep 5.3 Outlook concise |
| **Total Body (Ch. 1–5)** | **78 pp** | **60 pp** | **−18 pp** | *(Natural LaTeX float slack lands at **60–65 pp**)* |

*Note on Front & Back Matter (optional cleanup, does not count toward the 60–65 body limit):* You can keep the front/back matter as required by TH Mannheim, though trimming the 9-page List of Symbols to thesis-specific notation only and shortening/removing standard textbook definitions in Appendix A (`8 pp`) is still recommended for polish.

---

## Global Editing Rules (Apply Everywhere)

1. **Preserve every core proof, equation, empirical table, and negative result.** Cut *redundancy, repeated disclaimers, and meta-commentary*—not scientific substance.
2. **State each caveat ONCE.** Disclaimers like *"no validation selection"*, *"fixed number of epochs"*, *"this is plausible, not proven"*, and *"small tabular datasets of 3 layers"* currently repeat 4–6 times across Chapters 1–5. State each once in its proper place and refer back briefly if needed.
3. **Avoid narrating tables and figures cell-by-cell.** Use prose to highlight patterns, ratios, anomalies, and interpretations.
4. **Apply light layout tightening (keep standard font/spacing):**
* Pair related figures side-by-side (`subfigure` / `minipage`) where readable.
* Keep paragraphs focused (5–8 lines max) and trim filler transition sentences (*"In the preceding section we saw... In the following section we will..."*).



---

## Chapter-by-Chapter Cutting Instructions

### Chapter 1: Introduction (8 pp → 6 pp, save 2 pp)

* **1.1 Motivation (2 pp → 1.5 pp):** Keep the backpropagation vs. forward-only framing and tabular regression motivation; cut general background filler.
* **1.2 Problem Statement (2 pp → 1.5 pp):** Keep the two-problem distinction (negative data for continuous targets; lazy depth / dimensional collapse). Avoid previewing granular Chapter 4 ratios here.
* **1.3 Contributions (2 pp → 1.25 pp):** Update to cleanly frame **Contribution A (`FF-RCT`, Ch. 2)**, **Contribution B (`RGL-Core`, Ch. 3)**, and **Combined Evaluation & Ablations (Ch. 4)**. Tighten "Main findings" to one crisp paragraph.
* **1.4 Scope & Delimitation (1 pp → 0.5 pp):** Tighten into 5 concise bullets.
* **1.5 Structure (1 pp → 0.25 pp):** Replace with one compact 4–5 sentence paragraph.
* **1.6 Notation & Background (4 pp → 1 pp–1.25 pp):**
* Trim **1.6.1** to ~0.5 page (vector/matrix/layer-index conventions only; remove overlap with the List of Symbols).
* Keep **1.6.2 (FF Algorithm)** and **1.6.3 (L2 Normalization)** intact with Eq. (1.1)–(1.3), just tighter prose.



---

### Chapter 2: Limitations & Contribution A — `FF-RCT` (17 pp → 13 pp, save 4 pp)

* **2.1.1 From Classification to Regression (2 pp → 1.25 pp):** Keep the three binning drawbacks (precision loss, ordinality loss, extrapolation), but remove repetitive everyday examples (`10.0 to 10.5`, `cat/dog/car`).
* **2.1.2 Greedy Representation Learning (4–5 pp → 3.5 pp):**
* Place **Fig. 2.1 and Fig. 2.2 side-by-side** (saves ~0.75–1 pp).
* Trim overlapping prose between the "greedy layer-wise training", "lazy depth", and "dimensional collapse" paragraphs.
* Keep Eq. (2.1) and the Jing et al. (2022) mechanism clearly explained.


* **2.1.3 Implications for FF (3–4 pp → 2.5 pp):**
* Keep the 3-step transfer argument and **Eq. (2.2)** rank inequality intact.
* State the *"plausible, not proven"* caveat **once** instead of repeating it in every paragraph.


* **2.2 From Greedy Objectives to Residual Boosting (3 pp → 2 pp):**
* Keep **2.2.1** (requirements) and **2.2.2** (boosting) tight.
* Trim **2.2.3** (alternative methods) to concise 2–3 sentence contrasts per method, leaving room for brief mentions of **Lorberbom et al. (2024)**, **PEPITA (2022)**, and **FOTON (2025)**.


* **2.3 Counteracting Lazy Depth (7 pp → 3.75 pp):**
* Keep **Eq. (2.3)–(2.7)** (residual cascade targets) and **Eq. (2.8)–(2.9)** (input skip connections) complete.
* Remove repetitive narrative restatements of the same assumptions and transition filler.
* End Chapter 2 cleanly as **Contribution A (`FF-RCT`)** rather than treating it as a rough draft of Chapter 3.



---

### Chapter 3: Contribution B — `RGL-Core` (28 pp → 19 pp, save 9 pp)

*(Biggest savings—naturally achieved by decoupling `RGL-Core` from residual cascades and skip connections and removing redundant padding.)*

* **Remove residual-cascade and input-skip content** (moved to Chapter 2 and Chapter 4's combined `RGL` evaluation):
* Simplify **Fig. 3.1** to show `RGL-Core` only.
* Shorten **Sec. 3.2.2** to a clean 2-line context definition (`u^(1) = x`, `u^(l) = h^(l-1)`).
* Remove **Sec. 3.4.2** (residual cascade construction).


* **Ch. 3 Intro & Overview (3 pp → 1.5 pp):** Cut paragraphs repeating Chapter 2; keep a crisp overview and compact **Fig. 3.1**.
* **3.1 Data, Candidates and Contrast (7 pp → 4.5 pp):**
* **Fig. 3.2** (split diagram): **DELETE** (explain the split in 2 sentences).
* Keep **Eq. (3.1)–(3.4)** (quantile range, equidistant grid, one-hot target, `Δ/2` bound) and **Fig. 3.3**.
* Cut redundant prose walking through numbers already clear from Fig. 3.3 and shorten the "Relation to discretization" discussion to 1–2 crisp paragraphs.


* **3.2 Structure of a Layer (6 pp → 4 pp):**
* **KEEP** the convexity proof (**Eq. 3.5**) in full.
* **KEEP** Gaussian population coding (**Eq. 3.6**) and **Fig. 3.4**; shorten (don't over-elaborate) the `K=5` worked numerical example.
* **KEEP** pre-activation factorization, goodness (**Eq. 3.8–3.9**), and candidate-free hand-over (**Eq. 3.10**). Tighten the hand-over mismatch discussion to one sharp paragraph.


* **3.3 Local Training of a Layer (10 pp → 6.5 pp):**
* **KEEP** softmax cross-entropy & symmetric loss (**Eq. 3.11–3.13**) and cite **SymBa** (Lee & Song, 2023).
* **Pair Fig. 3.6 and Fig. 3.7 side-by-side** (compact height) and consider **removing Fig. 3.8** (redundant with Eq. 3.16–3.17).
* **KEEP Fig. 3.5** (learning progression across epochs), **KL proper-scoring-rule proof (Eq. 3.14)**, and **local gradients (Eq. 3.15–3.18)** (fix `∂l_i/∂G_{i,m}` typo in Eq. 3.16).
* Remove the repeated FLOP estimate paragraph in **3.3.3** (it belongs in Chapter 4's cost table).
* Tighten **3.3.4 Optimization** (He init, Adam, `B=32`, fixed epochs—state *"no validation selection"* once here).


* **3.4 Readout, Training Loop & Inference (5 pp → 2.5 pp):**
* Keep readout equation (**Eq. 3.19**) and the factorization note.
* Replace the verbose prose of **3.4.3** with a single compact **Algorithm box** (~12 lines).
* Tighten **3.4.4 Inference** and close with a 2–3 sentence bridge to Chapter 4 (testing `RGL-Core` alone vs. combined with Contribution A).



---

### Chapter 4: Experimental Evaluation & Ablations (22 pp → 20 pp, save 2 pp)

*(Keep full empirical rigor; trim bloat so `RGL-Core`, ablations, and budget-aware results fit comfortably within 20–21 pp.)*

* **Ch. 4 Intro (2 pp → 1 pp):** Cut repetition of Chapter 1/Section 4.1; state the core research questions cleanly.
* **4.1 Experimental Settings (6 pp → 4.5 pp):**
* Keep **Table 4.1** (datasets) and **Table 4.2** (methods, updated with `RGL-Core`, `RGL-NoRes`, `RGL-NoSkip`, mini-batch `Adam-Base`).
* Tighten **UJIIndoorLoc** preprocessing text to one concise paragraph.
* Trim standard RMSE/MAE display equations in **4.1.3** if inline formulas suffice; keep the geometric-mean MSE ratio equation and the 20% margin definition clearly.


* **4.2 Results (9 pp → 8.5 pp):**
* **KEEP all core tables and figures** (regenerating **Table 4.3** without swapped columns, plus pairwise/ablation table **Table 4.4**, `erank` **Table 4.5**, and budget-aware cost **Table 4.6**).
* Cut prose that just narrates numbers already visible in the tables—use the freed lines for the **`RGL-Core` / `RGL-NoRes` / `RGL-NoSkip` ablation findings**.
* Put **Fig. 4.1 and Fig. 4.2** compactly on the same page where possible.


* **4.3 Comparison with FFR (7 pp → 4.5 pp):**
* Keep **Table 4.7** (reconciling `0.234` vs `0.237` and UJIIndoorLoc combined RMSE).
* Eliminate repetition across **4.3.2–4.3.4**: give each dataset (*Appliances Energy*, *Machine Tool Wear*, *UJIIndoorLoc*) one sharp paragraph/bullet explaining the protocol mismatch and connecting to `RGL-NoRes` / `RGL-Core`.


* **4.4 Discussion & Limitations (2 pp → 1.5 pp):**
* One crisp synthesis paragraph + tight bullet list of remaining limitations.



---

### Chapter 5: Conclusion (3 pp → 2 pp, save 1 pp)

* **Merge 5.1 (FFR summary)** into a concise 3–4 sentence paragraph inside **5.2 (Conclusion)**.
* Keep **5.2** tightly anchored to the empirical findings (Contribution A alone, Contribution B alone, combination/ablations, rank vs. lazy depth, compute trade-off).
* Tighten **5.3 Outlook** to 4–5 crisp bullet points.

---

## Verification Checklist After Editing

* [ ] Numbered body pages (**Ch. 1–5**) fall in **60–65 pages** (target ~60–62 pp).
* [ ] No dangling `\ref{}` links remain (e.g., to removed Fig. 3.2, Fig. 3.8, or deleted Sec. 3.4.2).
* [ ] Core equations and proofs remain intact: Eq. (2.2), (2.8)–(2.9), (3.5), (3.6), (3.8)–(3.19).
* [ ] Chapter 3 describes **`RGL-Core` only** (no residual targets or input skip connections).
* [ ] Every number in Chapter 4 tables and prose matches raw experiment logs.