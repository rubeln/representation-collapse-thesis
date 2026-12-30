# Task: Reframe the Thesis Around Hypothesis-Driven Falsification

## Role & Tone

Act as a rigorous scientific editor for a Computer Science Bachelor's thesis. Preserve the author's voice, mathematical precision, and all reported numbers/tables. Do **not** invent new experimental results, do **not** claim causal attribution inside C2 (`RGL-Core`) that the experiments do not support, and do **not** frame `RGL` as an "optimized version of `FF-RCT`."

## Core Narrative Shift

Replace any implicit or explicit framing of `RGL` as an "optimized upgrade" to `FF-RCT` with **hypothesis-driven falsification**:

1. **Two Distinct Hypotheses:**
   - **Contribution 1 (C1 — `FF-RCT`):** Structural/target-level hypothesis. Adding residual cascade targets and input skip connections to a scalar-error forward-only baseline (`FF-Base`) counteracts greedy local degradation. (This is the clean causal ablation.)
   - **Contribution 2 (C2 — `RGL-Core` / GL):** Objective-level hypothesis. Replacing the scalar-error rule with candidate-grid contrastive scoring, Gaussian population coding, LayerNorm, and mini-batch Adam (evaluated as a **bundled package**, not individually ablated) yields a much stronger local regressor.
2. **Joint Stress Test (`RGL`):**
   - `RGL` is **not** an optimized `FF-RCT`. It is an empirical test of the **additivity / complementarity hypothesis**: _do C1's structural remedies compound with C2's contrastive scoring?_
3. **Falsification as a Valid Finding:**
   - The $2 \times 2$ design (`RGL-Core`, `RGL-NoRes`, `RGL-NoSkip`, `RGL`) **falsifies** the complementarity hypothesis at depth $L=3$ on these tabular datasets: adding C1 to C2 raises geometric-mean MSE by ~21% (1.10× to 1.33× relative to `Adam-Base`), with the largest regressions on high-dimensional / smooth targets.
   - Frame this as **negative complementarity / substitution**, pointing to plausible (untested) mechanisms: non-stationary residual targets, shifting per-epoch grids, and the **mean-vs.-sum readout confound** across residual vs. non-residual variants.

---

## Sections to Update (Checklist)

### 1. Abstract & Zusammenfassung

- Ensure `FF-RCT` (C1) and `RGL-Core` (C2) are introduced as two independent hypotheses attacking the same greedy local-training problem from different angles (structure/targets vs. local objective).
- Explicitly state that `RGL` was evaluated as a **test of complementarity**, and that the experiments **falsify** additivity (acting as substitutes rather than complements).
- Keep the exact disclaimer that C2 is evaluated as a bundled package and that no rank/layer-wise analysis exists for `RGL-Core`.

### 2. Chapter 1 — Introduction (`1.2 Problem Statement`, `1.3 Contributions`, `1.4 Scope`)

- In `1.3`, sharpen the framing of the four evaluation questions so Question 3 reads clearly as a **falsifiable complementarity hypothesis**.
- Remove any wording suggesting `RGL` is the "best," "final," or "most optimized" version of `FF-RCT`.
- In `1.4`, explicitly note that C1 is cleanly ablated on `FF-Base`, whereas C2 is evaluated as a bundled training package.

### 3. Chapter 2 (`2.3.3`) & Chapter 3 (`3.4.5 Bridge to the Evaluation`)

- End Chapter 2 by framing C1 as a standalone, minimal structural hypothesis—not a stepping stone to be "upgraded" into `RGL`.
- In `3.4.5`, explicitly state that `RGL-Core` (GL) stands on its own as the objective-level hypothesis, and that Chapter 4 combines it with C1 specifically to _test whether the two hypotheses are complementary or redundant_.

### 4. Chapter 4 — Experimental Evaluation (`4.1.2`, `4.1.3`, `4.2.1`, `4.4`)

- In `4.1.2` / `4.1.3`: Present the $2 \times 2$ design (`RGL-Core`, `RGL-NoRes`, `RGL-NoSkip`, `RGL`) as a **factorial stress test of additivity**, noting upfront the mean-vs.-sum output-rule confound between non-residual and residual variants.
- In `4.2.1` (Question 3): Lead with the direct verdict: **the complementarity hypothesis is falsified**. Distinguish between:
  - What C1 achieves on the weak scalar baseline (`FF-Base` $\rightarrow$ `FF-RCT`: ~21% MSE reduction, 12/14 targets).
  - What happens when C1 is stacked onto C2 (`RGL-Core` $\rightarrow$ `RGL`: ~21% MSE increase; skip connections alone neutral at 1.00×; residual targets drive the degradation at 1.19×–1.21×).
- In `4.4 Discussion and Limitations`:
  - Reiterate that negative complementarity is a primary, non-trivial takeaway—warning against uncritically stacking structural heuristics onto stronger local contrastive objectives.
  - Explicitly state that `RGL-Core` is the preferred variant of the contrastive family on both accuracy and compute budget, without overclaiming component-level causality inside C2.

### 5. Chapter 5 — Conclusion (`5.1`, `5.2`)

- Summarize the thesis as a sequence of **three empirical verdicts**:
  1. C1 works modestly on a scalar-error baseline (clean causal test).
  2. C2 works strongly as a bundled objective-level package (closing ~92% of the log-scale gap to `Adam-Base`, at ~3.2× training FLOPs and ~25× inference FLOPs vs. `FF-Base`).
  3. Combining C1 and C2 **fails** to improve performance (falsifying complementarity at $L=3$).
- In `5.2 Outlook`, keep internal C2 ablations, `RGL-Core` layer-wise/spectral analysis, and deeper-network ($L > 3$) tests of residual cascades clearly separated as future work.

---

## Guardrails (What NOT to Do)

- Do **not** rewrite numbers, tables, or statistical margins.
- Do **not** use apologetic or defensive phrasing (e.g., "unfortunately, our optimized model performed worse"). Use neutral, scientific falsification language (e.g., "the experiments falsify the complementarity hypothesis").
- Do **not** claim that effective rank _causes_ lower error or explains lazy depth.
- Do **not** remove the disclaimer regarding the mean-vs.-sum readout confound.

## Output Format

For each section you edit:

1. Quote the **original passage** briefly (or reference the exact subsection/paragraph).
2. Provide the **revised passage**.
3. Add a 1-sentence **rationale** explaining how the edit enforces the hypothesis-driven falsification framing.
