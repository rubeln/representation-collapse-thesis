# Task: Shorten and Tighten the Bachelor Thesis

## Objective
Reduce the main body of the thesis by roughly **20–30 pages** (targeting ~48–58 main pages, excluding front matter, bibliography, and appendices) while **preserving scientific rigor, exact quantitative evidence, and epistemic honesty**. Eliminate repetition, meta-caveats, and over-explained textbook walkthroughs.

## Core Rules
1. **Preserve the author's voice and claims discipline:** Keep the exact attribution boundaries (causal mechanism claims anchored on `FF-Base -> FF-RCT`, `Adam-Base` as an asymmetric reference, `RGL` treated strictly according to what the experiments/ablations actually support).
2. **No silent data edits:** Never invent, round, or alter numbers. When updating tables/plots/prose after 5-seed retraining, pull every figure directly from the exported results files and re-verify captions, bolding, and ratios.
3. **Deduplicate caveats:** Move repeated "no causal proof / no validation selection / fixed epochs" sentences out of individual subsections. Keep a concise scope statement in Section 1.4 and a single consolidated limitations list in Section 4.4 (using brief single-clause reminders only where needed).
4. **Keep the strongest defense evidence intact:** Retain:
   - `FF-Base -> FF-RCT` improvement metrics and per-target counts
   - The `Adam-Base` rank-drop vs. no-lazy-depth counterexample
   - The three FFR protocol/leakage confounds (Appliances heavy tails, MTW tool-grouped splits, UJIIndoorLoc lookup vs. validation split)
   - Key cost trade-offs (especially RGL inference overhead)

## Section-by-Section Cutting Plan

### Chapter 1 — Introduction & Background (~3–4 pp. saved)
- Tighten Section 1.5 (Structure) to a short paragraph.
- Trim overlapping restatements between Abstract, 1.3 (Contributions), and 1.4 (Scope).
- Keep 1.6 (Notation/FF/Normalization) crisp; defer helper definitions to Appendix A.

### Chapter 2 — Limitations & Remedies (~5–6 pp. saved)
- Compress 2.1.2–2.1.3 to the core greedy-local → skew/collapse mechanism; keep only the essential rank-inequality step.
- Condense 2.2.3 (Alternative Approaches) into one compact comparison table + 1 short takeaway paragraph.
- Tighten 2.3.1–2.3.2 by cutting redundant re-derivations of telescoping residuals and skip-connection rank bounds.

### Chapter 3 — Residual Goodness Landscapes (~8–10 pp. saved)
- Replace duplicated step-by-step prose across 3.4.2–3.4.4 with one clean pipeline summary + a compact algorithm block.
- Shorten worked toy examples (e.g., `K=5` arithmetic walkthrough, `n_fit=310` quantile interpolation) to 1–2 sentences.
- Move verbose FLOP/memory derivation notes into Section 4.2.3 or Appendix A/B where appropriate.

### Chapter 4 — Experimental Evaluation (~6–9 pp. saved)
- **4.1–4.2:** Rely on Table 4.1 instead of repeating dataset prose; cut paragraph-by-paragraph narration that merely echoes Tables 4.3–4.6.
- **4.3 (FFR comparison):** Merge overlapping protocol and leakage notes from 4.3.2 and 4.3.4 into one tight subsection with a summary table.
- **4.4 (Discussion/Limitations):** Consolidate repeated lists into crisp bullets; update single-seed plot/rank caveats to reflect the 5-seed outputs and any bridge ablations run.

### Chapter 5 — Conclusion (~1–2 pp. saved)
- Remove verbatim echoes of 4.4 and the Abstract. Keep 5.1 (FFR takeaway), 5.2 (core conclusions), and 5.3 (outlook) punchy.

### Appendices & Cross-References
- Demote secondary derivations, extra spectrum/rank tables, and ablation logs to Appendix B (if allowed by formatting rules).
- Audit all `\ref`, `\eqref`, figure/table numbers, and List of Symbols/Abbreviations entries after trimming.

## Deliverables
1. Shortened thesis source/text with tracked or clearly summarized cuts per chapter.
2. A **Cut Ledger** (table: section, old length/summary, what was cut/moved, new summary).
3. A **Verification Report** confirming zero broken references, zero un-updated 5-seed numbers, and intact attribution boundaries.