# Cut Ledger and Verification Report

Word counts of the chapter sources (LaTeX markup included), `HEAD` vs. working tree. PDF: 119 pages before, 109 pages after (build in a temporary copy).

| Section / file | Old → new words | What was cut / moved |
| --- | --- | --- |
| Abstract, Ch. 1 | 650→650, 2665→2605 | Light tightening (earlier run) |
| 2.1 (`chapter2_1`) | 3276→2754 | Compressed to greedy-local → skew/collapse mechanism (earlier run) |
| 2.2 (`chapter2_2`) | 944→784 | Alternatives condensed (earlier run) |
| 2.3 (`chapter2_3`) | 2565→2167 | Redundant telescoping/skip-bound re-derivations removed (earlier run) |
| 3.1 (`chapter3_1`) | 2919→2558 | Pipeline prose condensed (earlier run) |
| 3.2 (`chapter3_2`) | 2383→2184 | Convexity argument tightened; `K=5` walk-through reduced to one example; candidate-free representation paragraph compressed; `\varepsilon` remark dropped |
| 3.3 (`chapter3_3`) | 2864→2362 | Intro, loss/figure narration, "Delimitation" paragraph, gradient intro and cost derivation shortened (FLOP count kept inline with the measured $5.1\cdot10^9$); gradient-figure narration cut |
| 3.4 (`chapter3_4`) | 1650→1082 | Readout rationale, cascade prose, relation-to-principles, procedure and inference text compressed; telescoping identity kept as one sentence |
| 4 intro (`chapter4`) | 533→427 | "Purpose of the experiments" merged into one paragraph |
| 4.1 (`chapter4_1`) | 2224→1640 | Dataset prose now relies on Table 4.1; method motivation shortened; commented-out dead block removed |
| 4.2 (`chapter4_2`) | 3508→3133 | Narration echoing tables trimmed; "Effect of individual steps" paragraph folded into the backpropagation paragraph (Table `tab:exp-ladder` kept) |
| 4.3 (`chapter4_3`) | 2691→2324 | Intro, design, comparability, reasons tightened; all numbers and the three confounds kept |
| 4.4 (`chapter4_4`) | 827→637 | Findings shortened; limitations turned into a single bullet list |
| 5 (`chapter5`) | 826→608 | Verbatim echoes of 4.4/abstract removed; outlook compressed |

## Verification

- All `\ref`/`\eqref` targets resolve to existing `\label`s (scripted check over all `.tex` files). The dangling `\ref{sec:cost}` introduced mid-edit was removed.
- Numbers were only moved or re-phrased, never recomputed. **Open item:** the cutting task mentions 5-seed outputs, but the repository's result files contain three seeds (42, 43, 44); no 5-seed export exists, so all numbers and the "three seeds" wording were left as they are.
- Attribution boundaries (FF-Base→FF-RCT, Adam-Base as asymmetric reference, RGL without ablation) are unchanged.
- Not done: the 20–30 page target is not reached (≈10 pages saved in total); further savings would require moving material to Appendix B or deleting figures. The List of Symbols/Abbreviations was not re-audited, and the glossary/acronym index pass (`makeindex`) was not run in the verification build.
