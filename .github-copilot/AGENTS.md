This chapter is part of a bachelors thesis. The thesis is about the forward-forward algorithm (FF) and how it can be used for regression tasks. Which part specifically of the bachelors thesis this is, is shared in another part of the prompt.

- The features available in LaTeX might not have been used by their full potential while the text was written. Also check if improvements can be made here.
- Declared variables are listed under "../latex/tex/lists/symbols.tex" to reuse variables, add new variables to and ensure a nomenclature within the thesis.
- Under "../latex/tex/appendices/appendix-a.tex" is the appendix where mathematical concepts are explained that are relevant for the thesis.

## Repository and Thesis Structure

Bachelor thesis (TH Mannheim template), title: *Preventing Representation Collapse in Deep Forward-Only Architectures*. All LaTeX sources are in `latex/tex/`; `thesis.tex` inputs `docinfo`, `preambel`, `abstract`, `lists/{abbreviations,glossary,symbols}`, `chapters/chapter1..5` and `appendices/appendix-{a,b}`. Plots/data in `latex/tex/img/`; `literature.bib` is the bibliography (biber).

| File | Content |
| --- | --- |
| `chapters/chapter1.tex` | Ch. 1 Introduction: motivation, problem statement, contributions (1.3), scope/delimitation (1.4, holds the concise scope statement), structure (1.5), notation and background incl. FF and normalization (1.6) |
| `chapters/chapter2.tex` + `chapter2_1..3.tex` | Ch. 2 Limitations & remedies: 2.1 problems of FF for regression (classification vs. regression, greedy representation learning = lazy depth / dimensional collapse, implications), 2.2 from greedy objectives to residual boosting (requirements, boosting, alternatives without backprop), 2.3 counteracting lazy depth (residual cascade targets, input skip connections) |
| `chapters/chapter3.tex` + `chapter3_1..4.tex` | Ch. 3 Residual Goodness Landscapes (RGL): 3.1 data, candidates, contrast; 3.2 structure of a layer (population code, context/skips, goodness, hand-over); 3.3 local training (loss, population optimum, gradient, optimization); 3.4 readout, residual cascade, training procedure, inference |
| `chapters/chapter4.tex` + `chapter4_1..4.tex` | Ch. 4 Experiments: 4.1 settings (datasets, methods FF-Base / FF-RCT / FF-RGL / Adam-Base, protocol, metrics), 4.2 results (performance, lazy depth & collapse, cost), 4.3 comparison with FFR (Liu et al. 2026; protocol/leakage confounds on Appliances, Machine Tool Wear, UJIIndoorLoc), 4.4 discussion and the single consolidated limitations list |
| `chapters/chapter5.tex` | Ch. 5 Conclusion: FFR comparison summary, conclusions, outlook |
| `appendices/appendix-a.tex`, `appendix-b.tex` | A: mathematical background (labels `app:*`); B: additional results (e.g. spectra tables) |

Build: `latex/create.sh` (pdflatex + makeindex + biber; writes `latex/result/thesis.pdf`). The `tex/` directory may not be writable in sandboxes; build in a copy (e.g. `cp -r latex/tex /tmp/tb`). Numbers of Ch. 4/5 come from CSV exports (see the provenance comment at the top of `chapter4.tex`); the current results are **three seeds (42, 43, 44)**; never alter numbers by hand.

## Editorial Rules (see `cutting.md`)

- Claims discipline: causal mechanism claims are anchored on `FF-Base -> FF-RCT`; `Adam-Base` is an asymmetric reference; the RGL is only credited with what the experiments support (no RGL ablation exists).
- Caveats ("no causal proof", "no validation selection", "fixed epochs", seed count) live in Sec. 1.4 (scope) and Sec. 4.4 (limitations); do not repeat them in other sections.
- Keep intact: FF-Base -> FF-RCT metrics and per-target counts, the Adam-Base rank-drop counterexample, the three FFR confounds, RGL inference-cost trade-off.
- Labels: `sec:rgl-*` (Ch. 3), `sec:exp-*` (Ch. 4), `sec:conclusion-*`; check all `\ref`s after moving or deleting text.
