This chapter is part of a bachelors thesis. The thesis is about the forward-forward algorithm (FF) and how it can be used for regression tasks. Which part specifically of the bachelors thesis this is, is shared in another part of the prompt.

- The features available in LaTeX might not have been used by their full potential while the text was written. Also check if improvements can be made here.
- Declared variables are listed under "../latex/tex/lists/symbols.tex" to reuse variables, add new variables to and ensure a nomenclature within the thesis.
- Under "../latex/tex/appendices/appendix-a.tex" is the appendix where mathematical concepts are explained that are relevant for the thesis.

## Repository and Thesis Structure

Bachelor thesis (TH Mannheim template), title: *Preventing Representation Collapse in Forward-Only Architectures*. All LaTeX sources are in `latex/tex/`; `thesis.tex` inputs `docinfo`, `preambel`, `abstract`, `lists/{abbreviations,glossary,symbols}`, `chapters/chapter1..5` and `appendices/appendix-{a,b}`. Plots/data in `latex/tex/img/`; `literature.bib` is the bibliography (biber).

| File | Content |
| --- | --- |
| `chapters/chapter1.tex` | Ch. 1 Introduction: motivation, problem statement, contributions (1.3), scope/delimitation (1.4, holds the concise scope statement), structure (1.5), notation and background incl. FF and normalization (1.6) |
| `chapters/chapter2.tex` + `chapter2_1..3.tex` | Ch. 2 Limitations & remedies: 2.1 problems of FF for regression (classification vs. regression, greedy representation learning = lazy depth / dimensional collapse, implications), 2.2 from greedy objectives to residual boosting (requirements, boosting, alternatives without backprop), 2.3 counteracting lazy depth (residual cascade targets, input skip connections) |
| `chapters/chapter3.tex` + `chapter3_1..4.tex` | Ch. 3 Candidate-Grid Contrastive Scoring with Population Coding (C2, the GL / RGL-Core, presented alone; summary in `training.md`): 3.1 data, candidate range/grid, HL-Gauss soft target distribution (no validation set; fit on the entire 80% training portion); 3.2 structure of a layer (population code, context, bias, goodness, hand-over = LN of the p-weighted expected activity); 3.3 local training (softmax cross-entropy, population optimum, gradient, optimization with Adam, cosine LR, gradient clipping); 3.4 readout, aggregation (mean of layer readouts), training procedure (all layers trained simultaneously, none frozen), inference, bridge to Ch. 4 (`sec:rgl-bridge`); residual cascade + skips are C1 and enter the combined RGL in `sec:exp-rgl` |
| `chapters/chapter4.tex` + `chapter4_1..4.tex` | Ch. 4 Experiments: 4.1 settings (datasets, methods FF-Base / FF-RCT / FF-RGL / Adam-Base plus the ablations RGL-NoRes and RGL-NoSkip, protocol, metrics incl. gap closure and the cost/budget definitions), 4.2 results (performance incl. ablation table `tab:exp-ablation` and ladder `tab:exp-ladder`, lazy depth & collapse, 4.2.3 computational cost and budget-aware analysis), 4.3 comparison with FFR (Liu et al. 2026; protocol/leakage confounds on Appliances, Machine Tool Wear, UJIIndoorLoc), 4.4 discussion and the single consolidated limitations list |
| `chapters/chapter5.tex` | Ch. 5 Conclusion: FFR comparison summary, conclusions, outlook |
| `appendices/appendix-a.tex`, `appendix-b.tex` | A: mathematical background (labels `app:*`); B: additional results (e.g. spectra tables) |

Build: `latex/create.sh` (pdflatex + makeindex + biber; writes `latex/result/thesis.pdf`). The `tex/` directory may not be writable in sandboxes; build in a copy (e.g. `cp -r latex/tex /tmp/tb`). Numbers of Ch. 4/5 come from CSV exports (see the provenance comment at the top of `chapter4.tex`); the current results are **five seeds (42-46)**; never alter numbers by hand.

Data sources of Ch. 4 (all under `latex/tex/img/`): `comparisons/comparison_{error,flops,memory}.csv` (all six methods, seed means; column `fo_basic_adam_base` is the Adam-Base mini-batch reference with B=32), `summary/summary.csv` (training GFLOPs excluding diagnostic evaluation, update counts; only for the five main methods), `summary/sigma_train.csv` (normalization of the nRMSE), `layer_error/` and `depth_collapse/` (lazy depth, effective rank). The tables under `summary/tables/` mix older data and must not be used. The ablations have only error, total FLOPs and memory, no layer-wise or spectral data.

Method conventions: Adam-Base is the backpropagation reference with mini-batches of 32 (Adam 1e-3, 200 epochs), asymmetric to FF-Base/FF-RCT, which update per sample with their own local rule and not Adam. RGL = former RGL-NoVal: no validation split, fit set = entire 80% training portion, all layers trained simultaneously. RGL-NoRes (every layer trained on y, output = mean of the layer readouts) and RGL-NoSkip (context = h only) remove one principle each.

## Editorial Rules (see `cutting.md`)

- Claims discipline: causal mechanism claims are anchored on `FF-Base -> FF-RCT` (the only comparison that adds exactly the two principles); `Adam-Base` is an asymmetric reference; the RGL is only credited with what the experiments support. The ablations (RGL-NoRes, RGL-NoSkip) show that inside the RGL neither principle improves accuracy (NoRes is better: MSE ratio 0.82; NoSkip neutral: 0.99), so the RGL's gain over FF-RCT is not attributed to the principles; the candidate scoring, population code, normalization and objective are not ablated. Do not claim that the principles explain the RGL's accuracy.
- Caveats ("no causal proof", "no validation selection", "fixed epochs", seed count, non-ablated components) live in Sec. 1.4 (scope) and Sec. 4.4 (limitations); do not repeat them in other sections.
- Keep intact: FF-Base -> FF-RCT metrics and per-target counts, the Adam-Base rank-drop counterexample, the three FFR confounds, RGL inference-cost trade-off, the budget-aware cost comparison (training FLOPs exclude diagnostic evaluation; FF-RCT costs more than FF-Base).
- Labels: `sec:rgl-*` (Ch. 3), `sec:exp-*` (Ch. 4), `sec:conclusion-*`; check all `\ref`s after moving or deleting text.
