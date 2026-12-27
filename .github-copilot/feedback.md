# Comprehensive Review of Preventing Representation Collapse in Deep Forward-Only Architectures

## Complete Errata

| Location | What Is Still Wrong / Exact Fix |
| :--- | :--- | :--- |
| **Table 4.3 (p. 52)** | Column swaps (`nRMSE` vs. `nMAE`) and misplaced bold/underlines remain (e.g., Diabetes Adam-Base `0.674`/`0.885`, Energy Eff. heating `0.041`/`0.056`, UJI lat. RGL `0.171`/`0.429`, Mean `0.407`/`0.253`). Regenerate directly from the source CSV/script and re-verify bold/underline markers. |
| **Table 4.3 vs. Table 4.4 (pp. 52–53)** | The ~5% offset on `Adam-Base` ratios remains (Jensen's inequality / per-seed MSE averaging). Note in Table 4.4's caption that ratios average per-seed MSEs rather than squaring mean `nRMSE`. |
| **Table 4.7 (p. 61)** | Machine Tool Wear `Adam-Base` (`27.1 µm` vs. `0.237` nRMSE) and UJIIndoorLoc combined `0.123` remain unreconciled. Reconcile the conversion and clarify per-seed MSE averaging. |
| **Table B.2 caption (p. xli)** | Still says *"before ReLU and after layer normalization"* while the text/header refer to `ReLU(z_ctx^(l))` and `h^(l)`. Change to *"after ReLU (before layer normalization) and after layer normalization"*. |
| **Eq. (3.16) (p. 40)** | Still prints $\partial \mathcal{G}_{i}^{(l)} / \partial \mathcal{G}_{i,m}^{(l)}$ instead of $\partial l_{i}^{(l)} / \partial \mathcal{G}_{i,m}^{(l)}$. Fix the numerator. |
| **Fig. 2.1 (p. 9) & Fig. 4.4 (p. 57)** | Legends/titles still show stale names (`Forward-Once`, `Adam`) and Fig. 4.4 has clipped/garbled sub-labels (`FF-Bar`, `Variace share`). Re-export both cleanly. |
| **Fig. 4.1 (p. 54)** | Missing printed value label in the `Bike Sharing (Adam-Base)` cell, and clipped legend text on the right. Re-render. |
| **Section 4.2.3 prose (p. 58)** | States RGL is *"1.12 times Adam-Base"* in the text while Table 4.6 gives `246.7 / 212.9 = 1.16` (note that `1.12` is the cross-target median). Clarify the wording. |
| **Section 4.2.1 rounding (pp. 51–52)** | Minor rounding deltas between prose ratios and Table 4.3 remain; add a one-line note that prose ratios use unrounded MSEs. |
| **Title / naming & spacing** | English vs. German bibliographic title framing still differs (`Preventing Representation Collapse...` vs. `Verhinderung von Representation Collapse...` / `progressivem Residual-Passing`), and `UJIIndoor Loc` spacing still appears in prose/tables (e.g., p. 47, Table 4.1). |
| **PDF math/glyph extraction** | Several symbols still extract inconsistently (e.g., `χ` rendered as `X` in captions/lists, `ϖ` as `B` in List of Symbols). Do a visual PDF check before final export. |
| **Section 4.2.2 "untrained layer 1" slip** | **Changed / re-check** | The original p. 64 slip is no longer phrased identically on p. 55, *but* p. 55 still says *"Since a probe on an untrained layer 1 is a weak reference..."*—fix that to *"linear probe on layer 1"*. |

---

## Literature & Citation Audit

The bibliography (`[1]`–`[66]`, pp. xxiv–xxx) is unchanged from the earlier review, so all prior citation gaps remain relevant:

* **SymBa (Lee & Song, 2023) — still missing:** RGL's symmetric loss in Section 3.3.1 / Eq. (3.13) / Fig. 3.6(b) still lacks an explicit citation to SymBa.
* **Layer Collaboration (Lorberbom et al., AAAI 2024) — still missing:** Section 2.2.3 still omits this direct FF/downstream-awareness comparison.
* **CwComp (Papachristodoulou et al., AAAI 2024) — still missing:** Sections 2.1/3.3.1 and Section 4.3.1 still do not cite channel-wise competitive softmax goodness.
* **PEPITA (Dellaferrera & Kreiman, ICML 2022) — still missing:** Section 2.2.3 still lacks this forward-only baseline.
* **FOTON (Caillon et al., ECAI 2025) — under-discussed:** Still `[3]` in the bibliography and cited in Chapter 1, but Section 2.2.3 still does not contrast orthogonality with residual cascade targets.
* **FFR version (`v1` vs. `v2`, Liu et al., 2026) — still unspecified:** Bibliography `[4]` and Chapter 4.3 still do not state which arXiv version was used.

## Prioritized Revision Checklist

1. **Before submission (mandatory — low effort, high impact on grade):** Regenerate **Table 4.3** directly from source data to fix all swapped columns and bold/underline markers<sup>1</sup>; verify **Table 4.7** (0.234 vs. 0.237 and UJI's 0.123)<sup>2</sup> and explain **Table 4.4**'s per-seed MSE averaging<sup>2</sup>. Fix **Table B.2**'s caption<sup>1</sup>, **Eq. (3.16)**<sup>1</sup>, the **p. 64** "untrained layer 1" slip<sup>1</sup>, the **p. 4** typo<sup>1</sup>, and **UJIIndoorLoc** spacing<sup>1</sup>. Re-export **Fig. 2.1**, **Fig. 4.1**, and **Fig. 4.4** with consistent labels<sup>1</sup>. Add citations for **SymBa** (Lee & Song, 2023), **Lorberbom et al. (2024)**, **CwComp** (Papachristodoulou et al., 2024), and **PEPITA** (Dellaferrera & Kreiman, 2022)<sup>4</sup>, add a short comparison paragraph for **FOTON** (Caillon et al., 2025)<sup>20</sup>, specify the **FFR** preprint version (v1 vs. v2)<sup>3</sup>, and soften/align both titles to match the actual scope<sup>1</sup>.
2. **If you have 3–7 extra days (high scientific payoff):** Run a targeted **ablation of RGL** on three to four representative datasets (e.g., Concrete, Energy Efficiency heating, California Housing, Diabetes) testing RGL without residual targets, RGL without input skip connections, and RGL with HL-Gauss soft targets instead of one-hot targets<sup>1</sup>. Re-run **Adam-Base** with mini-batch size 32 (matching RGL) and use at least five seeds (or report median/IQR alongside mean) to reduce outlier distortion<sup>1</sup>. Add one classical tabular baseline (Ridge or gradient-boosted trees) and clean single-threaded **wall-clock timings** (median over repeated runs).
3. **For future work or a workshop submission:** Replace the candidate-free hand-over representation LN(ReLU(W_ctx u)) with an in-distribution readout<sup>1</sup>; measure **effective rank** under a unified normalization across all methods<sup>1</sup>; test non-FF forward-only rules (such as FOTON<sup>20</sup>) to validate Chapter 2's generality claim; and re-implement FFR inside a shared pipeline using a tool-grouped split on Machine Tool Wear and the official validation file on UJIIndoorLoc<sup>1</sup>.

#### Referenzen

1. thesis.pdf
2. [unknown_url](http://docs.google.com/unknown_url)
3. \[2606.03927\] FFR: Forward-Forward Learning for Regression - arXiv, <https://arxiv.org/abs/2606.03927>
4. Forward Learning of Graph Neural Networks - arXiv, <https://arxiv.org/html/2403.11004v1>
5. Cumulative-Goodness Free-Riding in Forward-Forward Networks, <https://openreview.net/pdf?id=TN0FvatX6A>
6. Covariance-Aware Goodness for Scalable Forward-Forward Learning, <https://arxiv.org/html/2605.04346v1>
7. Layer Collaboration in the Forward-Forward Algorithm, <https://ojs.aaai.org/index.php/AAAI/article/view/29324/30498>
8. Convolutional Channel-Wise Competitive Learning for the Forward, <https://ojs.aaai.org/index.php/AAAI/article/view/29369/30584>
9. Improving Regression Performance with Distributional Losses, <https://proceedings.mlr.press/v80/imani18a.html>
10. Training Value Functions via Classification for Scalable Deep RL, <https://proceedings.mlr.press/v235/farebrother24a.html>
11. The Forward-Forward Algorithm: Some Preliminary Investigations, <https://arxiv.org/abs/2212.13345>
12. The Forward-Forward Algorithm: Some Preliminary Investigations, <https://arxiv.org/html/2212.13345>
13. ICLR2023-OpenReviewData/sources/ICLR-2022.csv at master, <https://github.com/EdisonLeeeee/ICLR2023-OpenReviewData/blob/master/sources/ICLR-2022.csv>
14. \[2002.07971\] Gradient Boosting Neural Networks: GrowNet - arXiv, <https://arxiv.org/abs/2002.07971>
15. Energy-Based Models for Deep Probabilistic Regression, <https://www.diva-portal.org/smash/record.jsf?pid=diva2:1724607>
16. Energy-Based Models for Deep Probabilistic Regression - Diva Portal, <https://uu.diva-portal.org/smash/record.jsf?pid=diva2:1724607>
17. ICML 2024 Wednesday 07/24, <https://icml.cc/virtual/2024/day/7/24>
18. Influence of Task Formulation on Neural Network Features - arXiv, <https://arxiv.org/abs/2211.05641>
19. Jean-Philippe Vert - DBLP, <https://dblp.org/pid/v/JPVert>
20. Forward Only Learning for Orthogonal Neural Networks of any Depth, <https://arxiv.org/abs/2512.20668>
21. Accepted Papers - ECAI 2025, <https://ecai2025.org/accepted-papers/>
22. Tool remaining useful life prediction using bidirectional recurrent, <https://www.vicomtech.org/en/rdi-tangible/publications/publication/tool-remaining-useful-life-prediction-using-bidirectional-recurrent-neural-networks-brnn>
23. Leakage and the reproducibility crisis in machine-learning ... - PubMed, <https://pubmed.ncbi.nlm.nih.gov/37720327/>
24. FFR: Forward-Forward Learning for Regression - arXiv, <https://arxiv.org/html/2606.03927v1>
25. Layer Collaboration in the Forward-Forward Algorithm, <https://ojs.aaai.org/index.php/AAAI/article/view/29324>
26. (PDF) Convolutional Channel-Wise Competitive Learning for the, <https://www.researchgate.net/publication/379273348_Convolutional_Channel-Wise_Competitive_Learning_for_the_Forward-Forward_Algorithm>
27. Forward-Forward Learning for Regression - arXiv, <https://arxiv.org/html/2606.03927v2>