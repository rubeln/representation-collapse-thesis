# Task: Revise Thesis Text for Methodological Honesty & Comparison Framing

## Objective
Update the thesis prose in Chapters 1, 2, 4, and 5 so that every claim aligns strictly with what the experiments prove, without overclaiming causality or pretending the cross-family comparison is fully controlled.

## Core Rules for Edits
1. **Do not claim** dimensional collapse occurs *only* in forward-only/local learning. Acknowledge `Adam-Base` exhibits a comparable rank drop (`L3/L1 = 0.35` vs. `0.32` for `FF-Base`).
2. **Do not claim** `RGL` isolates the effect of residual cascade targets and input skip connections. Keep all causal credit for those two principles on the `FF-Base -> FF-RCT` pair.
3. **Do not treat** the "~86% gap closed to backpropagation" figure as a precise, controlled benchmark. Frame `Adam-Base` as an asymmetric reference bound.
4. **Always pair** accuracy claims with cost trade-offs (`RGL` ~25× inference FLOPs).

## Specific Section-by-Section Revisions

### 1. Framing the Three-Way Comparison (Section 4.1.2 & Section 4.1.3)
Insert or adapt the following paragraph to explicitly separate the roles of each method:

> *"Matching batch size alone does not yield a controlled comparison across Adam-Base, FF-RCT, and RGL, because their objectives, parameterizations, normalizations, and effective training sets differ structurally. Accordingly, causal claims about the two remedies are restricted to FF-Base vs. FF-RCT; Adam-Base serves as an asymmetric reference bound; and RGL is evaluated as an unablated candidate-scoring realization whose gains cannot yet be separated from its objective and batching changes."*

### 2. Handling `Adam-Base` & Outlier Seeds (Section 4.2.1 & Section 4.4)
* Where the text reports the mean `nRMSE` and "86% gap closed," add a clear caveat noting that online `Adam-Base` (`B=1`) exhibits high seed variance on specific targets (`0.47` on Machine Tool Wear, `1.02` on UJIIndoorLoc latitude).
* Recommend reporting **median and IQR** alongside the mean whenever summarizing `Adam-Base` vs. `RGL`.

### 3. Theoretical Tension: Collapse vs. Lazy Depth (Section 2.1.3 & Section 4.2.2)
* Replace any phrasing implying backpropagation "prevents" or "corrects" dimensional collapse with the following nuance:
  * **Empirical reality:** Low/decreasing effective rank occurs in both local (`FF-Base`: `0.32`) and global (`Adam-Base`: `0.35`) regimes (Table 4.5).
  * **Functional asymmetry:** In backpropagation, the global error signal couples upstream and downstream layers so low rank does not automatically induce lazy depth (`MSE(1)/MSE(L) = 1.50`). In greedy local training, no backward recovery channel exists, making downstream layers unable to request suppressed directions from their predecessors.

### 4. Attribution of `RGL` Gains (Abstract, Section 1.3, Section 4.2.1, Section 5.2)
* Ensure every mention of `RGL`'s 60% MSE reduction over `FF-Base` explicitly states that the transition `FF-RCT -> RGL` changes multiple components simultaneously (candidate-grid cross-entropy, Gaussian population coding, LayerNorm, mini-batch Adam, and validation holdout).
* If the bridge ablations (`RGL-NoResidual`, `RGL-NoSkip`) have not yet been executed, keep `RGL` explicitly labeled as an **unablated engineering realization**.