# Context: Training procedure of "Residual Goodness Landscape" (RGL) — summary of thesis chapter 3
Source: latex/tex/chapters/chapter3.tex (+ chapter3_1..3_4.tex). Machine-oriented, dense. Sec. labels in [brackets]. Ch.2 = problem statement/solution principles; Ch.4 = experiments/comparison (not covered here).

## 0. What it is
- RGL = Forward-Forward (FF, Hinton 2022) variant for SCALAR REGRESSION. Keeps FF's defining properties: goodness = squared activity; contrast positive vs negative data; strictly local weight updates, no backward error signal.
- Solves two Ch.2 problems: (P1) no natural negative data for continuous target; (P2) "lazy depth" from dimensional collapse under greedy local training.
- Two principles from Sec. "solution" (Ch.2): (a) residual cascade targets, (b) input skip connections. A basic version with only (a)+(b) already beats plain FF; RGL = that + candidate scoring + refinements (optimized variant; Ch.4 compares basic vs RGL vs other methods).
- Core idea: every layer scores pairs (x, candidate value v) with goodness G(x,v). For fixed x, v -> G is the "goodness landscape". Training: true (discretized) target gets higher goodness than other grid candidates of same x. Inference: prediction = goodness(softmax)-weighted mean of candidates (not restricted to grid). Inspired by: label enumeration in FF; Liu et al. 2026 (binning); Rothe 2016 (expectation readout, DEX); Pouget 2000 (population code); Bridle 1990 (softmax).
- Architecture in experiments: L=3 layers, widths n=(64,32,16). Widths free per layer. Layers trained sequentially (greedy), each frozen after training.

## 1. Data prep [sec:rgl-preprocessing]
- Random split with fixed seed, one split per dataset: 20% test; of remaining 80% a random 12.5% = 10% of data validation; 70% fit set D_fit (n_fit) — ALL weights determined on fit set only. Validation: only selects per-layer weight checkpoint and depth k*. Test: final assessment only.
- Example Diabetes (442): 310 fit / 44 val / 88 test (val error noisy).
- Standardize inputs (zero mean, unit var) and target y=(y_raw-mu_y)/tau_y using stats of whole training portion (fit+val; slight deviation from strict separation, acknowledged; no test leakage). Predictions back-transformed y_raw = tau_y*yhat+mu_y. Everything else in chapter is on standardized scale.
- All features numeric; integer-coded categoricals (e.g. Bike Sharing season/weather) just standardized, no one-hot. Rows with missing values dropped before split (only Auto MPG horsepower).

## 2. Per-layer candidate grid & contrast [sec:rgl-range, rgl-negatives] (recomputed for each layer l from its residual target t^(l))
- Residual targets: t^(1)=y; t^(l+1)=t^(l)-r^(l)(x) (see §6).
- Range: v_min=Q_{a0}(t^(l)), v_max=Q_{1-a0}(t^(l)) over fit set, a0=0.001 (NumPy linear-interp quantile). Robust to outliers only if n_fit >~ 1/a0=1000; for smaller sets (e.g. 310) quantile lies between two most extreme values -> outlier widens range (a0 not adapted to n_fit). Range follows residual distribution (not symmetric around 0). Targets beyond range are clipped to boundary.
- Grid: M equidistant candidates v_m=v_min+(m-1)Δ, Δ=(v_max-v_min)/(M-1). Same grid for training and inference. Deeper layers: usually narrower residual -> same M => finer resolution. M=41 in the reported experiments/figures. M (number of candidates) ≠ K (number of population-code components).
- Positive datum: grid point nearest to clipped target: ι=round((clip(t,v_min,v_max)-v_min)/Δ)+1; one-hot ϖ_m=1[m=ι]. |v_ι - clip(t)| <= Δ/2 (discretization error, "price of one-hot").
- Negatives: ALL other M-1 grid candidates of the same input (no random sampling, no margin/distance choice).
- Drawbacks of binning (Torgo) vs RGL: (1) precision bound by bin width -> reduced (readout is a mean, can be off-grid; unresolved part goes to next layer's finer grid) but objective target still nearest grid point; (2) ordinality lost -> only encouraged via smooth population code, NOT enforced (loss doesn't penalize far candidates more; HL-Gauss/Imani2018, Farebrother2024 soft target would fix, NOT part of RGL); (3) can't predict outside range -> not removed, partly compensated by cascade sum; range is data-derived.

## 3. Layer structure [sec:rgl-layer]
- Population code of candidate: K fixed (not learned) Gaussian features: φ_s(v)=exp(-0.5((v-ζ_s)/ω)^2), centers ζ_s uniform over [v_min,v_max] (K centers, ζ_s=v_min+(s-1)(v_max-v_min)/(K-1)), width ω=0.75*(spacing of centers) (neighbors overlap). Codes of the M grid candidates precomputed once per layer (range-dependent), constant during training. (K not stated in chapter text as a default; figure example K=16.) Sum of code components ≈1.9 almost constant in range.
- Why not a single linear candidate channel: (i) outweighed by d feature channels; (ii) (proof, Boyd) with z_j=f_j+ρ_j v, G(v)=mean ReLU(z_j)^2 is convex in v → cannot have interior peak, argmax always at boundary; irreparable by training. Population code gives nonlinear v-dependence → interior peaks possible, smooth landscape.
- Context u^(l) (candidate-independent): u^(1)=x; u^(l)=[h^(l-1); x] for l>1 (dim d^(l)=n^(l-1)+d). Concatenation = input skip connection (He 2016/Huang 2017) placed at layer INPUT (not additive at output like ResNet) because each layer has local objective; only information entering the layer can shape its goodness; layer can weigh x vs h itself. Built when previous layer finished.
- Pre-activation: W^(l)=[W_ctx W_cand] ∈ R^{n×(d^(l)+K)}, NO bias (weights are only params). z(x,v)=W_ctx u + W_cand φ(v). Activity a=ReLU(z). Goodness G(x,v)=(1/n)||a||² (MEAN of squares, unlike FF's sum → width-independent scale; compensated by sharpness χ).
- Landscape: context term selects active units; candidate term shifts activity per v; ReLU makes them interact → peak at true value.
- Hand-over representation (for next layer): h^(l)=LN(ReLU(z_ctx)), z_ctx=W_ctx u (candidate code set to zero; candidate-free, available at inference after one matmul, same at train and inference). LN = layer norm without learnable params: (a-mean)/sqrt(popvar+1e-8) (zero mean, unit var; removes magnitude so next layer cannot read predecessor's goodness, as in FF). Computed once after layer is trained, frozen.
- Caveat acknowledged: layer never trained on candidate-free activity (candidate code is never zero; its near-constant sum acts like bias learned only in W_cand, missing in h). Alternatives (mean of activities over grid, p-weighted mean, evaluation at local prediction r) NOT compared; open whether it matters.

## 4. Local training of one layer [sec:rgl-training]
- Per mini-batch compute G_m(x_i)=G(x_i,v_m) for all M candidates; p_m=softmax_m(χ·G_m) (χ>0 = sharpness / inverse temperature).
- Loss per sample: cross-entropy between one-hot ϖ and p: ℓ_i=-log p_ι. Batch loss = mean over B samples. Equivalent: ℓ=log(1+Σ_{m≠ι} exp(χ(G_m-G_ι))). With 1 negative = softplus(χ(G^- - G^+)) = pairwise logistic = symmetric form of FF loss. Softmax invariant to constant shift → depends only on goodness DIFFERENCES within an input; NO threshold θ (unlike FF loss).
- Differences to original FF: M candidates scored per input (not 2 passes), no threshold, negatives = all other grid candidates (not sampled). Alternate readings: locally trained energy-based model (energy=-G; Gustafsson 2020); local cross-entropy classifier over M cells (Nøkland 2019) but candidate is an INPUT and scores are the layer's own goodness (no auxiliary output weights). Thesis position: counts as FF under definition "goodness + pos/neg contrast + local learning"; not FF under "threshold loss on two passes".
- Sharpness χ: larger → p concentrated on top-goodness candidate; χ→∞ readout → argmax. G has data-dependent scale, so χ and weight scale jointly set effective sharpness. χ=4 in the figures/default-style runs (figs use M=41, χ=4).
- Optimality (population version): E[ℓ|x]=H(ϖ̄)+KL(ϖ̄||p); cross-entropy is proper scoring rule → minimized at p=ϖ̄(x)=E[one-hot|x]; mean of p = E[grid value of positive | x], within Δ/2 of E[clipped target|x] → readout ≈ conditional mean (MSE-optimal). A layer ignoring x pays penalty E_x KL(ϖ̄||p) → the "ignore-input shortcut" of FF with sampled negatives is not optimal. Holds only for population minimizer with sufficient capacity, not finite width/data/steps.
- Local closed-form gradient (no autograd/backprop across layers): ∂G/∂z=(2/n)a; ∂ℓ/∂G_m=χ(p_m-ϖ_m) (positive: raised; negatives lowered ∝ p_m); δ_{i,m}=χ(p-ϖ)(2/n)a_{i,m}; ∂L/∂W_ctx=(1/B)Σ_i(Σ_m δ_{i,m})u_iᵀ; ∂L/∂W_cand=(1/B)Σ_iΣ_m δ_{i,m}φ(v_m)ᵀ. Context u is constant (frozen earlier layers); no earlier/later-layer quantity involved.
- Efficiency: W_ctx u computed once per sample, W_cand φ(v_m) once per step for all M (shared); only elementwise ops scale with B·M·n. Cost ≈ B n d + M K n matmul MACs + B M n elementwise, vs B M n (d+K). Memory dominated by B×M×n activity array. Measured: 3 layers, Diabetes, M=41,B=32,widths 64/32/16,E=100 ≈ 1.9e9 FLOPs total, 59% elementwise (wall-clock not reported, varied between runs).
- Optimization: init W ~ N(0, 2/(d^(l)+K)) (He 2015); per epoch shuffle fit set, mini-batches of B (B=32), drop incomplete last batch (⌊n_fit/B⌋ updates/epoch); Adam (Kingma 2015), separate moment estimates per layer; constant learning rate η (=3e-3 in figures); E=100 epochs; NO weight regularization, NO gradient clipping.
- Validation checkpointing: after every epoch compute validation residuals (pass val samples through frozen lower layers, t_val^(1)=y_val, same recursion) and V^(l)=mean over val (r^(l)(x_i)-t_val,i^(l))² using the readout; keep weights with lowest V^(l), restore at end (early-stopping-style; objective is cross-entropy, not readout error). Val set doesn't produce gradients; it is also reused for depth selection → its error is optimistically biased, hence separate test set.
- Diabetes example (defaults, no regularization): retained epoch/V_retained/V_last = L1: 53/0.543/0.564; L2: 3/0.528/0.600; L3: 8/0.530/0.584 (final weights worse by ≈4%,14%,10%). Cascade truncated val errors 0.543/0.528/0.530 → k*=2. Fit-set mean squared residual 0.394→0.392→0.384; test error of truncated cascades 0.606/0.611/0.620 (no depth gain; 44 val samples → noise). Interpretation: lazy depth not removed on this dataset; cross-dataset judgment deferred to Ch.4.

## 5. Readout [sec:rgl-readout]
- Local prediction r^(l)(x)=Σ_m p_m(x) v_m (softmax-weighted mean of grid candidates, same p as in training). Mean chosen over argmax: minimizes expected squared error under p (mode doesn't for broad/multimodal p); continuous in goodness; not grid-limited (Rothe 2016).
- Cheap evaluation: one matvec with W_ctx per sample + precomputed W_cand φ(v_m) + M elementwise passes.

## 6. Residual cascade [sec:rgl-residual]
- Gradient-boosting-like (Friedman 2001): after training & freezing layer l: t^(l+1)=t^(l)-r^(l)(x) for all fit (and val) samples, treated as constants. Truncated prediction ŷ^(k)=Σ_{l≤k} r^(l); ŷ^(k)-y=-t^(k+1) on fit set (telescoping); on val, V^(k) equals val MSE of cascade of depth k.
- r^(l) is a mean → shrinks toward range center (regression to mean), underestimates large residuals; remainder falls into next residual. No guarantee fit error drops per layer; fit error can't indicate generalization → validation decides (per-layer checkpoint + depth).
- Next layer gets new range/grid/population code from its new residual (narrower → denser), context [h^(l); x]. Layer 1 = coarse position, later layers refine (similar in effect to Liu 2026 successive interval refinement but from shrinking residuals, no pre-specified bins).
- Relation to Ch.2 principles: no gradient crosses layer boundary; scalar prediction head replaced by readout from goodness landscape (not a trainable head). Skip connections don't prevent intra-layer collapse (Jing 2022) → RGL adds LN of hand-over rep + validation-based weight & depth selection (counteract fitting noise in deeper layers).

## 7. Full procedure [sec:rgl-procedure]
1. Standardize, split fit/val/test; t^(1)=y, u^(1)=x, l=1 (fit and val).
2. Range+grid of layer l from t^(l) (fit set); build population codes; init weights.
3. Train E epochs on softmax cross-entropy (context constant); after each epoch compute V^(l); retain best weights.
4. Restore best weights, freeze; compute r^(l), t^(l+1), u^(l+1)=[LN(ReLU(W_ctx u)); x] for fit and val.
5. If l<L: l+=1, go to 2.
6. Depth selection.

## 8. Depth selection & inference [sec:rgl-depth]
- k* = argmin_{k∈1..L} val MSE of ŷ^(k) (no gradient, no weight change).
- Inference for x: sweep layers 1..k*: z_ctx from context; goodness on layer's grid; r^(l) via softmax-mean; next context from same z_ctx via LN(ReLU(.)) concat x. ŷ=Σ_{l≤k*} r^(l)(x), then back-transform to original scale. True target never used at inference; train and test use the same comparison (candidates of same input ranked/weighted by goodness).

## 9. Hyperparameters/settings named in chapter
L=3; widths 64/32/16; M=41; K (population components; example K=16 in figure, default not stated in text); χ=4 (figures); B=32; E=100; Adam, η=3e-3 constant; a0=0.001; width ω=0.75·center spacing; LN eps=1e-8; init var 2/(d^(l)+K); splits 70/10/20; no bias, no regularization, no gradient clipping. Datasets mentioned: Diabetes Progression (Efron 2004; 442 samples; used in all chapter-3 examples), California housing (d=8; example), Bike Sharing, Auto MPG.

## 10. Stated limitations / open points (as written in chapter)
- Standardization stats include val set (minor leakage into selection).
- Quantile range not robust for n_fit<~1000; a0 fixed.
- One-hot positive: error up to Δ/2; ordinality only encouraged; HL-Gauss alternative not used.
- Range-limited predictions per layer.
- Candidate-free hand-over representation never trained-on; alternatives untested.
- Optimality results are population-level only.
- Lazy depth not eliminated on Diabetes (deeper layers contribute ~nothing); validation set small → noisy selection; single split per dataset.
