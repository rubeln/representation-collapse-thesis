Kept: real goodness function `mean(h²)`, contrast between good and bad data (true residual vs. wrong candidate values for the same input), strictly local updates (greedy layer-wise, nothing propagated backwards), input skip connections into every layer, residual passing down the cascade.

Design (simplified version of `../ff_residual_goodness_landscape_opt`):

- Bump-coded candidate values. A scalar label in one input channel is both drowned out by the feature channels and makes sum(relu(·)²) convex in that scalar — so the goodness provably cannot have an interior maximum at the true value. Encoding the candidate as 16 Gaussian activations (population code) removes both problems and lets each layer shape a genuinely peaked goodness profile.
- Quantile candidate grid per layer: 41 evenly spaced candidates (and the bump centres) span the 0.1 %–99.9 % quantile range of the residual the layer models, so skewed targets are not clipped and deeper layers get a grid that matches their smaller residual.
- Contrastive goodness over all candidates of the same input. The grid value nearest to the true residual is the positive, the other 40 candidates are negatives, and they are contrasted through `softmax(β·G)` with a cross-entropy loss (the multi-negative form of SymBa's `softplus(G_neg − G_pos)`). No threshold θ and no hand-tuned negative sampler. `dL/dG_k = β(p_k − [k = k*])` is local to the layer.
- Inference = goodness-weighted mean over candidates: the softmax of `β·G` over the grid is the layer's distribution over values, and its mean is the layer's prediction.
- Per-layer training: mini-batch Adam with a constant learning rate; after every epoch the readout is evaluated on the validation split and the weights with the lowest validation MSE are kept. The cascade depth used at inference is chosen on the validation split.

Left out compared to `_opt` (the reduced model as a whole still beats `ff_res_distance_aware_neg_sampling`): bias term, two-hot targets, cosine learning-rate decay, weight decay, gradient clipping, range padding, closed-form gain/offset calibration of each layer's readout, checkpointing only every `--eval-every` epochs.

Workflow: `python3 generate_data.py`, `python3 train.py`, `python3 predict.py` (all from this folder). Models trained by `_opt` or by earlier versions of this project are not compatible and must be retrained.

## Performance tracking

`train.py` records FLOPs and memory footprint per dataset/target via `perf_tracker.py` and writes them to `performance/` (`performance_summary.csv` plus one `<Dataset>_<Target>_forward_forward.json` with cumulative FLOPs after each layer). FLOPs are measured by running one update / one inference on deep copies of the model with FLOP-counting arrays (matmul = 2·k per output, other arithmetic = 1 per element) and multiplying by how often it ran; `flops_train` are the goodness updates (incl. the nearest-candidate targets), `flops_checkpoint` the validation checkpoint evaluations and the propagation of the validation residual, `flops_freeze` the per-layer readout that produces the next residual, `flops_eval` depth selection and test profiling. Memory columns: parameter / optimiser-state / buffer bytes, peak heap of one one-batch layer update and of one inference call (`tracemalloc`), process RSS. Not counted: RNG, indexing/copies, Python overhead.

## Thesis figures

`plotting/fig_rgl_softmax_onehot.py`, `plotting/fig_rgl_gradient_signal.py`, `plotting/fig_rgl_validation_checkpoint.py` and `plotting/fig_rgl_spectrum.py` (shared helpers in `plotting/common.py`) write the PDFs to `../plots/ff_residual_goodness_landscape/`; run each from `plotting/` with `../../.venv/bin/python <script>.py` (needs the `data/*.npz` from `generate_data.py`). They only log/plot; the model and training code are untouched.