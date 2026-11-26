# Findings on variable naming

Findings from the review of `symbole.tex` against Chapter 3. Nothing in `symbole.tex` or the thesis text has been changed for these points.

## Existing entries that may mislead readers

1. **`y`, `y_j`, `\mathbf{y}^{(l)}`**: `y` is the regression target, but `y_j` and `\mathbf{y}^{(l)}` are hidden-unit activities. The target name clashes with the activation naming, and `\mathbf{a}_l` already names activations.
2. **`\mathbf{q}_t`, `\nu_t` (Adam)**: the second moment is usually written `v_t` and the gradient `g_t`. `\nu` is itself a common name for the second moment, so the two roles look swapped.
3. **`\boldsymbol{\xi}`**: a generic parameter tensor. `\theta` or `w` would be the usual choice, and `\xi` usually denotes noise or slack.
4. **`\theta`**: the goodness threshold. `\theta` almost always denotes the parameters in ML. The choice follows Hinton's paper but will confuse readers.
5. **`\tau_y`, `\tau(\mathbf{a})`**: a standard deviation. `\sigma` is expected, and `\tau` is only used because `\sigma` is the sigmoid.
6. **`\rho` (learning-rate floor) and `\gamma` (shrinkage)**: `\rho` usually means momentum, correlation or density, and `\gamma` a discount factor or scale.
7. **`t` (`tstep`)**: continuous training time in Chapter 2 but an update count in Chapter 3. It also sits next to `t_l`, the residual target, where `l` is a layer index.
8. **`\mathbf{G}_l` and `\mathcal{G}_l`**: the combined gradient and the goodness differ only in typeface.
9. **`\phi_\alpha` and `\boldsymbol{\varphi}_l`**: the leaky ReLU and the population code have near-identical glyphs. Both are kept because they are different objects.
10. **`P` and `\mathbf{P}_2`**: energy consumption and a weight block share a letter.
11. **`\mathbf{h}_l` and `\mathbf{h}^{(l)}`**: one entry covers both notations. One of them should be chosen.

## Open collisions in Chapter 3

These are left as they are until a naming decision is made.

- **`c`**: the class label in `symbole.tex`, but the candidate value was renamed to `v` in Chapter 3. The `c` entry is still in the symbol list.
- **`\beta_1, \beta_2` (Adam)** and **`\beta` (sharpness)**: the sharpness was renamed to `\chi`, so `\beta` is no longer used in Chapter 3 for it. The Adam entry stays.
- **`\kappa` (regularizer ratio)**: the widening of the candidate range was renamed to `\upsilon`. The regularizer entry stays.
- **`\alpha` (leaky ReLU slope)**: the `\alpha_j` in the convexity argument was renamed to `f_j`. The leaky ReLU entry stays.
- **`\mathbf{a}_l` (activations)**: used by Chapter 3 for the activity of the layer, consistently with `symbole.tex`.
- **`\mathbf{b}_l` (bias)**: used by Chapter 3 for the bias, consistently with `symbole.tex`.
- **`\mathbf{q}_t` (Adam second moment)**: no longer clashes with Chapter 3, since the expected two-hot distribution was renamed to `\bar{\boldsymbol{\varpi}}_l`.

## Choices in the Chapter 3 renaming

- **`\chi` for the sharpness**: the inverse temperature is usually `\beta`, but `\beta` is taken by Adam.
- **`v` for the candidate value**: `c` would be more natural, but it is the class label.
- **`\upsilon` for the widening**: a non-standard choice made to avoid `\kappa`.
