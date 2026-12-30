# Project 2 — Factor analysis (L06)

**2027-1.** The course supplies data-preparation code, model settings and a simulated-data generator in `supplied.py`. Section numbers refer to Murphy, *Probabilistic Machine Learning: Advanced Topics* ([Book 2](https://probml.github.io/pml-book/book2.html), online edition, December 10, 2025).

## 1. Dataset

[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Thirty people wore a smartphone while performing six activities, such as walking and sitting. Its accelerometer and gyroscope each measure three axes, giving six measurement channels.

The recordings are divided into 2.56-second windows. Each window is described by five statistics for each channel: mean, standard deviation, median absolute deviation, maximum and minimum. This gives 30 features per window. After standardization, extra Gaussian noise is added to the features of two fixed channels, representing two unreliable sensors. Training and test data contain different people.

## 2. Task

**How accurately can we reconstruct the original movement features when some of the measurement channels are unreliable?**

The input is a noisy vector of 30 features. The output is an estimate of the original 30 features. Both models are fitted to noisy training data, without being told which channels are unreliable. The original test features are available only for evaluation.

## 3. Performance measure

Root mean squared error (RMSE) between the reconstructed and original features of the test windows, across all 30 features in their standardized units. Lower is better.

## 4. Baseline

Probabilistic principal component analysis (PPCA, §28.3.2). It represents the movement features using a small number of hidden factors and assumes the same noise variance for all features. Its shared noise precision is fitted by maximum a posteriori (MAP) estimation with a Gamma prior. The reconstruction is the estimated contribution of the hidden factors, excluding measurement noise.

## 5. Foundational material

- L01: multivariate Gaussian distributions, conditioning and linear Gaussian systems (§§2.3.1–2.3.2).
- L06: expectation maximization (EM) and expected sufficient statistics (§6.5.3), and MAP estimation.
- PPCA: a linear Gaussian latent-variable model with isotropic observation noise (§28.3.2).

## 6. Methodological extension

**Factor analysis using EM** (§28.3.1, pp. 940–944).

Like PPCA, factor analysis describes the observed features using a small number of hidden variables:

```math
z\sim\mathcal N(0,I),\qquad x\mid z\sim\mathcal N(Wz+\mu,\Psi).
```

Here z contains the five latent factors, and W maps them to the 30 observed features. In PPCA, the noise covariance is Ψ = σ²I. In factor analysis, Ψ is diagonal, allowing each feature to have a different noise variance.

EM estimates the hidden factors in the E-step and updates the loadings and noise precisions in the M-step. Precision is the inverse of variance. A Gamma(1, 40) prior on each precision prevents excessively small residual variances and retains a closed-form M-step: each M-step sets ψⱼ to the expected squared residual of feature j plus 80/N, where N is the number of training windows. Both models use the same prior penalty per feature: PPCA ties the precisions together, whereas factor analysis estimates them separately. The reconstruction is μ + W E[z|x]. Factor analysis can learn to give less weight to features with large residual noise when estimating the latent factors. However, a large residual variance may also reflect genuine variation not captured by the common factors.

Paper: Rubin and Thayer (1982), [EM Algorithms for ML Factor Analysis](https://doi.org/10.1007/BF02293851).

## 7. Simulated dataset

The generator creates movement-like feature vectors from five Gaussian latent factors and a known loading matrix. It adds Gaussian measurement noise, with two channels receiving additional noise throughout the dataset. Simulated feature j has the position of real feature j, and the extra noise is on the same two channels as in the real data. The noise-free feature vectors provide the reconstruction reference.

The same RMSE comparison is used as for the real data. Gaussian conditioning with known generating parameters provides an independent reference for the reconstruction calculation.

## 8. What to calculate

**Supplied by the course**

- Data-preparation code. It downloads the original archive and returns the noisy training windows (7,352) and noisy test windows (2,947), each with the 30 standardized features; the original test windows, for scoring only; the feature names; and the person behind each window. The 30 features come in the order of the feature names: sensor, then statistic, then axis, that is, Acc mean X, Y, Z, Acc std X, Y, Z, Acc mad X, Y, Z, Acc max X, Y, Z, Acc min X, Y, Z, followed by the same 15 for the gyroscope, from Gyro mean X to Gyro min Z. Standardization uses the training windows. Which two channels were corrupted is not given to the models; you can find it from the test data, as on slide 3, but the models must not use it.
- The settings: K = 5 factors for both models. Factor analysis has a Gamma(1, 40) prior (shape 1, rate 40) on the precision 1/ψⱼ of each feature. PPCA has a Gamma(1, 1200) prior on its single precision 1/σ², the product of the 30 per-feature priors, so both models pay the same penalty per feature.
- The simulated-data generator. It returns 1,800 training and 700 test windows of 30 features from five Gaussian factors, the noisy and the original test windows, the true loading matrix W and each feature's true noise variance (two channels receive extra noise).
- The direct optimizer: a function that minimizes the same objective without EM, from a start you give it, and returns W, the noise variances and the objective value.
- The reference reconstruction for the simulated data, computed by conditioning the joint Gaussian of the factors and the features, with the true W and noise variances.

**The objective.** With μ the training mean, S = (1/N)Σₙ(xₙ − μ)(xₙ − μ)ᵀ the covariance of the training windows around it, N the number of training windows and C = WWᵀ + Ψ, both models minimize the mean negative log posterior

```math
\tfrac12\left[30\log 2\pi+\log\det C+\operatorname{tr}(C^{-1}S)\right]+\frac{40}{N}\sum_{j=1}^{30}\frac{1}{\psi_j},
```

where PPCA has ψⱼ = σ² for every feature.

**Baseline: PPCA, in closed form.** Take the eigenvalues λ₁ ≥ … ≥ λ₃₀ and eigenvectors U of S (`numpy.linalg.eigh`). Keep the r largest eigenvalues, with

```math
\sigma^2=\frac{N\sum_{\text{discarded}}\lambda+2\cdot 30\cdot 40}{N(30-r)},\qquad W=U_r(\Lambda_r-\sigma^2 I)^{1/2}.
```

Choose r as follows: start with r = 5; if λ_r ≤ σ², reduce r by one and recompute σ². No iteration is needed. The reconstruction of a window x is μ + W E[z | x].

**Factor analysis by EM.** Write the E-step and M-step yourself (§28.3.1).

- Start from the PPCA fit: its W, and ψⱼ = σ² for every feature.
- E-step: the expected statistics E[x zᵀ] and E[z zᵀ] over the training windows, using the current W and Ψ.
- M-step: W_new = E[x zᵀ] E[z zᵀ]⁻¹; then ψⱼ = rⱼ + 80/N, where rⱼ = [S − W_new E[x zᵀ]ᵀ]ⱼⱼ is the expected squared residual of feature j per window, computed with W_new. The 80/N is the prior's contribution.
- Stop when the objective decreases by less than 10⁻¹⁰ between iterations, or after 20,000 iterations.
- Record the objective at every iteration.

**Simulated data.** Fit both models. Compare EM's objective with the direct optimizer started from the PPCA fit. To check the reconstruction, run your reconstruction function with the true W and noise variances and μ = 0 (the simulated factors and noise have mean zero), and compare it with the reference reconstruction. Compute the RMSE of PPCA, of factor analysis, and of the reconstruction with the true model.

**Real data.** Fit both models to the noisy training windows, reconstruct the noisy test windows, and score against the original test windows.

**Scores and uncertainty.** RMSE over all 30 features of all test windows, in standardized units. Also report the RMSE of two trivial references: returning the noisy test window unchanged, and predicting the training mean (0 in every standardized feature). For each method's RMSE, report its delta-method standard error over test windows, sd(mₙ)/(2·RMSE·√n), with mₙ the window's mean squared error over the 30 features and n the number of test windows. Draw error bars at ±1 standard error and say so; an approximate 95% interval is the estimate ± 2 standard errors. For the difference between the methods, compute each window's mean squared error under each method, take the per-window differences dₙ and report their mean with the paired standard error sd(d)/√n. This treats windows as independent, but windows overlap in time and come from only nine people; with nine test people the uncertainty about new people cannot be estimated reliably.

**Keep for the slides:** the objective at every iteration, the fitted W, ψⱼ and σ², and the squared error of every feature in every test window under both methods.

## 9. Suggested toolkit

- **Baseline:** [`numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html) provides the eigenvalues and eigenvectors of the training covariance for the closed-form MAP-PPCA fit.
- **Factor analysis:** NumPy matrix operations and [`scipy.linalg.solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html) provide the building blocks for the EM updates and Gaussian posterior. The supplied direct optimizer checks the same MAP objective.
- **Evaluation:** `numpy.sqrt(numpy.mean((prediction - target)**2))` computes RMSE over the reconstructed features.

## 10. Presentation template

Your presentation has exactly these 16 slides, in this order, with these titles. Slide 1 is not scored; slides 2–16 are each scored from 0 to 2, in half points (30 in all).

- **The slide shows**: what must be visible. Figures need labelled axes; equations need every symbol defined on the slide; a score or a difference between methods needs its uncertainty and how it was computed. Examples chosen for a figure (a window, a gap, an image) are chosen by a rule stated on the slide.
- **Full marks when you explain**: the two points, (1) and (2), that you must explain aloud. One of the two earns 1.
- No title presupposes which method does better. A tie or a loss for the new method earns full marks if the slide is correct and your claim matches the numbers.

Notation: x holds the 30 features of a window (noisy when it is the model's input); z holds K = 5 hidden factors; W is the 30 × 5 loading matrix; μ the mean; PPCA has noise covariance σ²I, factor analysis has Ψ = diag(ψ₁, …, ψ₃₀); N is the number of training windows; β = 40 is the rate of the Gamma(1, 40) prior on each precision.

| Slide | Title (question) | The slide shows | Full marks when you explain |
|---|---|---|---|
| 1 | How accurately can we reconstruct the original movement features when some of the measurement channels are unreliable? | Diagram: the noisy 30-feature vector of one window goes in, an estimate of the original 30 features comes out. The two methods named (PPCA; factor analysis using EM) and the one performance measure (test RMSE). | (1) The models receive only noisy features, and are not told which channels are unreliable. (2) The original test features are held back and used only for scoring. |
| 2 | What do the 30 features of one smartphone window measure, and which people are in the training and test data? | Heat map of the 30 standardized features for about 20 noisy training windows (rows windows; columns the 30 features in the order `load_data` returns them; labels and colour bar). Table: numbers of people, activities (six, given in section 1), training windows, test windows; training and test people differ. | (1) Where the 30 numbers come from: 6 channels × 5 statistics of one 2.56-second window. (2) Why the test set holds different people: the score must measure reconstruction for new people. |
| 3 | What does corrupting two channels do to the features, and what is the RMSE we will report? | Bar chart over the 30 features: standard deviation of (noisy − original) on the test windows. Scatter for one corrupted and one uncorrupted feature (noisy against original, about 500 test windows). Equation: RMSE over all 30 standardized features, symbols defined. The RMSE of two trivial references on the test windows: the noisy input returned unchanged, and the training mean (0 in every feature). | (1) Which features are corrupted and what the noise does to them (read from the bar chart, not told to the models). (2) What the RMSE number means in standardized units. |
| 4 | What model does PPCA assume for a window's 30 features, and how does it reconstruct the original features from a noisy window? | Diagram z → x with a plate for the N windows. Equations: z ~ N(0, I); x given z ~ N(Wz + μ, σ²I); E[z given x]; reconstruction μ + W E[z given x]; symbols defined. Schematic sketch (not fitted values): 30 features each with the same noise bar σ². | (1) One shared σ² means every feature is trusted equally. (2) The reconstruction is the contribution of the factors, excluding the noise; the formula for E[z given x] comes from conditioning the joint Gaussian of z and x (L01). |
| 5 | How is the PPCA baseline fitted to the noisy training data? | Plot: eigenvalues of the training covariance in decreasing order, the 5 retained marked, the fitted σ² as a horizontal line. Equations: W from the top eigenvectors and eigenvalues; σ² as the mean of the discarded eigenvalues plus the contribution of the Gamma prior. | (1) What the retained directions and the discarded eigenvalues mean. (2) What the prior adds to σ² and why, and why this fit needs no iteration. |
| 6 | What does factor analysis change relative to PPCA, and why might that help when two channels are unreliable? | The two models side by side: x given z ~ N(Wz + μ, Ψ) with Ψ = diag(ψ₁, …, ψ₃₀) against σ²I; the 30-feature schematic sketch (not fitted values) with a different noise bar per feature; the Gamma(1, 40) prior on each precision; number of free noise parameters (1 against 30). | (1) A feature with large ψⱼ is given less weight when the factors are estimated. (2) A large ψⱼ may also be genuine variation the 5 factors do not capture, and neither model is told which features are corrupted. |
| 7 | How do we compute the distribution of one window's hidden factors when each feature has its own noise variance? | The joint Gaussian of (z, x) with its covariance blocks; the results E[z given x] = B(x − μ), Cov[z given x] = (I + WᵀΨ⁻¹W)⁻¹, B = (I + WᵀΨ⁻¹W)⁻¹WᵀΨ⁻¹. Heat map of B (5 × 30) for the model fitted on simulated data, columns labelled by feature. | (1) How the formulas follow from conditioning a joint Gaussian (L01). (2) How Ψ⁻¹ inside B makes noisy features count less, and why the posterior covariance does not depend on x. |
| 8 | What does the E-step compute for factor analysis, and what does it hand to the M-step? | On centred training data with S the training covariance: E[x zᵀ] = S Bᵀ and E[z zᵀ] = Cov[z given x] + B S Bᵀ, symbols defined. Flow diagram E-step → M-step → repeat, marking what passes between them. | (1) The M-step needs the expected statistics, not the hidden z itself (L06). (2) E[z zᵀ] contains the posterior covariance as well as the product of means, which is the uncertainty about z, and the E-step uses the current W and Ψ. |
| 9 | How does the M-step update the factor loadings and each feature's noise variance, and what does the prior on the noise add? | Equations: W_new = E[x zᵀ] E[z zᵀ]⁻¹; ψⱼ = rⱼ + 2β/N with rⱼ the expected squared residual of feature j per window (defined), β = 40, so the prior adds 80/N. A mark showing what the prior term does as N grows. | (1) The W update is a regression of x on z using expected statistics (L06), and the M-step has a closed form. (2) The 80/N term prevents very small variances and vanishes as N grows. |
| 10 | On simulated data, does every EM iteration increase the log posterior, and does EM reach the same answer as an independent optimizer? | The generator in one line (five Gaussian factors, known W, noise with two channels extra noisy; numbers of training and test windows). Plot: the objective (mean negative log posterior, prior included) against iteration for the student's EM, iteration count and stopping rule written on it. Table: objective at EM, at the supplied direct optimizer of the same objective, and their difference. | (1) The objective never increases under EM, so a rise would reveal an error. (2) Agreement with the direct optimizer supports the implementation, but cannot show that the point is a global optimum. |
| 11 | On simulated data, does the reconstruction match the one computed directly from the true model? | Table over the simulated test windows (number stated): largest absolute difference between the student's reconstruction and the supplied reference reconstruction by Gaussian conditioning with the generating W and noise variances, and the tolerance used (for example 10⁻¹⁰). Scatter for one feature: student against reference, identity line. | (1) What the reference computes differently (conditioning the joint Gaussian in the observed coordinates), so equal answers from two routes check the E-step. (2) What a mismatch beyond rounding would mean. |
| 12 | On simulated data, does factor analysis find which features are noisiest, and how close do the two methods come to the reconstruction made with the true model? | Left: fitted ψⱼ (factor analysis) against the true noise variance of each feature, log axes, identity line, PPCA's single σ² as a horizontal line. Right: bar chart of test RMSE for PPCA, factor analysis and the known-model reference (generating W and noise variances), with an uncertainty on each bar (method stated). | (1) ψⱼ can be compared with the truth but W cannot be compared entry by entry, since only the subspace and WWᵀ are determined; and whether any offset from the identity line is accounted for by the prior's 80/N. (2) The known-model RMSE is the floor, and what the gap of each method above it measures. |
| 13 | How do the test RMSE of PPCA and of factor analysis compare on the real smartphone data, and is the difference larger than its uncertainty? | Settings table for both models (K = 5, same noisy training windows, same per-feature prior penalty, same test windows). Bar chart of test RMSE for the two methods; the paired per-window difference (PPCA minus factor analysis) with an uncertainty (method stated). | (1) What the difference and its uncertainty allow us to conclude (win, tie or loss) and what they do not. (2) Why the comparison is fair: identical data, K and penalty, and only the noise model differs. |
| 14 | In which of the 30 features does each method reconstruct better or worse? | Grouped bar chart of per-feature RMSE on the test windows: 30 features in the order `load_data` returns them on the x-axis, one bar per method, the corrupted features highlighted (identified from slide 3). | (1) Where the methods differ: the corrupted features, the others, or both. (2) Whether this pattern fits or does not fit factor analysis giving less weight to noisy features. |
| 15 | Does factor analysis assign larger noise variance to the unreliable channels in the real data? | The 30 fitted ψⱼ (log axis, features in the order `load_data` returns them, corrupted channels highlighted) with PPCA's single σ² as a horizontal line. | (1) What a large ψⱼ says about a feature and its two possible causes: added noise, or genuine variation not shared with the factors. (2) How this pattern explains or fails to explain the comparison on slides 13 and 14. |
| 16 | What should we remember? | A few short text points (the only slide that may carry text). | (1) The points follow from earlier slides: what factor analysis changes, how EM computes it, what the simulated checks established. (2) The real-data result is stated with its uncertainty and at the strength the numbers support, including a tie or a loss for factor analysis. |
