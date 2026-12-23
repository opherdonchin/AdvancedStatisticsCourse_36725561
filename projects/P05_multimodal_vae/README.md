# Project 5 — Multimodal variational autoencoders (L12)

**2027-1.** The course supplies data-preparation code, model settings and a simulated-data generator in `supplied.py`. The original dataset is downloaded from the link below rather than redistributed. Section numbers refer to Murphy, *Probabilistic Machine Learning: Advanced Topics* ([Book 2](https://probml.github.io/pml-book/book2.html), online edition, December 10, 2025).

## 1. Dataset

[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Thirty people wore a smartphone while performing different activities. The phone records acceleration with an accelerometer and angular velocity with a gyroscope. Each sensor measures three axes. Acceleration is in units of g (standard gravity, 9.80665 m/s²) and angular velocity in rad/s.

The two types of measurements (modalities) are recorded at the same times, at 50 Hz. Each 2.56-second window contains 128 samples per channel, and consecutive windows overlap by 50 %. In the proposed representation, averaging blocks of eight samples gives 48 features for each modality. Training and test data contain different people.

## 2. Task

**Given a window of accelerometer measurements, what gyroscope measurements are likely to accompany it?**

The input is the 48 acceleration features of a new window. The output is a joint probability distribution over its 48 gyroscope features. Both sensor signals are available during training, but only acceleration is available when making the prediction.

## 3. Performance measure

Mean conditional log score on the test data: the negative log predictive density assigned to the actual gyroscope features, given the acceleration features.

To obtain the predictive density, both methods average the decoder likelihood over samples of the hidden representation. The logarithm is taken after averaging. Both models use the same sampling settings.

## 4. Baseline

A standard variational autoencoder (VAE), as in L12, trained on the two sensors' features combined into one vector.

Its encoder normally receives all features. At prediction time, the missing gyroscope features are replaced by their training-set means. The encoder then estimates a latent distribution, and the decoder predicts the gyroscope features. This provides a simple way of using a standard VAE when part of its input is missing.

## 5. Foundational material

- L01/L03: combining Gaussian information and conditional independence (§§2.3.1–2.3.2, 4.2.1).
- L09: amortized variational inference and differentiable Gaussian sampling (§§10.1.5, 10.2.1).
- L12: the VAE, its encoder, decoder and evidence lower bound (ELBO) (§§21.1–21.2).
- L04: log score (§14.2.1).

## 6. Methodological extension

**Multimodal VAE with product-of-experts inference** (§21.3.3, pp. 800–802).

The model assumes that both sensors measure different aspects of the same underlying movement. A shared latent variable z generates the acceleration features x_A and the gyroscope features x_B:

```math
p(z,x_A,x_B)=p(z)p_A(x_A\mid z)p_B(x_B\mid z).
```

Each sensor has its own encoder and decoder. Instead of replacing missing inputs with arbitrary values, each encoder supplies a Gaussian factor (an expert) that contributes information about z. The factors represent likelihood-like information, rather than complete single-sensor posteriors. They combine with the prior by multiplying Gaussian factors, as in Gaussian sensor fusion.

Training combines the ELBO for three input sets: acceleration alone, gyroscope alone and both together. At prediction time, only the acceleration expert contributes information about z. The gyroscope decoder then gives the predictive distribution. The network and training settings will be supplied.

Reading note on §21.3.3: in eq. 21.46 (p. 802) the expert is q̃(z|x_m), an approximation of the ratio p(z|x_m)/p(z), which the book calls the "marginal posterior ratio"; eq. 21.47 multiplies it with the prior (m = 0), so the prior is counted once. The next sentences write q(z|x_m) without the tilde and speak of "expert posterior precisions". The book does not say so, but these are consistent only if q(z|x_m) is read as prior × expert, the single-sensor posterior. Taking q(z|x_m) as the expert would count the prior more than once.

Paper: Wu and Goodman (2018), [Multimodal Generative Models for Scalable Weakly-Supervised Learning](https://arxiv.org/abs/1802.05335).

## 7. Simulated dataset

The generator creates a two-dimensional Gaussian latent variable and two different sets of observations from it using fixed linear transformations and independent Gaussian noise (standard deviation 0.5, the constant `NOISE_SD`). The two sets play the roles of acceleration and gyroscope measurements.

For this linear Gaussian model, the exact conditional distributions are known. They provide a reference for checking the combination of Gaussian experts and the predicted distribution of the missing modality. The same conditional log score is used as on the real data.

## 8. What to calculate

**Supplied by the course**

- Data-preparation code. It downloads the original archive and, for each window, takes the body acceleration and body gyroscope signals (three axes, 128 samples each), averages blocks of 8 samples, and standardizes each axis with training statistics. It returns x_A and x_B (48 features each) for the 7,352 training and 2,947 test windows, and the person behind each window.
- For the raw signals on slides 1 and 2: `supplied._array(supplied._open_har(data_dir), "train/Inertial Signals/body_acc_x_train.txt")` returns the 128 raw samples of every training window for one channel (body_acc or body_gyro, axes x, y, z; `test/…_test.txt` for test windows), in the window order of `load_data`.
- The settings. Latent dimension 4 on the real data and 2 on the simulated data. Every encoder and decoder is a network with one hidden layer of 64 units and ReLU. The decoder's distribution for each feature is Gaussian with fixed standard deviation 0.5 (`DECODER_SD`), not learned. Training uses Adam (learning rate 0.001), batches of 128 and 50 epochs with a fixed seed. Scores use S = 256 draws.
- The simulated-data generator. It draws z with two coordinates from N(0, I) (z is not returned) and returns 3,000 training and 600 test examples of x_A = W_A z + noise and x_B = W_B z + noise, four features each, the noise standard deviation and the matrices W_A and W_B. The noise standard deviation is 0.5 (`NOISE_SD`), a constant separate from the decoder standard deviation `DECODER_SD`, which has the same value.
- The exact reference for the simulated data: the posterior distribution of z given x_A (and given x_A and x_B), and the conditional distribution of x_B given x_A, by direct conditioning of the joint Gaussian.

**Baseline: standard VAE.** One encoder takes the 96 features [x_A, x_B] and outputs the mean and log variance of z (independent coordinates); one decoder outputs the means of both sensors' features. Train on the negative ELBO with one draw of z per example. At prediction time, replace x_B by its training mean, feature by feature.

**Multimodal VAE.** Write the product of experts yourself.

- Each sensor's encoder outputs, for every latent coordinate, a mean m and a precision p = softplus(output) + 10⁻⁶.
- Combine with the prior N(0, I), counted once: precision 1 + Σ p, mean Σ p m / (1 + Σ p), over the experts present.
- Each sensor has its own decoder.
- The training loss is the sum, with equal weights, of the negative ELBOs for x_A alone, x_B alone, and both, with one draw of z each.
- At prediction time only the acceleration expert and the prior are used.

**The score.** For each test window, draw z₁, …, z_S from the method's distribution of z given x_A, evaluate the density of the actual x_B under the decoder (Gaussian, standard deviation 0.5 per feature) for each draw, and take the log of the average (`torch.logsumexp` minus log S). Use the same random seed for both methods. Recompute with 512 draws.

**Simulated data.** First check the expert combination without learning: build exact experts from W_A, W_B and the noise variance (precision W_Aᵀ W_A / 0.25, precision times mean W_Aᵀ x_A / 0.25), combine them with the prior, and compare with the exact posterior; then compare the resulting distribution of x_B given x_A, and its score, with the exact conditional. These exact experts have full 2 × 2 precision matrices, while the learned experts output one precision per latent coordinate (a diagonal precision matrix), so this check tests the combination arithmetic, not the diagonal restriction. Then train both learned models and compare their scores with the exact one.

**Real data.** Train both models and score the test windows.

**No-input reference (real data).** Also score an independent Gaussian for each of the 48 gyroscope features, with the training mean and standard deviation of that feature, which ignores the acceleration. It shows whether conditioning on the acceleration helps at all.

**Scores and uncertainty.** Report the mean score over test windows with its standard error over test windows, sd/√n. Draw error bars at ±1 standard error and say so; an approximate 95 % interval is the estimate ± 2 standard errors. For the difference between the methods, take the per-window differences dₙ and report their mean with the paired standard error sd(d)/√n, and the mean difference for each test person. Windows overlap in time and come from only nine people, so the standard error understates the uncertainty.

**Keep for the slides:** the training objective per epoch, the parameter counts, and every test window's score under both methods with its person.

## 9. Suggested toolkit

- **Networks:** PyTorch's [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html), `torch.nn.Sequential` and `torch.optim.Adam` provide the main building blocks for the encoders, decoders and training loop of both models.
- **Latent distributions:** [`torch.distributions.Normal`](https://docs.pytorch.org/docs/stable/distributions.html#normal), its `rsample()` and `log_prob()` methods, and `torch.distributions.kl_divergence` support Gaussian sampling, likelihoods and the ELBO. The product of Gaussian experts itself is a short calculation using tensor arithmetic: add precisions and compute the precision-weighted mean. `torch.nn.functional.softplus` can keep the expert precisions positive.
- **Evaluation:** Sum the decoder log probabilities over the target features, then use [`torch.logsumexp`](https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html) across latent draws and subtract the logarithm of the number of draws. This gives the log of the averaged predictive density.

## 10. Presentation template

Your presentation has exactly these 16 slides, in this order, with these titles. Slide 1 is not scored; slides 2–16 are each scored from 0 to 2, in half points (30 in all).

- **The slide shows**: what must be visible. Figures need labelled axes; equations need every symbol defined on the slide; a score or a difference between methods needs its uncertainty and how it was computed. Examples chosen for a figure (a window, a gap, an image) are chosen by a rule stated on the slide.
- **Full marks when you explain**: the two points, (1) and (2), that you must explain aloud. One of the two earns 1.
- No title presupposes which method does better. A tie or a loss for the new method earns full marks if the slide is correct and your claim matches the numbers.

Notation: x_A = the 48 acceleration features of a window (3 axes × 16 block means); x_B = the 48 gyroscope features; z = the latent variable; "score" = mean over test windows of the negative log predictive density of the actual x_B given x_A (lower is better).

| Slide | Title (question) | The slide shows | Full marks when you explain |
|---|---|---|---|
| 1 | Given a window of accelerometer measurements, what gyroscope measurements are likely to accompany it? | One test window as two panels: the three acceleration channels (labelled "given") and the three gyroscope channels (labelled "to predict", drawn for both methods as bands of plausible traces, each band labelled with its method, not one curve); axes: block index and sensor unit. The names of the two methods and the one performance measure. | (1) The answer asked for is a whole probability distribution over the 48 gyroscope features, not one predicted trace. (2) The gyroscope is recorded during training but is unavailable when the prediction is made. |
| 2 | What do the accelerometer and gyroscope records of one 2.56-second window look like, and which people are in the training and test data? | Plot: one window, 3 acceleration and 3 gyroscope channels of 128 samples each, with the 16 block means (blocks of 8 samples) overlaid. Table: windows and people in training and in test; no person in both; the unit of each sensor. | (1) How 128 samples per channel become 16 block means, 3 × 16 = 48 features per sensor, and what each sensor measures (acceleration, rotation rate). (2) Why the split is by person: a new person is the realistic case, and overlapping windows would leak in a random window split. |
| 3 | How is a predicted distribution for the gyroscope features turned into one number that says how good it is? | Equation: score = −(1/N) Σₙ log [ (1/S) Σₛ Π over j of Normal(x_B,j ; decoder mean_j(z_s), σ²) ], z_s drawn given x_A alone; symbols defined (N windows, S draws, σ the decoder standard deviation as supplied). Diagram: draws of z, decoder, density of the actual x_B, average, log. | (1) The average over draws of z is taken before the logarithm, because the predictive density is an average over z; averaging logs gives a different quantity, a smaller log density, hence a larger score. (2) Lower is better, and both methods use the same S draws and settings so the comparison is fair. |
| 4 | How does the standard VAE from L12 predict the gyroscope features when its encoder expects acceleration and gyroscope together? | Diagram (training): the concatenated 96-vector [x_A, x_B] goes through the encoder to the mean and SD of z, a sample of z, and the decoder reconstructing both sensors. Diagram (prediction): [x_A, training mean of x_B] through the encoder, z, decoder, gyroscope part. Equation: ELBO = reconstruction terms for x_A and x_B minus KL(q(z given x) to p(z)), symbols defined. | (1) What the two ELBO terms do. (2) What the mean fill does to the encoder's input: at prediction time the gyroscope part is a training mean rather than a recording, so the input differs from the inputs seen in training, and why this may matter (not that it does). |
| 5 | What does the multimodal VAE assume about how the acceleration and gyroscope features are generated? | Graphical model (z with arrows to x_A and x_B) and the equation p(z, x_A, x_B) = p(z) p_A(x_A given z) p_B(x_B given z), the two decoders labelled; beside it the baseline's generative model (one decoder for the concatenated vector, each feature Gaussian with fixed SD) and its inference network. What the two models share and where they differ, stated on the slide. | (1) In words: both sensors are noisy views of one underlying movement and are independent given z. With fixed-SD Gaussian decoders that treat each feature independently, this holds in both models; they differ in the inference network and the training objective. (2) Both generative models define a distribution of z given x_A alone; only the multimodal VAE has an inference network that computes it without x_B (the acceleration expert with the prior), and the gyroscope decoder then predicts. |
| 6 | How do the two sensors' Gaussian experts combine with the prior into one distribution over the shared hidden variable, and why is the result Gaussian? | Diagram: the prior N(0, I) and one expert per sensor (mean and precision from each encoder) multiplied into one Gaussian. Three-line calculation: add the log densities, add the quadratic terms (precisions) and the linear terms (precision times mean), read off precision = I + P_A + P_B and mean = (P_A μ_A + P_B μ_B) divided by the precision; the same with the B expert absent. | (1) Each expert is likelihood-like information about z, not a complete posterior, and the prior is counted once. (2) Why the log densities add and the precisions and precision-times-mean terms add, so that the case "only the acceleration expert is present" is a one-line change, not a new model. |
| 7 | How is the multimodal VAE trained, given that only one sensor will be present when it is used? | Equation: the training objective, the sum of three ELBOs for the input sets A alone, B alone and A with B, each with its KL term and reconstruction term(s) for the sensors present. Diagram: which encoders feed each of the three terms; the two decoders shared by all three. | (1) Why a single ELBO on both sensors would not be enough: the acceleration expert alone would never be trained to give a useful distribution of z, yet that is the expert used at prediction time. (2) What each of the three terms makes the networks learn, and how the joint term ties the acceleration expert's latent space to the gyroscope decoder, given that no term trains the gyroscope decoder on z from the acceleration expert alone (each term reconstructs only the sensors present). |
| 8 | At prediction time, what differs between the two methods, and what is the same? | Two-column diagram. Baseline: [x_A, mean of x_B], one encoder, z draws, decoder. Multimodal: x_A, acceleration expert with the prior, z draws, gyroscope decoder. Common: the same number of draws and the density formula of slide 3. One-row table: trainable parameters and number of training-objective terms of each method. | (1) The only designed difference is how the distribution of z is obtained from x_A. (2) The methods also differ in parameter count and training objective, so a score difference cannot be assigned to the handling of the missing input alone. |
| 9 | How is the simulated dataset generated, and why does it have an exactly known answer? | Equations: z ~ N(0, I) (two dimensions); x_A = W_A z + noise; x_B = W_B z + noise; independent Gaussian noise with the stated SD; the supplied W_A and W_B as small matrices or heat maps. Scatter of a few x_A and x_B channels (training set); numbers of training and test examples. Exact results: posterior of z given x_A (Gaussian, precision I + W_Aᵀ W_A / s²) and the Gaussian predictive distribution of x_B given x_A (mean and covariance). | (1) Why this linear Gaussian model has a closed-form posterior and conditional distribution (Gaussian sensor fusion, L01 and L03). (2) Why the score of slide 3 can be evaluated exactly here, giving a reference value for the learned methods. |
| 10 | On simulated data, does combining the experts reproduce the exact posterior distribution of the shared hidden variable? | Using the known (not learned) experts built from W and the noise SD: scatter of the fused posterior mean against the directly conditioned mean for the test examples (both latent coordinates, identity line), for A alone and for A with B. Table: largest absolute difference in mean and in covariance. | (1) How the experts' precisions and information vectors are built from W and the noise SD, and why agreement to near machine precision is expected; the check uses full precision matrices, while the learned experts are diagonal, so it tests the combination arithmetic only. (2) What a mismatch would indicate (for example counting the prior twice, or confusing precision with variance). |
| 11 | Does the predicted distribution of the gyroscope features, built from the acceleration expert, match the exact conditional distribution on simulated data? | The predicted mean and covariance of x_B given x_A, computed through the posterior of z and then the gyroscope map, against the direct conditional of the joint Gaussian: scatter of predicted mean against direct mean for the test examples (identity line); table of largest differences in mean and covariance; the exact (oracle) conditional log score on the simulated test set as one number. | (1) Uncertainty about z adds a term W_B Σ W_Bᵀ to the noise covariance of x_B, so the predicted distribution is wider than the noise alone. (2) This exact calculation is the standard against which the learned score is read. |
| 12 | Did both methods train stably on the simulated data, and how close do their scores come to the exact reference? | Two small panels of training objective against epoch, one per model (marked "not comparable in height"). Table: simulated test scores for the oracle, the multimodal VAE and the standard VAE; number of test examples; the paired difference between the two learned methods with its standard error; the learned methods' scores recomputed with twice as many draws; parameter counts of the two models. | (1) Training behaved (decreasing, levelling off, no divergence), and the two objectives cannot be compared in height because one is a single ELBO and the other a sum of three. (2) How to read each learned score against the oracle (the gap is learning and approximation error, not automatically a bug) and whether the learned methods are separated given the stated uncertainty. |
| 13 | How do the two methods' scores on the gyroscope features of people not seen in training compare on the real smartphone data? | Table: real test scores for the standard VAE and the multimodal VAE; the paired difference with its standard error over test windows (method stated); the scores with twice as many draws; the score of the no-input reference (section 8). Plot: histogram of the per-window score difference, zero marked. Numbers of test windows and people. | (1) Lower is better: which method has the lower score and by how much relative to its uncertainty, and whether either beats the no-input reference. (2) Test windows overlap in time and come from only a few people, so the standard error understates the real uncertainty. |
| 14 | Is the difference between the methods similar across the individual test people? | The difference in mean score (multimodal minus standard) for each test person, one point per person, zero line marked, people ordered by difference. | (1) Whether one sign appears for every person or only for some. (2) What that says about how far the pooled result can be trusted for a new person. |
| 15 | How do the simulated and real results compare, and what differences between the two datasets could account for what we see? | Two-column table: for each dataset, which of the multimodal model's assumptions hold (one shared latent variable; Gaussian noise of known size; linear maps; exact reference available) and the observed outcome of each method relative to the other (on simulation also to the oracle). A short list of candidate reasons, each marked "tested here" (with its figure) or "conjecture". | (1) Separating what the data show (scores and their uncertainty) from what the student only suspects. (2) Which assumption of the multimodal model is plausible to fail for real sensors (for example one shared latent variable, fixed noise SD, diagonal expert precisions). |
| 16 | What should we remember? | A few short text points (the only slide that may carry text). | (1) The points follow from earlier slides: how mean filling and the product of experts each handle a missing sensor, what the simulated checks established. (2) The real-data result is stated with its uncertainty and one limit, at the strength the numbers support, including a tie or a loss for the multimodal VAE. |
