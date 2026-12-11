# Project 4 — Bayesian inference in the last layer of a neural network (L10)

**2027-1.** The course supplies the prepared data, model settings and simulated-data generator in `supplied.py`. Section numbers refer to Murphy, *Probabilistic Machine Learning: Advanced Topics* ([Book 2](https://probml.github.io/pml-book/book2.html), online edition, December 10, 2025).

## 1. Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). The dataset contains 60,000 training images and 10,000 test images of clothing items, such as shirts, shoes and bags. Each is a 28 × 28 grayscale image with one of ten category labels.

The two methods share the same training data, preprocessing, trained feature extractor and fitted final layer.

## 2. Task

**What is the probability that a new clothing image belongs to each of the ten categories?**

The input is a single image. The output is a vector of ten class probabilities, which sum to one. The task is to predict probabilities, not simply to select the most likely class.

## 3. Performance measure

Mean log score on the Fashion-MNIST test data: the negative log probability assigned to the correct clothing category. Lower is better.

## 4. Baseline

A convolutional neural network (CNN), as in L10. Most of the network converts the image into a vector of features. Its final layer uses these features to predict the class probabilities through a softmax function.

The baseline uses a single fitted set of final-layer weights (the MAP estimate under a Gaussian prior).

## 5. Foundational material

- L05: multinomial logistic regression and softmax (§15.3.2).
- L07: Laplace approximation and posterior predictive probabilities (§§7.4.3, 15.3.5–15.3.6).
- L10: neural networks, nonlinear features and convolutions (§§16.1, 16.2.1–16.2.3, 16.3.2).
- L04: log score (§14.2.1).

## 6. Methodological extension

**Bayesian last-layer inference using the Laplace approximation** (§17.3.5, pp. 654–655).

A neural network can be viewed as a feature extractor h(x) followed by a regression model with logits W h(x) + b. Instead of using just one value for the final-layer parameters W and b, the Bayesian method represents uncertainty about them. The earlier layers remain fixed.

Since the last layer is a generalized linear model, the Laplace approximation from L07 can be applied to its parameters. It gives a Gaussian approximation centered at the posterior mode, with covariance equal to the inverse Hessian of the negative log posterior.

Class probabilities are computed for samples of the final-layer parameters and then averaged. This gives a predictive distribution that takes uncertainty in the final layer into account. The architecture, prior and sampling settings will be supplied.

Paper: Kristiadi, Hein and Hennig (2020), [Being Bayesian, Even Just a Bit, Fixes Overconfidence in ReLU Networks](https://proceedings.mlr.press/v119/kristiadi20a.html).

## 7. Simulated dataset

The generator creates two-dimensional inputs x and a known nonlinear feature, h(x) = x₁² + x₂² − 1. A logistic model generates binary labels from this feature using known coefficients.

This is a small version of the same prediction problem, with a fixed feature extractor and only two final-layer parameters. A supplied numerical integration over those two parameters provides a reference for checking the Laplace approximation and predicted probabilities. Log score is again the performance measure.

## 8. What to calculate

**Supplied by the course**

- A network training function. It builds the CNN (two convolution layers, with 8 and 16 filters of size 3 × 3, each followed by ReLU and 2 × 2 max pooling; then a layer of 16 features with ReLU; then the final layer with 10 outputs). It selects 1,200 training images per category (12,000 in all) with a fixed seed and trains for 6 epochs with Adam (learning rate 0.001, batches of 128, cross-entropy loss). Run it once, save the network and its training loss with `save_network(network, path, loss_per_epoch)`, and submit the saved file. The notebook trains only if the saved file is absent; everything after it loads that file with `load_network`, which returns the loss as `network.loss_per_epoch`.
- For the example images on slide 2: `supplied._load_fashion(data_dir)` returns the Fashion-MNIST training and test sets, and `supplied._training_subset(train)` the fixed 12,000-image training subset.
- A feature function. It returns the 16 features h(x), with a constant 1 added for the bias, for the 12,000 training images and the 10,000 test images: 17 columns, column 0 the constant 1 and columns 1–16 the features.
- The settings: a Gaussian prior with mean 0 and variance 1 on each of the 170 final-layer parameters (10 × 16 weights and 10 biases); S = 256 draws.
- The simulated-data generator. It returns 100 training and 600 test points: inputs uniform on [−1.5, 1.5]², the feature h(x) = x₁² + x₂² − 1, labels from a logistic model in h(x) with two coefficients (intercept and slope), the true coefficients and the true probabilities.
- The reference for the simulated problem: numerical integration over the two coefficients. It returns the posterior on a grid, its mean and covariance, and the predicted probability of every test point.

**Baseline: refit the final layer by MAP.** Do not use the network's own final layer: it was trained together with the features and without the prior, so it is not the MAP estimate. On the fixed training features, minimize

```math
L(\theta)=-\sum_n\log\operatorname{softmax}(Wh(x_n)+b)_{y_n}+\tfrac12\lVert\theta\rVert^2
```

over θ = (W, b), starting from θ = 0, with `scipy.optimize.minimize(method="trust-exact")` given L, its gradient and its Hessian. Report the largest absolute entry of the gradient at the result; it must be below 0.01. Leave `gtol` at its default, and judge convergence by this gradient criterion, not by the optimizer's `success` flag. First-order optimizers such as L-BFGS can stop far from the optimum on these features.

**Laplace approximation.** Write it yourself.

- Derive the Hessian H of L analytically: the softmax curvature summed over the training images, plus the identity from the prior. Check your formula against `torch.autograd.functional.hessian` on the simulated problem, and check your 10-class formula the same way on the real data (the 170 × 170 Hessian at θ_MAP). Some ReLU features may be zero on every image (five of the 16 in our test run); together with the softmax's invariance to adding the same amount to every class's logit, those directions get curvature only from the prior, so H has eigenvalues equal to 1.
- Draw θ₁, …, θ_S from N(θ_MAP, H⁻¹) with the supplied `posterior_draws(theta_map, H)`, which uses the Cholesky factor of H and a fixed seed, so everyone gets the same draws (S = 256). Give θ and H in the layout its docstring states: (intercept, slope) for the simulated problem; for the real data W as a 10 × 17 array, one row per class with the bias in column 0, flattened row by row. Recompute the score with 512 draws, `posterior_draws(theta_map, H, 2 * DRAWS)`, of which the first 256 are the original draws.
- Predict by averaging the class probabilities over the draws, and score the averaged probabilities.

**Simulated data.** Repeat these steps for the binary logistic model with its two coefficients, and compare the MAP fit, the Laplace approximation and its predictions with the reference.

**Scores and uncertainty.** The log score of one image is −log of the probability given to its true category; report the mean over test images. For each method's score, report its standard error over test images, sd/√n of the per-image scores; draw error bars at ±1 standard error and say so; an approximate 95% interval is the estimate ± 2 standard errors. For the difference between the methods, take the per-image differences dₙ and report their mean with the paired standard error sd(d)/√n. It covers variation over test images for this one trained network, not other training runs.

**Keep for the slides:** the training loss per epoch, the gradient and Hessian eigenvalues at θ_MAP, and every test image's probabilities and log score under both methods.

## 9. Suggested toolkit

- **Baseline:** [`torchvision.datasets.FashionMNIST`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) loads the data. The supplied training function builds the CNN from `torch.nn.Conv2d` and `torch.nn.Linear` and trains it with `torch.nn.functional.cross_entropy`. [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) with `method="trust-exact"` refits the final layer.
- **Bayesian last layer:** [`torch.autograd.functional.hessian`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.functional.hessian.html) checks your analytic Hessian of the negative log posterior. Draw from the approximate Gaussian posterior with the supplied `posterior_draws` (section 8), so that everyone uses the same draws.
- **Evaluation:** `torch.softmax` converts each draw's logits into class probabilities. The log score uses the averaged probabilities; [`torch.logsumexp`](https://docs.pytorch.org/docs/stable/generated/torch.logsumexp.html) with `torch.log_softmax` allows this average to be computed stably on the log scale.

## 10. Presentation template

Your presentation has exactly these 16 slides, in this order, with these titles. Slide 1 is not scored; slides 2–16 are each scored from 0 to 2, in half points (30 in all).

- **The slide shows**: what must be visible. Figures need labelled axes; equations need every symbol defined on the slide; a score or a difference between methods needs its uncertainty and how it was computed. Examples chosen for a figure (a window, a gap, an image) are chosen by a rule stated on the slide.
- **Full marks when you explain**: the two points, (1) and (2), that you must explain aloud. One of the two earns 1.
- No title presupposes which method does better. A tie or a loss for the new method earns full marks if the slide is correct and your claim matches the numbers.

Notation: x is an image; h(x) its d-number feature vector from the earlier layers of the CNN (d as supplied); W and b the final-layer weights and biases, stacked into one parameter vector θ with 10d + 10 entries; D the training data; H the Hessian of the negative log posterior at the mode; S the number of draws (as supplied).

| Slide | Title (question) | The slide shows | Full marks when you explain |
|---|---|---|---|
| 1 | What is the probability that a new clothing image belongs to each of the ten categories? | One example Fashion-MNIST image with its ten predicted class probabilities as a bar chart (from the MAP head). The names of the two methods (MAP head; Laplace head) and the one performance measure (mean log score on the test images). | (1) The output is ten probabilities that sum to one, not only a best guess. (2) The two methods differ in one thing only: one fitted final layer, or uncertainty about it. |
| 2 | What do the Fashion-MNIST images and categories look like, and which images are used to train and to test? | Grid of example images, at least one per category, each labelled with its category name. Table: training images used, test images, image size (28 × 28, grayscale), number of categories. | (1) A data point is an image and its category label, and the test images are never used to fit either method. (2) Which categories look alike (for example shirt and T-shirt) and so are likely to receive uncertain probabilities. |
| 3 | What must be predicted for a new clothing image, and how is a prediction scored? | Equation: mean log score over the test images of minus the log of the probability given to the correct category, symbols defined. Worked example with three images, using the MAP head: the probability vector, the probability given to the correct category, its score, and the mean; one confidently wrong and one hedged prediction included. | (1) A confident wrong answer is penalized heavily and a hedged one lightly. (2) The score uses the probability of the true category, so two models with equal accuracy can score differently; lower is better. |
| 4 | How does the CNN turn a 28 × 28 image into ten class probabilities? | Diagram of the network with array sizes at each stage (image, convolution and pooling stages, feature vector h(x), final layer, ten probabilities). Equations: logits z = W h(x) + b; softmax p_k = exp(z_k) divided by Σⱼ exp(z_j). The shapes of W (10 × d) and b (10 entries). | (1) The earlier layers turn the image into features and the final layer is a multinomial logistic regression on them (L05). (2) Why softmax outputs sum to one, and how many final-layer parameters there are. |
| 5 | How is the baseline's single set of final-layer parameters chosen, and what does that choice ignore? | Equation: the MAP objective, the sum over training images of minus the log softmax probability of the true category plus the Gaussian-prior penalty on θ (prior as supplied). Numbers at the MAP head: the data term and the penalty term separately, and the size of the gradient of the objective there. | (1) MAP picks the one θ with the highest posterior density, and the prior term acts as a penalty on large weights. (2) A single θ discards how much other, nearly-as-good values of θ would change the predictions. |
| 6 | In the new method, what is uncertain and what stays fixed? | Diagram of the network of slide 4 with h(x) marked "fixed" and θ marked "a distribution over values". Side by side: "MAP head: one θ" and "Laplace head: many θ values, each with its own predicted probabilities". The number of uncertain parameters. | (1) Only the final layer is treated as uncertain: the earlier layers and the features are the same for both methods. (2) Why uncertainty in θ can change predicted probabilities: plausible values of θ disagree most on images unlike the training data. |
| 7 | What is the Bayesian model for the final layer, and which quantity is it used to compute for a new image? | Equations: prior p(θ) (Gaussian, as supplied); likelihood of the training labels given θ and the features; posterior p(θ given D) proportional to likelihood times prior; predictive p(y = k given x, D) = ∫ softmax(W h(x) + b)_k p(θ given D) dθ; each symbol defined. | (1) The posterior is hard to use directly: the softmax likelihood gives no closed form and the integral over the 10d + 10 parameters cannot be done exactly. (2) The predictive distribution averages class probabilities over θ rather than plugging in one θ. |
| 8 | How does the Laplace approximation (L07) turn the posterior over the final-layer parameters into a Gaussian that can be sampled? | Equation: θ ~ N(θ_MAP, H⁻¹), H the Hessian of the negative log posterior at θ_MAP. The expression for H (likelihood curvature plus the prior's precision), its size ((10d + 10) × (10d + 10)), and how it was computed (analytic formula or automatic differentiation). Numbers: gradient size at θ_MAP, smallest and largest eigenvalue of H. | (1) The mode and the Hessian give the centre and the width of the Gaussian, and the prior term makes H positive definite so the Gaussian exists. (2) The Gaussian is a local approximation whose quality is not guaranteed. |
| 9 | How are sampled final-layer parameters turned into one set of class probabilities and a score? | Equations: draws θ₁ … θ_S from the Gaussian (S as supplied); p(y = k given x, D) ≈ (1/S) Σₛ softmax(W_s h(x) + b_s)_k; the score computed from the averaged probabilities using log-sum-exp. One image: probability bars from three draws, their average, and the MAP bars beside it. | (1) The average is taken over probabilities, not over logits or over log probabilities, and the log score is computed on the averaged probabilities. (2) Why the average can be less extreme than the MAP prediction. |
| 10 | In the simulated problem, what is known, and what data does it produce? | Plot: two-dimensional inputs coloured by label, training and test points marked, counts given, the circle h(x) = 0 for the feature h(x) = x₁² + x₂² − 1. Equation: logistic model in h(x) with the known two coefficients, defined, and the plot of the true probability of label 1 against h. | (1) This is the same problem in miniature: a fixed feature and a logistic model with two parameters. (2) Why it is useful: the true coefficients and a numerical-integration reference posterior over the two parameters are known. |
| 11 | In the simulated problem, does the code find the posterior's peak and its curvature correctly? | Table of implementation checks, each with a tolerance (chosen and stated before running) and pass or fail: gradient size at the mode; the Hessian from the student's code against automatic differentiation of the negative log posterior (largest difference); sample covariance of many draws against H⁻¹. | (1) What each check tests: the mode is a stationary point, the curvature is the true curvature of the objective, the draws have the stated covariance. (2) Passing says the code is right but says nothing about whether Laplace is a good approximation to the true posterior. |
| 12 | In the simulated problem, does the Laplace approximation match the reference posterior over the two parameters? | Plot: contours of the reference (numerical-integration) posterior and of the Laplace Gaussian over the two coefficients on the same axes, with the true coefficients, the posterior mode and the reference posterior mean marked. Table: Laplace and reference means and standard deviations. | (1) Where and why the two shapes differ: the exact posterior is not exactly Gaussian, so its mode is not its mean. (2) This mismatch is approximation error and not an implementation bug, as slide 11 showed. |
| 13 | In the simulated problem, how close are the predicted probabilities and the log score to the reference? | Scatter over the test points: Laplace-head predicted probability against reference predicted probability, and the same for the MAP head, with the diagonal. Table: log scores of the MAP head, the Laplace head, the reference posterior and the true generating probabilities (computed from the known coefficients), the numbers of test points and draws S, and an uncertainty for each score difference (method stated). | (1) Whether the Laplace points sit closer to the reference than the MAP points, and how much of the gap is approximation error and how much is sampling error from finitely many draws. (2) What this experiment does and does not say about the real data. |
| 14 | On the real clothing test images, how does the single fitted final layer compare with the Laplace approximation on the log score? | Table: log score of each method on the full test set; the paired per-image difference averaged over the test set with its standard error; the number of test images and draws S. A check: the Laplace score recomputed with twice as many draws, and the change. | (1) The difference in the units of the score, whether it is larger than its uncertainty, and what that uncertainty covers (the test images, for one trained network) and does not cover. (2) What the draw-count check shows about Monte Carlo error; full marks whether the Laplace head wins, ties or loses, provided the claim matches the numbers. |
| 15 | On which test images do the two methods give different probabilities, and what does that show? | Histogram: per-image score difference (MAP minus Laplace) across the test set. Panel: at least four test images with the largest differences in each direction (rule stated), each with its true category and bar charts of both heads' probabilities. | (1) What kind of image receives different probabilities (for example ambiguous or confidently misclassified ones) and why the averaged prediction is less extreme there. (2) How this pattern accounts for the size of the mean difference on slide 14. |
| 16 | What should we remember? | A few short text points (the only slide that may carry text). | (1) The points follow from earlier slides: what each method assumes, how the Laplace head was computed, what the simulated checks showed. (2) The real-data result is stated with its uncertainty and at the strength the numbers support, including a tie or a loss for the Laplace head. |
