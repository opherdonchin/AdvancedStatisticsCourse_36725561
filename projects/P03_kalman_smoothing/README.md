# Project 3 — Kalman filtering and smoothing (L08)

**2027-1.** The course supplies the prepared data, model settings and simulated-data generator in `supplied.py`. Section numbers refer to Murphy, *Probabilistic Machine Learning: Advanced Topics* ([Book 2](https://probml.github.io/pml-book/book2.html), online edition, December 10, 2025).

## 1. Dataset

[Gesture Phase Segmentation](https://doi.org/10.24432/C5Z32C), Madeo, Wagner and Peres (2013). The dataset contains recordings of people making hand gestures. It includes the positions of body landmarks at successive times.

This project uses two spatial coordinates of one hand. Each recording is therefore a trajectory: a sequence of hand positions and their measurement times. The recorded positions contain measurement noise. The timestamp field is interpreted as minutes, seconds and milliseconds (MMSSmmm), based on its apparent clock rollovers. This is an explicitly adopted assumption, not a documented source convention. Time is expressed in median recording-frame intervals, and positions remain in the original coordinate units.

## 2. Task

**Where was the hand during a short interval in which its position was not recorded?**

Twenty consecutive position measurements are hidden from a trajectory. Measurements before and after this gap are available to both methods. The output is an estimated two-dimensional hand position at each of the 20 missing times.

## 3. Performance measure

Root mean squared error (RMSE) between the estimated positions and the withheld recorded positions, across the supplied test gaps. Lower is better.

The actual hand position is not known exactly, so the real-data score uses the withheld measurements.

## 4. Baseline

Linear interpolation. For each of the two coordinates, the missing positions are estimated by drawing a straight line in time between the measurement immediately before the gap and the one immediately after it.

## 5. Foundational material

- L01: Gaussian transformations and conditioning (§§2.3.1–2.3.2).
- L08: filtering and smoothing in hidden-state sequence models (§§8.1.1–8.1.3, 9.2.2–9.2.3).

## 6. Methodological extension

**Kalman filtering and Rauch–Tung–Striebel smoothing** (§§8.2.1–8.2.3 and §29.7.1).

The model describes hand movement using a hidden state containing both position and velocity. It assumes that the next position depends on the current position and velocity, with Gaussian noise allowing the movement to change.

```math
z_t=F_tz_{t-1}+q_t,\qquad y_t=Hz_t+r_t.
```

Here zₜ is the state, Fₜ describes the movement over one time step, H selects the position coordinates, and qₜ and rₜ are the process and measurement noise.

The Kalman filter moves forward through the recording, updating the Gaussian state distribution whenever a measurement is available. The smoother then moves backward, incorporating measurements from later times. The posterior mean of the position gives the estimate inside the gap.

The initial state distribution and noise parameters will be supplied.

Reference: Särkkä and Svensson (2023), [Bayesian Filtering and Smoothing](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf).

## 7. Simulated dataset

The generator creates two-dimensional movement trajectories using the model of section 8, adds measurement noise and hides a block of 20 observations. Its F and H are those of Murphy's tracking example, (8.20)–(8.21). Unlike in the real data, the underlying positions and velocities are known.

The performance measure remains RMSE relative to the withheld measurements. A supplied Gaussian conditioning calculation provides an exact reference for checking the smoother on one simulated window of 100 measurements.

## 8. What to calculate

**Supplied by the course**

- The prepared windows. Recordings of participants A and B are for tuning; participant C's are the test data. Each window is 100 consecutive measurements of the left hand's two coordinates, with windows not overlapping. Times are in median measurement intervals, starting at 0; positions are shifted so that the first measurement is at the origin. In every window, measurements 41 to 60 form the hidden gap.
- The model settings. The state is (x position, y position, x velocity, y velocity). For a time step Δ between successive measurements,

```math
F(\Delta)=\begin{pmatrix}I&\Delta I\\0&I\end{pmatrix},\quad
Q(\Delta)=q\begin{pmatrix}\tfrac{\Delta^3}{3}I&\tfrac{\Delta^2}{2}I\\\tfrac{\Delta^2}{2}I&\Delta I\end{pmatrix},\quad
H=\begin{pmatrix}I&0\end{pmatrix},\quad R=rI,
```

  with I the 2 × 2 identity, q = 2.15 × 10⁻³ and r = 2.59 × 10⁻³ (squared coordinate units). The initial distribution, that of the state at the first measurement (time 0), has mean 0 and covariance 100 I. The course chose q and r on the tuning recordings, by maximizing the predicted log density of the hidden tuning measurements; do not tune them yourself.
- The simulated-data generator. It returns 20 windows of 100 measurements from this model with these settings, one time unit apart, with the true states. Each simulated window starts at rest at the origin; the initial distribution N(0, 100 I) is the filter's diffuse prior, not how the simulator starts. The generator also supplies one set of unevenly spaced times (`uneven_times()`, times only).
- The exact reference: a function that conditions the joint Gaussian of all states in a window on its visible measurements and returns every state's posterior mean and covariance. It works for any measurement times. It is exact in exact arithmetic; in double precision, for a 100-state window with this prior, it is accurate to about 10⁻⁷ in the posterior means and about 10⁻⁹ in the covariances.

**Baseline.** For each coordinate, `numpy.interp` at the gap times, using the times and positions of the visible measurements.

**Kalman filter and RTS smoother.** Write both passes yourself in NumPy.

- Use the actual time step: the transition from measurement t − 1 to t uses F(Δₜ) and Q(Δₜ) with Δₜ the time between them. The smoother must use the same matrix for the same transition.
- At a hidden measurement, predict without updating.
- The estimate for a gap time is the smoother's posterior mean position.
- Reading Murphy: his smoother equations (8.65)–(8.67) (§8.2.3.1, p. 370) write F_t, with Q_{t+1}, for the step t → t+1. Under the model z_t = F_t z_{t−1} + q_t (his (8.18) and section 6), that step uses F_{t+1}, here F(Δ_{t+1}).
- If you use FilterPy instead, check which transition matrix its smoother applies at each step. In FilterPy 2.0.0, the method `KalmanFilter.rts_smoother` uses `Fs[k+1]` and `Qs[k+1]` at step k, consistent with `batch_filter`, which by default predicts with `Fs[k]` before the update at k (including k = 0); the module-level function `filterpy.kalman.rts_smoother` uses `Fs[k]` and `Qs[k]`. The uneven-time check below will reveal a mismatch.

**Simulated data.** Compare your smoother with the exact reference on one window, with regular times and with the supplied uneven times: the largest absolute differences in the posterior means and in the covariances. For the uneven-time check, use the measurements of simulated window 0 (`simulate()["measurements"][0]`) at the times from `uneven_times()`; both calculations condition the same model on the same numbers, so the check is valid although the measurements were simulated one time unit apart. Use the tolerance 10⁻⁶ (absolute), fixed before you run the comparison; it allows for the reference's accuracy. Then compute the RMSE of both methods over the 20 windows, against the hidden measurements and against the true positions.

**Real data.** Apply both methods to every test window. For a band around the smoother's estimate of a measurement at time t, use N(Hμ_{t|T}, HΣ_{t|T}Hᵀ + R), with μ_{t|T} and Σ_{t|T} the smoother's mean and covariance. On slide 13, draw its 95% ellipses at a few stated gap positions, and report the coverage: the fraction of all hidden test measurements that fall inside their ellipses.

**Scores and uncertainty.** RMSE over both coordinates of all hidden measurements. For each method's RMSE, report its standard error over the gaps by the delta method, sd(mₙ)/(2·RMSE·√n), with mₙ gap n's mean squared error and n the number of gaps. Draw error bars at ±1 standard error and say so; an approximate 95% interval is the estimate ± 2 standard errors. Use this method on slides 12, 14 and 15; on slide 15, compute the RMSE at each position in the gap, with mₙ gap n's mean squared error over the two coordinates at that position. For the difference between the methods, compute each gap's mean squared error under each method, take the per-gap differences dₙ and report their mean with the paired standard error sd(d)/√n. All test gaps come from one participant, so this understates the uncertainty.

**Keep for the slides:** the filtered and smoothed means and covariances, and every hidden measurement's error under both methods, by position in the gap.

## 9. Suggested toolkit

- **Baseline:** [`numpy.interp`](https://numpy.org/doc/stable/reference/generated/numpy.interp.html) interpolates each position coordinate at the missing times.
- **Kalman method:** NumPy matrix operations and [`scipy.linalg.solve`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve.html) are enough for both passes. [`filterpy.kalman.KalmanFilter`](https://filterpy.readthedocs.io/en/latest/kalman/KalmanFilter.html) (`batch_filter()`, `rts_smoother()`) can serve as a cross-check, with the caution in section 8.
- **Evaluation:** `numpy.sqrt(numpy.mean((prediction - target)**2))` computes RMSE when the arrays contain the two position coordinates at all withheld times.

## 10. Presentation template

Your presentation has exactly these 16 slides, in this order, with these titles. Slide 1 is not scored; slides 2–16 are each scored from 0 to 2, in half points (30 in all).

- **The slide shows**: what must be visible. Figures need labelled axes; equations need every symbol defined on the slide; a score or a difference between methods needs its uncertainty and how it was computed. Examples chosen for a figure (a window, a gap, an image) are chosen by a rule stated on the slide.
- **Full marks when you explain**: the two points, (1) and (2), that you must explain aloud. One of the two earns 1.
- No title presupposes which method does better. A tie or a loss for the new method earns full marks if the slide is correct and your claim matches the numbers.

Notation: state z_t = (x position, y position, x velocity, y velocity); measurement y_t = the recorded two-dimensional hand position; z_t = F_t z_(t−1) + q_t, y_t = H z_t + r_t, with q_t the process noise and r_t the measurement noise.

| Slide | Title (question) | The slide shows | Full marks when you explain |
|---|---|---|---|
| 1 | Where was the hand during a short interval in which its position was not recorded? | One example trajectory (y against x) with the 20-measurement gap marked; a legend naming the two methods (linear interpolation; Kalman filter with RTS smoother) and the one performance measure (RMSE against the withheld measurements). | (1) The task is to estimate 20 hidden two-dimensional positions from the measurements before and after the gap. (2) The project compares a straight-line guess with a model-based guess. |
| 2 | What does a hand trajectory in the gesture recordings look like, and what does a 20-measurement gap remove from it? | Three panels for one recording window: x against time, y against time, y against x, with the gap shaded and the withheld measurements as open markers (time in median frame intervals, positions in original units). Table: recordings, trajectories (100-measurement windows), measurements per trajectory, number of test gaps, which recordings are used for testing. | (1) Each trajectory is a noisy record of a moving hand, measurement times are not exactly evenly spaced, and the MMSSmmm timestamp reading is an adopted assumption, not a documented fact. (2) What is hidden: both coordinates at 20 consecutive times. |
| 3 | How is an estimate for a gap scored, and what does each method get to see? | Equation: RMSE over the two coordinates at the withheld times, symbols defined; "lower is better". Diagram of one trajectory marking the measurements visible to both methods and the withheld block. | (1) RMSE is taken against the withheld measurements, not the true positions, so it contains measurement noise and cannot be zero even for a perfect estimate. (2) Neither method sees the withheld values. |
| 4 | What does straight-line interpolation estimate for the hand, and what does it assume about the motion in the gap? | Equation: the line through the last measurement before and the first after the gap, for one coordinate. Plot: both coordinates on one real example gap, with the withheld measurements shown, the gap chosen by a stated rule. | (1) The baseline uses only the two end measurements. (2) It therefore assumes constant velocity across the gap and uses no information about the noise or about how the hand moved before the gap. |
| 5 | What does the hand-motion model assume about how the hand moves from one measurement to the next and how its position is measured? | The model equations with each symbol defined. F and H written as numerical matrices for one time step (state order stated), H highlighted as picking out the position entries. Diagram: a chain of hidden states each emitting a measurement, the gap measurements missing. The supplied process-noise and measurement-noise covariances and initial state distribution listed. | (1) Velocity is in the state because position alone cannot predict where the hand goes next, and F moves position by velocity times the time step. (2) Process noise lets the hand change its motion and measurement noise is the recording error; this is the hidden-state chain of L08 with Gaussian variables. |
| 6 | What kinds of movement and measurement does the model with the supplied noise settings consider plausible? | About five trajectories sampled from the model with the supplied settings (y against x): the hidden path, and the noisy measurements of one of them. A line stating that the simulated data of slides 10 to 12 are generated this way. | (1) What the process noise and the measurement noise each change in the picture (bends of the path, jitter of the dots around it). (2) The real hand need not obey this model. |
| 7 | What does the Kalman filter predict for the hand one time step ahead, and how does its uncertainty change when no measurement arrives? | Equations: predicted mean F times the previous mean; predicted covariance F P Fᵀ plus the process-noise covariance; symbols defined. On one simulated trajectory with a gap: the predicted x position with its band across the 20 missing times, and the true positions. | (1) A Gaussian passed through the linear map F stays Gaussian (L01), so the mean and covariance are all that is carried forward. (2) The band widens across the gap because process noise is added at every step and no measurement removes it. |
| 8 | How does a new measurement change the Kalman filter's estimate of the hand's position and velocity, and by how much? | Equations: gain, updated mean, updated covariance, symbols defined. For the same simulated trajectory: the filtered x position and band around the first measurement after the gap, showing the jump in the mean and the shrinking band. | (1) The update is Gaussian conditioning on the measurement (L01). (2) The gain weights the measurement against the prediction by their uncertainties; here it is near 1 because after the gap the prediction is far less certain than the measurement. |
| 9 | How does the Rauch–Tung–Striebel smoother use the measurements after the gap, and how does that change the estimate inside the gap? | The RTS backward-step equations with symbols defined. On the same simulated gap: filtered and smoothed mean with their bands in one plot (x position against time), and the true positions. | (1) The filter at a gap time has seen only the past, while the smoother also uses the later measurements, so its estimate is pulled toward where the hand reappears and its band is no wider than the filter's. (2) The smoother's posterior mean position is the method's submitted estimate. |
| 10 | Does the implementation reproduce the exact Gaussian conditioning answer on a small simulated trajectory? | One line on the simulated data (generated by the model of slide 6; number of trajectories, measurements per trajectory). Table: largest absolute difference between the RTS smoothed means and the exact means, and between the marginal covariances and the exact ones, with the tolerance and the trajectory length. Plot: smoother mean against exact mean for all states, identity line. | (1) The smoother and the exact calculation (conditioning the joint Gaussian over all times on the measurements, L01) define the same posterior, so a difference beyond the tolerance (10⁻⁶, which allows for the reference's own accuracy) means an implementation error. (2) The recursion is preferred because it avoids building and solving with the full joint over all times. |
| 11 | Does the implementation still match exact conditioning when the measurement times are unevenly spaced? | Plot: the time step between successive measurements for the trajectory used in the check (in median frame intervals). Equation: F_t with the time step as a symbol. Table: largest absolute differences (smoothed means, marginal covariances) between the recursion and exact conditioning for regular and for irregular times, with the tolerance. | (1) F_t and the process-noise covariance depend on the time step, since position moves by velocity times the elapsed time. (2) A test with regularly spaced times cannot detect a mistake in which transition is used at each step, so an irregular test is needed. |
| 12 | On simulated trajectories, how far is each method's estimate from the withheld measurements and from the true positions? | Plot for one simulated gap: true positions, withheld measurements, interpolation estimate and smoothed estimate (y against x). Table over the simulated gaps: RMSE against the withheld measurements and against the true positions for each method, the number of gaps, and an uncertainty (method stated). | (1) The data come from the model the smoother assumes, so the smoother is expected to do at least as well here, and RMSE against measurements exceeds RMSE against true positions because it contains measurement noise. (2) Whether the difference between the methods is larger than the gap-to-gap variation. |
| 13 | What do the two methods estimate for the hidden hand positions in real gaps? | Three or four real test gaps (y against x): measurements before and after, the withheld measurements, the interpolation line, and the smoother's mean with its band: 95% ellipses of N(Hμ_{t\|T}, HΣ_{t\|T}Hᵀ + R) (section 8) at a few stated gap positions (stated in the legend), plus the coverage over all test gaps. The gaps are chosen by a rule stated on the slide (for example smallest, median and largest difference between the methods' errors). | (1) Where in each gap the estimates differ and by how much, and which features of a real trajectory (curvature, change of speed) lead them apart. (2) Whether the band covers the withheld measurements in the examples shown. |
| 14 | Across the real test gaps, how large is each method's RMSE, and is the difference larger than the variation between gaps? | Table: RMSE of each method on all real test gaps (original coordinate units), the number of gaps, an uncertainty for each RMSE and for the paired difference (method stated). Histogram: per-gap difference in error (Kalman minus interpolation). | (1) What the sign and size of the difference mean in the task's terms, and how the uncertainty was computed. (2) The conclusion is stated whichever method is lower and goes no further than the interval supports. |
| 15 | Where in the gap does each method err, and does the real data behave like the simulated data? | Two panels (simulated gaps, real test gaps): error against position within the gap (1 to 20) for both methods, with an interval. | (1) Where in the gap the two methods differ most, as the curves show. (2) One specific model assumption (straight-line-like motion with Gaussian noise at the supplied settings) that the real data may violate or satisfy, supported by a difference or a similarity between the two panels. |
| 16 | What should we remember? | A few short text points (the only slide that may carry text). | (1) The points follow from earlier slides: what each method assumes, what the exact-conditioning checks showed. (2) The real-data result is stated with its uncertainty and at the strength the numbers support, including a tie or a loss for the Kalman smoother. |
