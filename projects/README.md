# Course projects, 2027-1

The project is 30% of the course grade. Each student does one project and presents it on **13.01.2027**.

- **Choosing a project:** use the project choice activity on Moodle. Each project can be taken by one student; you may switch to a project that is still free.
- **Submission:** upload your slides and your notebook to the project assignment on Moodle by **12.01.2027, 23:59**.

## What a project is

Each project asks one prediction question about a real dataset. You answer it twice: with a method from class (the baseline) and with a new method that extends it. You check your implementation of the new method on simulated data, where the right answer is known, and then compare the two methods on the real data with one performance measure.

The new method does not need to win. On real data it may win, tie or lose; any of these is a good result if the work is correct and you interpret it honestly. Do not choose settings by looking at the test data.

## The presentation

- Up to 20 minutes of talk, then up to 10 minutes of questions.
- You present from the instructor's computer, without notes.
- Your project has a fixed template of 16 slides. Each slide's title is a question; do not change it. Fill each slide with figures, plots, diagrams, equations, tables and numbers that answer it, and explain them aloud.
- **No explanatory text on the slides.** Labels are fine (axis labels, legends, column headings, symbol names), and so is a one-line statement of a selection rule or of how an uncertainty was computed, where the template asks for one; sentences and bullet points are not. The last slide, "What should we remember?", may list a few short points.
- Scoring: slide 1 sets out the task and is not scored. Each of slides 2–16 is scored from 0 to 2, in half points, while you present, so the total is out of 30. The template says, for each slide, what it must show and what earns full marks.
- You submit your slides and the notebook that produced every figure and number on them. The notebook must run from a clean start.
- You may use AI tools.

## The projects

Each folder holds the project's specification (its `README.md`, including what to calculate and the slide template) and `supplied.py`, the code the course supplies: data preparation, fixed settings, a simulated-data generator and reference calculations.

| Project | Question | Data | Baseline | New method | Builds on |
|---|---|---|---|---|---|
| [P01 Probit regression](P01_probit_em/README.md) | What is the probability that a breast mass is malignant? | Breast Cancer Wisconsin (Diagnostic) | Logistic regression (MAP) | Probit regression fitted by EM | L01, L04, L05, L06 |
| [P02 Factor analysis](P02_factor_analysis/README.md) | How accurately can we reconstruct movement features when some sensor channels are unreliable? | Human Activity Recognition Using Smartphones | Probabilistic PCA | Factor analysis fitted by EM | L01, L06 |
| [P03 Kalman filtering and smoothing](P03_kalman_smoothing/README.md) | Where was the hand while its position was not recorded? | Gesture Phase Segmentation | Linear interpolation | Kalman filter and Rauch–Tung–Striebel smoother | L01, L08 |
| [P04 Bayesian last layer in a deep network](P04_bayesian_last_layer/README.md) | What is the probability that a clothing image belongs to each of ten categories? | Fashion-MNIST | A CNN with one fitted final layer | Laplace approximation of the final layer | L04, L05, L07, L10 |
| [P05 Multimodal VAE](P05_multimodal_vae/README.md) | Given accelerometer measurements, what gyroscope measurements are likely to accompany them? | Human Activity Recognition Using Smartphones | Standard VAE with the missing sensor filled by its mean | Multimodal VAE with product-of-experts inference | L01, L03, L04, L09, L12 |

## Getting started in Colab

Download your project's `supplied.py` into the Colab session and import it, for example for P01:

```python
import urllib.request
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/opherdonchin/AdvancedStatisticsCourse_36725561/main/projects/P01_probit_em/supplied.py",
    "supplied.py")
import supplied
help(supplied)
```

Replace `P01_probit_em` with your project's folder. `help(supplied)` lists the supplied functions and settings.
