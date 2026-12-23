# Southern Illinois summer-storm rainfall (1960–1964)

The authoritative numerical sources are the five original files
[`illinois60.txt` through `illinois64.txt`](https://github.com/opherdonchin/ProbabilisticMachineLearning/tree/main/Lectures/L02_Exponential_Families/generated/),
one for each summer (1960, 1961, 1962, 1963, 1964). They are reproduced from
John A. Rice, *Mathematical Statistics and Data Analysis*, 3rd edition
(Le Cam–Neyman Illinois summer-storm example), via the
[Western University teaching mirror](https://fisher.stats.uwo.ca/faculty/kulperger/SS3858/Data/).
[MIT 18.443 Project 2](https://live.ocw.mit.edu/ans7870/18/18.443/s15/projects/Rproject2_script2_gamma_MOMwithMLE.html)
also uses these five filenames. Its published Gamma fit differs slightly from
the course's verified numeric fit; the course does not claim byte identity
with MIT's input files.

Two derived CSV views contain the **same 227 positive observations** in exactly
the same order, with no missing-value removal, rounding, unit conversion or
reordering:

- [`illinois_rainfall_inches.csv`](illinois_rainfall_inches.csv):
  one `rainfall_inches` column; retained for compatibility with the existing
  Colab-first Gamma notebook.
- [`illinois_rainfall_by_year.csv`](illinois_rainfall_by_year.csv):
  `year,rainfall_inches` columns; the original year is restored for each row.

| Summer | Recorded rainfall amounts (event count) |
|---|---:|
| 1960 | 48 |
| 1961 | 48 |
| 1962 | 56 |
| 1963 | 37 |
| 1964 | 38 |
| **Total** | **227** |

For a Poisson model of counts **per summer**, the maximum-likelihood rate is
`227/5 = 45.4` recorded events/summer. The unbiased sample variance of these
five counts is `62.8` (dispersion ratio `62.8/45.4 ≈ 1.38`). These numbers
come from the annual files, not invented or inferred dates.

**Scientific limits:** Each row is a network-average rainfall amount for a
*recorded* summer storm, measured in inches, not a date/time-stamped or local
gauge-specific precipitation record. The source files establish annual grouping
but do not independently establish complete capture of all storms, a common
sampling effort, an objective storm inclusion threshold, event independence, or
unchanging occurrence rate. If counts depend on recording or inclusion rules,
the Poisson model describes the recorded-event process, not automatically all
meteorological storms. Five summers are insufficient to validate annual-count
equidispersion or long-term return-level extrapolation. The Gamma fit treats
positive recorded amounts as conditionally IID; the Poisson–Gamma calculation
additionally assumes counts independent of positive amounts and independent,
stationary summers.

**Verification (2026-10-26):** Source copies were checked against separately
uploaded originals; the numeric concatenation of the five committed annual
files was checked value-for-value and in order against the existing
`illinois_rainfall_inches.csv` in the student mirror. Source arrays have
48, 48, 56, 37, 38 values. Total rainfall is 50.937 inches across the
network-average events, and the sum of logarithms of numeric inch measurements
is approximately -672.8699945705858. The year-labeled CSV was built from
these verified files and the source order. Do not infer within-summer dates
or durations from file order.

# Palmer penguins measurements, unlabeled (L06 notebook)

[`penguins_all_species.csv`](penguins_all_species.csv): 342 penguins, four
measurements each, in the source's units: `bill_length_mm`, `bill_depth_mm`,
`flipper_length_mm`, `body_mass_g`. There are no species, sex or island
columns, and the rows are shuffled, so row order carries no label information.

**Source.** `inst/extdata/penguins.csv` of the
[palmerpenguins](https://github.com/allisonhorst/palmerpenguins) package
(commit `8957207b78d6ccd1b4654a9dd9c9041b657478ab`; Horst, Hill and Gorman
(2020), *palmerpenguins: Palmer Archipelago (Antarctica) penguin data*). The
data were collected and made available by Dr. Kristen Gorman and the Palmer
Station, Antarctica LTER, a member of the Long Term Ecological Research
Network, and are released under
[CC0](https://creativecommons.org/share-your-work/public-domain/cc0/). The two
source rows with no measurements are dropped; no other row is removed,
rounded or converted.

# Japanese Vowels speaker recordings (L08 notebook)

Folder [`japanese_vowels/`](japanese_vowels/): nine male speakers each
uttered the two Japanese vowels /ae/ successively. Each utterance is a sequence
of 7 to 29 frames (25.6 ms windows, 6.4 ms shift), and each frame is 12 LPC
cepstrum coefficients.

- [`ae.train.txt`](japanese_vowels/ae.train.txt): 270 training utterances,
  30 per speaker, in speaker order.
- [`ae.test.txt`](japanese_vowels/ae.test.txt): 370 test utterances, in
  speaker order.
- [`size_ae.train.txt`](japanese_vowels/size_ae.train.txt) and
  [`size_ae.test.txt`](japanese_vowels/size_ae.test.txt): the number of
  utterances per speaker in each file (test: 31 35 88 44 29 24 40 50 29).

Each line is one frame; a blank line ends an utterance.

**Source.** Kudo, M., Toyama, J., & Shimbo, M. (1999). *Japanese Vowels*
[Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5NS47>, licensed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The four files are the source archive's `ae.train`, `ae.test`, `size_ae.train`
and `size_ae.test`, byte for byte. The only change is the added `.txt` suffix
on each name, because the student repository accepts only listed file types.
SHA-256 of the contents:

| File | SHA-256 |
|---|---|
| `ae.train.txt` | `a5976f6ae14ffed6ae996b528ad5c0c1e1a7984585feb43ebcbd1b8a09d38ab2` |
| `ae.test.txt` | `c4c61d2fcd3fa6054978bb4e7a3ff38e96d7af41912101b75fde875a5b2432a6` |
| `size_ae.train.txt` | `cb022d7fbc0d2bfb032275e3751c56ab115aaf0e98b0749b2c0cc11d8c5ef638` |
| `size_ae.test.txt` | `a5b488ece947e6821dfc77b88a20af1e5b0c2d6a714cf9c7a8ccda662a28ee50` |

# Newsgroup word counts (L09 notebook)

[`newsgroup_word_counts.txt`](newsgroup_word_counts.txt): word counts of 4,328
posts from eight online discussion groups (space, medicine, encryption,
electronics, computer graphics, cars, hockey and baseball). It contains counts
and a word list, not the posts.

- **Line 1** is the vocabulary: 2,000 words, numbered from 0.
- **Every other line** is one post: `train` (2,599 posts) or `test` (1,729),
  its discussion group, then `word_number:count` for each word that occurs.

**Source.** Mitchell, T. (1997). *Twenty Newsgroups* [Dataset]. UCI Machine
Learning Repository. <https://doi.org/10.24432/C5C323>, licensed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
We used the version that scikit-learn's `fetch_20newsgroups` downloads, with
its division into training and test posts.

**Changes made for the course.** We kept eight of the twenty groups and removed
headers, signatures and quoted replies. We counted words of three or more
letters, leaving out common English words, words in fewer than 15 training
posts and words in more than 30% of them, and kept the 2,000 most frequent.
Posts with fewer than 20 or more than 400 counted words were dropped.

SHA-256: `ee1db13e27058e62f9a6b21bd9e680b75491bdbe2ccc54f9dbc2815507ab509f`
