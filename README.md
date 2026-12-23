# CSE 258: Recommender Systems & Web Mining 📚🏎️
A comprehensive implementation of recommender systems, rating prediction, text mining, and sequence modeling. This repository covers four homework assignments and two projects from CSE 258 (Recommender Systems & Web Mining) at UC San Diego: a six-task **Goodreads recommendation challenge** and a **Formula 1 finishing-position predictor** tested against the starting grid.

## Table of Contents

* [Project Overview](#project-overview)
* [Dataset](#dataset)
* [Features](#features)
* [Installation](#installation)
* [Usage](#usage)
* [Methods](#methods)
* [Results](#results)
* [Future Work](#future-work)
* [Citation](#citation)
* [License](#license)

---

## Project Overview

This repository contains the homework solutions and projects for CSE 258 (Recommender Systems & Web Mining) at UC San Diego. The course covers regression and classification on user data, collaborative filtering, latent factor models, text mining, and models of content, structure, and sequences.

The repository is organised into two parts:

* **`Homework/`**: Four assignments, each with a solution file (`homework<i>.py`), the course stub, and runner scripts:
  * **HW1**: regression and classification on book and beer reviews
  * **HW2**: classifier diagnostics and similarity-based rating prediction
  * **HW3**: first solutions to the six Goodreads tasks
  * **HW4**: text mining and item2vec
* **`Project/`**: Two larger assignments:
  * **Assignment 1 (Goodreads)**: rating, interaction, next-item, and time-gap prediction, with all six tasks in one script
  * **Assignment 2 (Formula 1)**: a full pipeline that predicts where each driver finishes, with a notebook, slides, and an interactive website. `Backups/` holds earlier versions and a separate ablation study

---

## Dataset

* **HW1**: 10,000 Goodreads fantasy reviews and 50,000 beer reviews
* **HW2**: The 50,000 beer reviews and Amazon Musical Instruments reviews
* **HW3 and Assignment 1**: Course-provided Goodreads samples with anonymized users and items, plus timestamps and ratings (0 means "not rated")
* **HW4**: 20,000 Goodreads young-adult reviews
* **Assignment 2**: [F1DB](https://github.com/f1db/f1db), pinned to one commit
  * Race results from 2000 to 2025, with grid, qualifying, practice, and sprint data
  * Modeling set: 252 races and 5,108 driver-race rows from 2014 to 2025
  * Cleaned CSVs are included in `Project/Assignment 2/Input/data/`

> The homework and Assignment 1 datasets are provided by the course and are not included in this repository.

---

## Features

**HW1: Regression & Classification**
* Rating prediction from review length, with one-hot and direct encodings of weekday and month
* Balanced logistic regression, with Balanced Error Rate (BER) and precision@K

**HW2: Diagnostics & Rating Prediction**
* Beer ABV classifier with a regularization pipeline and feature ablation
* Jaccard item similarity, similarity-based rating prediction, and a regularized bias model

**HW3: Goodreads Baselines**
* Stacked models for all six Assignment 1 tasks using only NumPy, SciPy, pandas, and scikit-learn

**HW4: Text Mining & Item2Vec**
* Sentiment regression on 1,000-word unigram, bigram, and combined bag-of-words models
* TF-IDF cosine similarity between reviews
* Item2vec embeddings and a rating predictor with a stabilized denominator

**Assignment 1: Goodreads Recommendation Challenge**
* Six tasks: two rating prediction, three pairwise interaction prediction, and one time-gap prediction
* ALS, implicit ALS, and BPR written from scratch in NumPy and SciPy
* PyTorch base models: an SVD++-style rating net, two-tower nets, and a GRU for next-item prediction
* Gradient-boosting stackers trained on held-out data built to look like the test set

**Assignment 2: Formula 1 Finishing Positions**
* 56 pre-race features covering grid, qualifying, practice, sprint, driver form, team form, circuit history, and reliability
* 11 model families, from Ridge to LightGBM, CatBoost, LambdaRank, and an LSTM, plus ensembles
* Course models as comparison points: bias model, latent factors, factorization machine, kNN, and SVD
* Separate classifiers for podium, top-10, and retirement (DNF) probability
* Interactive website comparing predicted and actual results race by race

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Shubhanflash22/CSE-258-Recommenders-System-Web-Mining.git
cd CSE-258-Recommenders-System-Web-Mining

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Homework and Assignment 1 dependencies
pip install numpy scipy pandas scikit-learn python-dateutil gensim torch jupyter

# 4. Additional Assignment 2 dependencies
pip install pyyaml matplotlib joblib xgboost lightgbm catboost
```

> PyTorch is optional. Without it, run Assignment 1 with `--baseline`; Assignment 2 skips the LSTM.

---

## Usage

**Homework**
1. Download the course datasets
2. Set the `root` path at the top of `Homework/HW<i>/run_hw<i>.py` to your dataset folder (HW3 also has an `outDir` path)
3. Run the script from its own folder, for example:
   ```bash
   cd Homework/HW1
   python run_hw1.py
   ```

**Assignment 1: Goodreads**
```bash
cd "Project/Assignment 1"

# All six tasks (about 3 hours on 8 CPU cores and one GPU)
python assignment1.py --data /path/to/assignment1_2026 --out predictions

# Selected tasks, with held-out scores
python assignment1.py --data /path/to/assignment1_2026 --out predictions --tasks 1 3 --validate

# No neural networks, or a quick check that everything runs
python assignment1.py --data /path/to/assignment1_2026 --out predictions --baseline
python assignment1.py --data /path/to/assignment1_2026 --out smoke --smoke
```

**Assignment 2: Formula 1**
```bash
cd "Project/Assignment 2"

# Full pipeline (a complete run takes about 45-60 minutes)
python Model/run_all.py

# Repeat finished steps, or run a single step
python Model/run_all.py --rerun
python Model/run_all.py --only 10
```

* The first run downloads F1DB. To skip the download, extract `Input/raw.zip` inside `Input/`.
* Steps 01-08 are skipped when marked as finished in `Output/status/`.
* Open `Output/website/index.html` to browse predictions, or `Submission/workbook.html` for the full write-up.

---

## Methods

**HW1 – Regression & Classification**

* Fitted least-squares models on scaled review length and time features, on the full data and on a 50/50 split
* Dropped redundant one-hot dimensions to keep the design matrix full rank
* Improved the review classifier by adding aroma, appearance, palate, and taste ratings

**HW2 – Diagnostics & Rating Prediction**

* Selected the regularization constant C on a validation set and ablated style, ratings, and length in turn
* Predicted ratings from Jaccard-weighted deviations, falling back to item and global averages
* Shrunk user and item biases toward zero for users and items with few ratings

**HW3 – Goodreads Baselines**

* Built the first stacked solutions to the six tasks, targeting a 2% improvement over the course baselines

**HW4 – Text Mining & Item2Vec**

* Trained Ridge regression on the most common unigrams, bigrams, and their combination
* Treated each user's time-ordered books as a sentence for a skip-gram Word2Vec model
* Ignored negative similarities, smoothed the denominator, and clipped predictions to make the item2vec predictor stable

**Assignment 1 – Goodreads Recommendation Challenge**

* **Rating prediction (Tasks 1 and 3)**: Stacked ALS, neighbourhood, implicit-factor, and neural predictions with 16 bagged gradient-boosting regressors. Task 3 adds the user's and item's ratings nearest in time
* **Interaction prediction (Tasks 2 and 4)**: Compared the two candidates with a symmetric pairwise classifier over co-occurrence, latent-factor, BPR, and two-tower scores. Task 4 adds item popularity and user activity around the query time
* **Next-item prediction (Task 5)**: Added similarity to recent items, item-to-item transitions, and a GRU
* **Time-gap prediction (Task 6)**: Fitted the conditional median of the log time gap with an absolute-error loss, then applied a 1.15 calibration factor
* **Negative sampling**: Drew negatives in proportion to item popularity, matching how the test pairs were built

**Assignment 2 – Formula 1 Finishing Positions**

* **Time-based protocol**: Tuned on rolling validation seasons 2019-2024, always training on earlier seasons, then refitted on 2014-2024 and tested on 2025
* **Leakage guard**: Built every form feature from earlier races only
* **Grid anchoring**: Blended each model with the starting grid near the front of the field, where the grid is hardest to beat
* **Headline model**: Took the median of five anchored families (CatBoost, LightGBM, gradient boosting, XGBoost, LSTM), chosen on validation error
* **Evaluation**: Scored mean absolute error (MAE) on drivers who finished, with bootstrap intervals over races

---

## Results

**Assignment 1: Goodreads**

| Task | Metric | Course baseline | Held-out estimate | Public leaderboard |
|---|---|---:|---:|---:|
| 1. Rating | MSE ↓ | 0.7429 | 0.5382 | **0.5403** |
| 2. Interaction | Accuracy ↑ | 0.8716 | 0.9492 | **0.9463** |
| 3. Rating with timestamp | MSE ↓ | 0.9820 | 0.6823 | **0.7025** |
| 4. Interaction with timestamp | Accuracy ↑ | 0.8036 | 0.9337 | **0.9421** |
| 5. Next item | Accuracy ↑ | 0.8189 | 0.9266 | **0.9214** |
| 6. Time gap (seconds) | MAE ↓ | 13,563,799 | ~7.2M | **8,785,533** |

*Scores are for the modeling pipeline in `assignment1.py`. The Task 6 held-out split is easier than the real test set, so its estimate is optimistic.*

**Assignment 2: Formula 1** (MAE in finishing positions, finishers only)

| Model | Validation MAE ↓ (2019-2024) | Test MAE ↓ (2025) |
|---|---:|---:|
| Finish = grid (baseline) | 3.009 | 2.894 |
| Bias model | 2.852 | 2.965 |
| Latent factors | 3.074 | 2.916 |
| Factorization machine | 2.936 | 2.975 |
| kNN collaborative filtering | 2.964 | 2.938 |
| SVD matrix completion | 2.879 | 2.910 |
| **Anchored median ensemble (headline)** | **2.306** | **2.285** |

| 2025 test, per race | Finish = grid | Headline model |
|---|---:|---:|
| Drivers predicted exactly | **3.46** | 3.21 |
| Drivers within 1 place | 7.33 | **7.92** |
| Drivers within 2 places | 10.13 | **11.58** |

**Key takeaways:**

* **Stacking does most of the work on Goodreads**: Simple, complementary base models combined by gradient boosting clearly beat every course baseline, while the neural nets added only small gains
* **Down-weighting very active users matters**: It was the most useful single change to the co-occurrence scores
* **The F1 model beats a strong baseline**: Test MAE is 0.61 positions lower than the grid (95% interval 0.37 to 0.85), a 21% reduction
* **Closer, but not more exact**: The model puts more drivers within two places, but does not reliably improve exact hits
* **The gain is at the back of the grid**: Error drops by 1.24 positions for grid slots 11-20, while the front three slots are practically tied
* **Pure collaborative filtering is a weak fit for F1**: None of the five course models beat the grid on 2025, since current pace matters more than stable driver-circuit effects
* **Retirements are hard to predict**: The DNF classifiers reach a test AUC of only about 0.57 to 0.62

---

## Future Work

* **Stronger sequence models**: Try Transformer-based recommenders for the Goodreads next-item task
* **Better time-gap validation**: Build a held-out split for Task 6 that matches the real test distribution
* **Finishing-order modeling**: Predict a joint race order instead of scoring each driver separately
* **Live race context**: Add weather, tyre strategy, and safety-car information to the F1 features
* **New regulations**: Test how well the F1 model transfers to the 2026 rule changes
* **Configurable paths**: Replace the hard-coded homework dataset paths with command-line arguments

---

## Citation

If you use this work, please cite:

```bibtex
@software{CSE-258-Recommenders-System-Web-Mining,
  author = {Shubhan Mital},
  title  = {CSE 258: Recommender Systems and Web Mining},
  year   = {2026},
  url    = {https://github.com/Shubhanflash22/CSE-258-Recommenders-System-Web-Mining.git}
}

@misc{mital2026f1finish,
  author = {Shubhan Mital and Shambhavi Singh},
  title  = {Predicting Formula 1 Finishing Positions},
  year   = {2026},
  note   = {CSE 258 Assignment 2, University of California, San Diego}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
