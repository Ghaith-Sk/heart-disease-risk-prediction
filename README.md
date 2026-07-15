# Heart Disease Risk Prediction

**CS-233 — Introduction to Machine Learning | EPFL**

Classical machine learning models implemented from scratch to predict heart disease severity from clinical attributes, comparing supervised and unsupervised approaches on a real-world medical dataset.

## Overview

This project implements and evaluates three machine learning algorithms — K-Nearest Neighbors (KNN), Logistic Regression, and K-Means Clustering — to predict cardiovascular disease risk using the Heart Disease dataset. The target variable is an ordinal severity score from 0 (no disease) to 4, framing this as a multiclass classification problem in a medical diagnostics context.

All models were implemented from scratch (no scikit-learn estimators) to build a deeper understanding of the underlying optimization and distance-based learning mechanics.

## Methods

### K-Nearest Neighbors (KNN)
- Euclidean distance with majority-vote prediction
- Lazy learning: no training phase, distances computed at inference time
- **Key improvement:** injecting Gaussian noise (scale = 0.01 × std) into training data significantly improved generalization, raising the test F1-score by 43% (0.349 → 0.498) versus the unmodified baseline
- Configurable `k` to balance bias and variance

### K-Means Clustering (adapted for classification)
- Random centroid initialization with 20 restarts to reduce sensitivity to initial conditions
- Standard alternating assignment/update procedure with early stopping on centroid convergence
- Post-processing step maps each cluster to a class label via majority vote among its training points

### Logistic Regression
- Multiclass classifier using softmax activation
- Trained via gradient descent (learning rate = 1e-5, 100 iterations)
- One-hot label encoding, with numerical stability safeguards in the softmax computation

## Results

| Method | Train Accuracy | Test Accuracy | Train F1 | Test F1 |
|---|---|---|---|---|
| KNN (k=29) | 63.4% | 70.8% | 0.360 | 0.498 |
| K-Means | 58.7% | 62.5% | 0.240 | 0.300 |
| Logistic Regression | 62.9% | 66.7% | 0.334 | 0.455 |

**Key findings:**
- **KNN** (with Gaussian noise) achieved the strongest raw performance, but is more sensitive to overfitting without proper regularization/tuning.
- **Logistic Regression** showed the most stable generalization, with only a 3.8-point train/test gap and balanced macro F1 across classes.
- **K-Means**, as an unsupervised method adapted post-hoc for classification, lagged behind — highlighting the limits of clustering-based approaches on this kind of clinically-labeled data.

## Tech Stack

- Python
- NumPy (core numerical operations, from-scratch model implementations)
- Matplotlib (performance visualizations)

## Authors

- Ghaith Skhiri
- Adem Ben Hamdene
- Mohamed Amine Hafaidhia

*Milestone 1 — CS-233, EPFL*
