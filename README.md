# Scene Recognition Using Bag of Visual Words and Spatial Pyramid Matching

A classical computer vision and machine learning project for classifying images into 15 scene categories using Dense SIFT, K-Means clustering, Bag of Visual Words, Support Vector Machines, and Spatial Pyramid Matching.

The best-performing configuration achieved **75.93% test accuracy**.

## Project Overview

This project investigates how image feature representations, visual vocabulary size, classifier selection, and spatial information influence scene recognition performance.

Multiple computer vision pipelines were implemented and evaluated, ranging from simple pixel-based representations to advanced spatial feature extraction techniques.

## Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- cyvlfeat
- Matplotlib
- Jupyter Notebook

## Dataset

The project uses the 15 Scene Categories dataset.

| Parameter | Value |
|---|---:|
| Training images | 1,500 |
| Testing images | 1,500 |
| Total images used | 3,000 |
| Scene categories | 15 |

The original dataset is not included in this repository.

## Methodology

### 1. Tiny Image Features

Images are resized to a fixed small resolution, flattened into feature vectors, and normalized. Nearest Neighbor classification provides an initial performance baseline.

### 2. Dense SIFT Feature Extraction

Dense Scale-Invariant Feature Transform descriptors capture local image patterns and gradient information.

### 3. Visual Vocabulary Construction

K-Means clustering groups similar SIFT descriptors into visual words. Vocabulary sizes of 50, 100, 200, and 400 were evaluated.

### 4. Bag of Visual Words

Local descriptors are assigned to their nearest visual words. Normalized histograms represent the frequency of visual patterns within each image.

### 5. Classification

The following classifiers were implemented and compared:

- Nearest Neighbor
- Linear Support Vector Machine
- Nonlinear RBF Support Vector Machine

### 6. Spatial Pyramid Matching

Spatial Pyramid Matching extends Bag of Visual Words by preserving spatial information through multiple image grids.

| Pyramid Level | Grid | Regions | Weight |
|---|---|---:|---:|
| Level 0 | 1 × 1 | 1 | 0.25 |
| Level 1 | 2 × 2 | 4 | 0.25 |
| Level 2 | 4 × 4 | 16 | 0.50 |

Using 400 visual words across 21 spatial regions produces an 8,400-dimensional feature vector.

The weighted histograms are concatenated and L2 normalized before classification.

## Experimental Results

| Method | Test Accuracy |
|---|---:|
| Tiny Images + Nearest Neighbor | 22.27% |
| Bag-of-SIFT + Nearest Neighbor | 53.00% |
| Bag-of-SIFT + Linear SVM (200 words) | 67.00% |
| Bag-of-SIFT + Linear SVM (400 words) | 68.27% |
| Bag-of-SIFT + RBF SVM (400 words) | 70.20% |
| Spatial Pyramid Matching + Linear SVM | **75.93%** |

Spatial Pyramid Matching improved test accuracy by 8.93 percentage points compared with the original 200-word Bag-of-SIFT and Linear SVM baseline.

## Visual Vocabulary Size Analysis

| Vocabulary Size | Test Accuracy |
|---|---:|
| 50 | 58.73% |
| 100 | 64.53% |
| 200 | 67.00% |
| 400 | 68.27% |

![Vocabulary Size Comparison](html/vocabulary_comparison.png)

## Hyperparameter Optimization

An 80/20 stratified training-validation split was used to evaluate the SVM regularization parameter.

The original 200-word Bag-of-SIFT representation achieved its highest validation accuracy of 64.67% using C = 5.

![SVM Hyperparameter Tuning](html/svm_validation.png)

## Repeated Stratified Evaluation

Five repeated stratified splits were evaluated using the fixed 200-word vocabulary and Linear SVM.

- Mean accuracy: 67.28%
- Standard deviation: 1.08 percentage points

![Repeated Stratified Evaluation](html/cross_validation.png)

This experiment represents repeated stratified holdout evaluation rather than fully independent cross-validation because the visual vocabulary was constructed before the splits.

## Nonlinear RBF SVM

A nonlinear SVM was implemented to investigate the effectiveness of nonlinear decision boundaries.

Configuration:

- Vocabulary size: 400
- Kernel: RBF
- C = 5
- Gamma = 1
- Test accuracy: 70.20%

![RBF SVM Confusion Matrix](html/rbf_400_confusion.png)

## Best Model: Spatial Pyramid Matching

| Parameter | Configuration |
|---|---|
| Feature extraction | Dense SIFT |
| Vocabulary size | 400 |
| Spatial pyramid levels | 3 |
| Feature dimensions | 8,400 |
| Classifier | LinearSVC |
| Regularization C | 10 |
| Validation accuracy | 75.00% |
| Test accuracy | 75.93% |

![Spatial Pyramid Matching Confusion Matrix](html/spm_400_confusion.png)

## Baseline Confusion Matrices

### Tiny Images + Nearest Neighbor

![Tiny Image Confusion Matrix](html/tiny_nn_confusion.png)

### Bag-of-SIFT + Nearest Neighbor

![Bag of SIFT Nearest Neighbor](html/bow_nn_confusion.png)

### Bag-of-SIFT + Linear SVM

![Bag of SIFT Linear SVM](html/bow_svm_confusion.png)

## Running the Project

1. Install the required Python dependencies, including cyvlfeat.
2. Obtain the original scene recognition dataset separately.
3. Open `code/proj4.ipynb`.
4. Generate the visual vocabulary using the training images.
5. Extract Bag-of-SIFT or Spatial Pyramid features.
6. Train the selected classifier and evaluate its performance.

The Spatial Pyramid Matching implementation is available in `code/spm_extra_credit.py`.

Generated vocabulary files and datasets are not included in this repository and must be recreated locally.

## Key Skills Demonstrated

- Classical computer vision
- Image feature engineering
- Dense SIFT feature extraction
- K-Means clustering
- Support Vector Machines
- Spatial Pyramid Matching
- Hyperparameter optimization
- Stratified evaluation
- Confusion matrix analysis
- Experimental model comparison

## Limitations and Future Work

Some model configurations were explored using test-set results, making the comparisons exploratory rather than fully independent estimates of generalization.

The visual vocabulary was also constructed before the validation splits.

Future improvements include:

- Independent vocabulary construction within each validation split.
- Evaluation on larger and more diverse datasets.
- Comparison with deep learning-based scene recognition.
- Optimization of feature extraction and classification efficiency.

## Project Background

Developed as part of graduate-level Computer Vision coursework at the University of Regina.

## Author

Hafiz Muhammed Abdul Rehman

Master's Student — Software Systems Engineering
