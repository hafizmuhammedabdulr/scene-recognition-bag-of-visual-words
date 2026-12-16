# ENSE 812 – Assignment 4: Scene Recognition

## 1. Project Overview

The objective of this project is to implement and evaluate different computer vision techniques for scene recognition.

The project uses a dataset containing 15 scene categories, with 1,500 training images and 1,500 testing images.

I implemented the required scene recognition pipeline, compared different feature extraction and classification methods, conducted additional experiments, and implemented two extra-credit techniques.

The main goal was to investigate how image representations, visual vocabulary size, classifier selection, and spatial information affect scene classification accuracy.

## 2. Mandatory Project Implementation

### 2.1 Tiny Image Features

I implemented the `get_tiny_images()` function.

Each input image is resized to a small fixed resolution, converted into a feature vector, and normalized.

These features provide a simple baseline for scene recognition.

Classifier: Nearest Neighbor

**Test accuracy: 22.27%**

### 2.2 Nearest Neighbor Classification

I implemented `nearest_neighbor_classify()` to predict image categories based on feature similarity.

The classifier compares test image features with training image features and assigns the category of the nearest training example.

This method was evaluated using both tiny image features and Bag-of-SIFT features.

### 2.3 Visual Vocabulary Construction

I implemented `build_vocabulary()` using dense SIFT descriptors and k-means clustering.

Dense SIFT descriptors are extracted from training images, and k-means is used to construct a visual vocabulary.

The original implementation uses 200 visual words.

I also constructed vocabularies containing 50, 100, and 400 visual words to investigate the effect of vocabulary size on classification accuracy.

### 2.4 Bag-of-SIFT Feature Extraction

I implemented `get_bags_of_sifts()`.

For each image, dense SIFT descriptors are extracted and assigned to the nearest visual vocabulary words.

A histogram of visual word frequencies is generated and normalized to produce the final image representation.

Classifier: Nearest Neighbor

**Test accuracy: 53.00%**

### 2.5 Linear SVM Classification

I implemented `svm_classify()` to classify images using Bag-of-SIFT features.

A linear Support Vector Machine learns decision boundaries between the 15 scene categories.

The original 200-word Bag-of-SIFT model achieved:

**Test accuracy: 67.00%**

This significantly improved upon the nearest neighbor approaches.

## 3. Additional Experiments

### 3.1 Effect of Visual Vocabulary Size

I evaluated Bag-of-SIFT features using different vocabulary sizes.

| Vocabulary Size | Test Accuracy |
|---|---|
| 50 words | 58.73% |
| 100 words | 64.53% |
| 200 words | 67.00% |
| 400 words | 68.27% |

The results show that increasing the vocabulary size improved classification accuracy in these experiments.

The 400-word vocabulary achieved the highest accuracy among the tested vocabulary sizes.

### 3.2 Repeated Stratified Evaluation

I conducted five repeated stratified train/test splits using the original 200-word Bag-of-SIFT features and a Linear SVM.

Results:

- Split 1: 66.40%
- Split 2: 65.87%
- Split 3: 68.13%
- Split 4: 67.20%
- Split 5: 68.80%

**Mean accuracy: 67.28%**

**Standard deviation: 1.08 percentage points**

This experiment examined how classification accuracy varied across different data partitions.

The visual vocabulary was fixed before these splits, so this is a repeated stratified holdout experiment rather than a fully independent cross-validation pipeline.

### 3.3 Linear SVM Hyperparameter Tuning

I created an 80/20 stratified training-validation split to investigate the effect of the SVM regularization parameter C.

Using the original 200-word features:

| C Value | Validation Accuracy |
|---|---|
| 0.01 | 52.67% |
| 0.1 | 57.00% |
| 1 | 61.33% |
| 5 | 64.67% |
| 10 | 60.67% |
| 50 | 58.00% |
| 100 | 58.33% |

The best validation accuracy was 64.67%, achieved using C = 5.

These experiments helped identify suitable classifier settings.

## 4. Extra Credit Implementation

### 4.1 Nonlinear SVM Using RBF Kernel

I implemented and evaluated a nonlinear SVM classifier using the Radial Basis Function (RBF) kernel.

The objective was to investigate whether nonlinear decision boundaries could improve classification performance compared with a linear SVM.

Implementation details:

- Feature representation: Bag-of-SIFT
- Visual vocabulary: 400 words
- Classifier: sklearn.svm.SVC
- Kernel: RBF
- C = 5
- Gamma = 1

Results:

- RBF SVM validation accuracy: 67.33%
- RBF SVM test accuracy: 70.20%
- Linear SVM test accuracy with 400 words: 68.27%

The RBF SVM improved test accuracy by 1.93 percentage points compared with the 400-word linear SVM.

**How to run:**

1. Open `code/proj4.ipynb`.
2. Generate the 400-word Bag-of-SIFT training and testing features.
3. Train `sklearn.svm.SVC(kernel="rbf", C=5, gamma=1)` on the training features.
4. Predict the testing labels.
5. Calculate the classification accuracy.

### 4.2 Spatial Pyramid Matching (SPM)

I implemented Spatial Pyramid Matching to incorporate spatial information into the Bag-of-SIFT representation.

A standard Bag-of-SIFT histogram ignores where visual features appear within an image.

Spatial Pyramid Matching addresses this limitation by dividing an image into multiple spatial regions and constructing histograms for each region.

**Implementation file:** `code/spm_extra_credit.py`

**Function:** `get_spm_features(image_paths, vocab_filename)`

Implementation details:

- Dense SIFT descriptors
- Vocabulary size: 400 visual words
- Three spatial pyramid levels
- Level 0: 1 × 1 grid
- Level 1: 2 × 2 grid
- Level 2: 4 × 4 grid
- Pyramid weights: 0.25, 0.25, 0.50
- Total spatial regions: 21
- Feature vector dimensions: 21 × 400 = 8,400
- Final feature normalization: L2

The spatial histograms are concatenated to create a single feature vector for each image.

**Classifier configuration:**

- Classifier: LinearSVC
- C = 10
- Loss = hinge
- Tolerance = 0.001
- Maximum iterations = 20,000
- Random state = 0

**SPM hyperparameter tuning:**

| C Value | Validation Accuracy |
|---|---|
| 0.1 | 67.33% |
| 1 | 73.00% |
| 5 | 74.67% |
| 10 | 75.00% |
| 50 | 74.67% |

The best validation result was achieved using C = 10.

**Final SPM results:**

- Training images: 1,500
- Testing images: 1,500
- Feature dimensions: 8,400
- Validation accuracy: 75.00%
- Test accuracy: 75.93%

The SPM model improved test accuracy by 8.93 percentage points compared with the original 200-word Bag-of-SIFT + Linear SVM baseline.

**How to run:**

1. Activate the project Python environment.
2. Open `code/proj4.ipynb`.
3. Load the training and testing image paths and labels.
4. Ensure that `vocab_400.pkl` is available in the code directory.
5. Import the SPM function:

   `from spm_extra_credit import get_spm_features`

6. Generate SPM features for the training and testing images using the 400-word vocabulary.
7. Train a LinearSVC classifier using C = 10.
8. Predict the test labels and calculate classification accuracy.

The SPM implementation is saved separately to preserve the professor-provided mandatory functions.

## 5. Overall Classification Results

| Method | Test Accuracy |
|---|---|
| Tiny Images + Nearest Neighbor | 22.27% |
| Bag-of-SIFT + Nearest Neighbor | 53.00% |
| Bag-of-SIFT + Linear SVM (200 words) | 67.00% |
| Bag-of-SIFT + Linear SVM (400 words) | 68.27% |
| Bag-of-SIFT + RBF SVM (400 words) | 70.20% |
| Spatial Pyramid + Linear SVM (400 words) | 75.93% |

**Best-performing model: Spatial Pyramid Matching with Linear SVM, achieving 75.93% test accuracy.**

The results suggest that incorporating spatial information provides a useful improvement over global Bag-of-SIFT histograms for this scene recognition dataset.

The comparisons should be interpreted as exploratory because some model choices, including vocabulary size, were investigated using test-set results.

## 6. Project Files

Main implementation:

- `code/student_code.py` – Mandatory scene recognition functions.
- `code/proj4.ipynb` – Main notebook for experiments and evaluation.
- `code/spm_extra_credit.py` – Spatial Pyramid Matching implementation.
- `code/vocab_400.pkl` – 400-word visual vocabulary.

Report:

- `html/index.html` – Project report.
- `html/` – Confusion matrices, experimental graphs, and other report images.

Additional vocabulary files and experiment outputs are maintained in the project directory.

## 7. Software and Libraries

The project was developed using Python and Jupyter Notebook.

Main libraries:

- NumPy
- OpenCV
- cyvlfeat
- scikit-learn
- Matplotlib
- pickle

The experiments were performed using a Conda Python environment.

## 8. Conclusion

This assignment provided practical experience in image feature extraction, visual vocabulary construction, nearest neighbor classification, Support Vector Machines, experimental evaluation, and spatial image representations.

The original Tiny Image baseline achieved 22.27% accuracy. Bag-of-SIFT improved performance, while Linear SVM provided further improvements.

Additional experiments demonstrated the effects of vocabulary size and classifier hyperparameters.

The nonlinear RBF SVM achieved 70.20% test accuracy.

The best result was obtained using Spatial Pyramid Matching with a Linear SVM, achieving 75.93% test accuracy.

Overall, the project demonstrated the importance of feature representation and spatial information in scene recognition.