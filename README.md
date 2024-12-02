# Investigating the Effects of Training Techniques on Classification Robustness: A group project by Group 8 of CS 7641, Fall '24

This repository contains the code, notebooks, and resources for our project on adversarial robustness and model evaluation. The project directory is organized as follows:

---

## Directory Structure

### `model_training_and_eval_directory/`
This directory contains the core scripts for creating, training, and evaluating machine learning models, as well as conducting adversarial training and attacks.

- **`model_training_and_eval_directory/advTrainer.py`**: Implements (supervised) PGD-adversarial training methods for the model to improve robustness against adversarial attacks.
- **`model_training_and_eval_directory/create_dataset.py`**: Script to create and preprocess the dataset used for training and evaluation.
- **`model_training_and_eval_directory/create_model.py`**: Defines the model architecture and instantiates the CNN model for training.
- **`model_training_and_eval_directory/evaluate.py`**: Evaluation script to measure (supervised) clean accuracy and robust accuracy (using adversarial examples).
- **`model_training_and_eval_directory/ML_Project_Group_8_Training.ipynb`**: Jupyter notebook for model training loop.
- **`model_training_and_eval_directory/Unsupervised_GMM_exp.ipynb`**: Jupyter notebook for training and evaluation loop for unsupervised learning.
- **`model_training_and_eval_directory/pgd_attack.py`**: Implements the PGD (Projected Gradient Descent) attack for adversarial training.
- **`model_training_and_eval_directory/requirements.txt`**: Lists the required Python packages and dependencies for running the project.
- **`model_training_and_eval_directory/train.py`**: Script to train the model with options for standard and adversarial training for the supervised learning setting.
- **`model_training_and_eval_directory/utils.py`**: Contains utility functions used across multiple scripts (e.g., helper functions for model training and evaluation).

---

### `preprocessing_code_directory/`
This directory includes code for exploratory data analysis (EDA) and data preprocessing.

- **`preprocessing_code_directory/MLProject_EDA.ipynb`**: Jupyter notebook for performing exploratory data analysis on the dataset, including visualization and summary statistics.
- **`preprocessing_code_directory/mlproject_eda.py`**: Python script version of the EDA notebook, which can be run without a Jupyter environment.

---

### `report_images/`
Contains images and diagrams used in the project report.

- **`report_images/gantt_chart.png`**: Gantt chart showing the project timeline and milestones.
- **`report_images/irregular.png`**: Visualization of irregular loss landscape with classical training.
- **`report_images/panda_example.png`**: Example image used to illustrate certain dataset characteristics.
- **`report_images/pgd_formula.png`**: Image showing the formula for the PGD attack used in adversarial robustness.
- **`report_images/regular.png`**: Visualization of regular loss landscape with adversarial training.

---

### `visualizations/`
This directory holds visualizations illustrating different stages of preprocessing, adversarial training, and model evaluation.

- **`visualizations/augmentAfter.png`**: Image showing a datapoint after augmentation.
- **`visualizations/augmentBefore.png`**: Image showing a datapoint before augmentation.
- **`visualizations/PGDAT_AdvAcc_CM.png`**: Confusion matrix of the model on Square-attacked test set after PGD-based adversarial training.
- **`visualizations/PGDAT_CleanAcc_CM.png`**: Confusion matrix of the model on clean test set after PGD-based adversarial training.
- **`visualizations/NormT_AdvAcc_CM.png`**: Confusion matrix of the model on Square-attacked test set after classical training.
- **`visualizations/NormT_CleanAcc_CM.png`**: Confusion matrix of the model on clean test set after classical training.
- **`visualizations/tSNE_CIFAR.png`**: Result of t-SNE dimensionality reduction applied to CIFAR-10 with 20 samples per class.
- **`visualizations/tSNE_CIFAR_all_datapoints.png`**: Result of t-SNE dimensionality reduction applied to CIFAR-10 for the entire dataset.
- **`visualizations/gaussianAfter.png`**: Visualization showing data after applying Gaussian noise.
- **`visualizations/gaussianBefore.png`**: Visualization showing data before applying Gaussian noise.
- **`visualizations/original.png`**: Original data sample before any adversarial perturbation.
- **`visualizations/perturbed.png`**: Adversarially perturbed version of the original data sample.

---

### Other Files

- **`.gitignore`**: Specifies files and directories that should be ignored by Git, typically including logs, environment files, and other non-essential files.
- **`main.py`**: Main script that Streamlit runs to demonstrate the project report.
