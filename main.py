import streamlit as st
# note: add reference, gantt chart, contribution table, cut down on words
# Title
st.title("Investigating the Effects of Training Techniques on Classification Robustness")

# Introduction/Background Section
st.header("Introduction/Background")
st.write("""
Increasing the accuracy benchmarks of classification models has always been one of the main focuses in the progress of machine learning.
Recently, increasing the adversarial robustness has also become a critical goal in machine learning.
         
Practically speaking, robustness allows models to defend against adversarial attacks—carefully modified inputs, within a reasonable amount of perturbation from normal inputs, designed to mislead classification models. 
On a more theoretical note, achieving robustness typically involves creating models with the desirable traits of smoother decision boundaries or loss landscapes.
In this study we will explore the effects of supervised and (especially) unsupervised training methods, such as clustering, on adversarial robustness using image classification tasks.
  
### Datasets
The datasets used we will work on include CIFAR-100 and Tiny ImageNet.

- **CIFAR-100:** 100 classes with 600 images per class.
- **Tiny ImageNet:** A subset of the ImageNet dataset, 200 classes with 500 training images per class. Test to see if methods and explanations scale.

- **Dataset Links:** 
    - [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)
    - [Tiny ImageNet](https://www.kaggle.com/c/tiny-imagenet)
""")

# Problem Definition Section
st.header("Problem Definition")
st.write("""
### Motivation
Most research on adversarial robustness has focused on supervised learning methods, particularly when it comes to adversarial training, which is the process of improving robustness by incorporating adversarial examples into the training process.
While supervised training has shown promising results, there is limited understanding of how unsupervised training methods impact model robustness.

### Problem
Given the importance of adversarial robustness for building reliable machine learning systems, understanding the relationship between unsupervised methods and robustness is crucial. 
We hope to accomplish the following:
1. Investigate how unsupervised learning methods compare to supervised methods in accuracy and robustness.
2. Explain the differences or similarities from 1.
3. Experiment on adversarial training techniques applied originally on supervised algorithms and modify them to work on unsupervised algorithms.
""")

# Methods Section
st.header("Methods")
st.write("""
### Data Preprocessing
This project will employ a variety of preprocessing methods to improve data quality and train robust models:
- **Dimensionality Reduction:** PCA will be used to reduce the dimensionality of datasets while preserving essential features. 
- **Feature Extraction**
- **Image Resizing / Augmentation**
We will try a combination of the techniques listed above and determine what leads to better clean accuracy and robustness for the algorithms listed below.

### Machine Learning Models
The following learning methods will be evaluated:
- **Baseline Supervised Learning:** Train a basic classification model using ResNet18().
- **Adversarial Supervised Training:** Use PGD-10 (Projected Gradient Descent) as an inner maximization step in classical adversarial training to improve adversarial robustness.
- **Baseline Unsupervised Learning:** After PCA, run k-means

""")

# Results and Discussion Section
st.header("Results and Discussion")
st.write("""
### Quantitative Metrics
The project will evaluate models using the following metrics:
- **Clean Accuracy:** Measures performance on unperturbed test data. For clustering, we may use the mode in a cluster to represent the prediction for each image in said cluster.
- **Robust Accuracy:** Measures performance under adversarial attacks (e.g., black-box square attack). A black box attack is chosen so we can evaluate unsupervised techniques as well. May need some further modification.
- **F-Score:** Precision and recall will be used to account for false positives and false negatives.
- **Confusion Matrix:** Used to better visualize which classes are being misclassified into other classes. Especially important when we attempt to explain how adversarial attacks are happening.

### Project Goals
- Compare the accuracy-robustness trade-off of resultant models from vanilla supervised / unsupervised algorithms.
- Use the F-Score and Confusion Matrix to explain the comparison results.
- Implement some variant of adversarial training techniques for unsupervised training.

### Expected Results
- We hypothesize that adversarial training will yield the most robust models under adversarial attack, followed by vanilla unsupervised learning methods showing some level of robustness. Supervised learning is likely to have the highest clean accuracy but lower robustness to adversarial examples.
- Checking the confusion matrix, we should be able to identify whether the most easily misclassified classes are similar between supervised / unsupervised methods.
- Come up with a non-projected-gradient-based technique for a clustering model.      
""")

# References
st.header("References")
st.write("""

""")
