import streamlit as st

# Title
st.title("Investigating the Effects of Training Techniques on Classification Robustness")

# Introduction/Background Section
st.header("Introduction/Background")
st.write("""
Increasing the accuracy benchmarks of classification models has always been one of the main focuses in the progress of machine learning.
Recently, increasing the adversarial robustness has also become a critical goal in machine learning.
         
Robustness allows models to defend against adversarial attacks [1](#ref1)—carefully modified inputs designed to mislead classification models. 
On a more theoretical note, achieving robustness typically implies creating models with the desirable traits of smoother decision boundaries or loss landscapes [2](#ref2).
In this study we explore the effects of supervised and (especially) unsupervised training methods, such as clustering, on adversarial robustness using image classification tasks.
""")

st.image("./panda_example.png", caption="An example of a panda being classified incorrectly after small perturbations are added [1]", use_column_width=True)

col1, col2 = st.columns(2)

# Column 1: Display an image
with col1:
    st.image("./regular.png", caption="A robust model with a smooth loss landscape", use_column_width=True)

# Column 2: Display a PDF download link
with col2:
    st.image("./irregular.png", caption="A non-robust model with a rugged loss landscape", use_column_width=True)
   
st.write("""
### Datasets
The datasets we will work on are as follows.
- **MNIST*:* Handwritten digits; Training set of 60,000 examples
- **CIFAR-10:** 10 classes with 6000 images per class.
- **CIFAR-100:** 100 classes with 60 images per class.

- **Dataset Links:** 
    - [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
    - [CIFAR-10/100](https://www.cs.toronto.edu/~kriz/cifar.html)
""")


    
# Problem Definition Section
st.header("Problem Definition")
st.write("""
### Motivation
Most research on adversarial robustness has focused on supervised learning methods.
While adversarial training on supervised training has shown promising results, there is limited understanding of how unsupervised training methods impact model robustness.

### Problem
We hope to understand the relationship between unsupervised methods and robustness compared to supervised methods. 
Specifically:
1. Investigate how unsupervised learning methods compare to supervised methods in accuracy and robustness.
2. Explain the differences or similarities from 1.
3. Experiment on adversarial training techniques applied originally on supervised algorithms and modify them to work on unsupervised algorithms.
""")

# Methods Section
st.header("Methods")
st.write("""
### Data Preprocessing
We will try a combination of the techniques listed below and determine what leads to better clean accuracy and robustness for the algorithms in the next section.
- **Dimensionality Reduction:** PCA will be used to reduce the dimensionality of datasets while preserving essential features. 
- **Apply Gaussian Noise:** May help with robustness, as this can prevent overfitting to tiny details and modifications.
- **Image Resizing / Augmentation**

### Machine Learning Models
The following learning methods will be evaluated:
- **Baseline Supervised Learning:** Train a basic classification model using ResNet18().
- **Adversarial Supervised Training:** Use PGD-10 (Projected Gradient Descent)[3] as an inner maximization step in classical adversarial training to improve robustness.
- **Baseline Unsupervised Learning:** DBScan as a baseline, apply adversarial techniques if adaptable.
""")

st.image("./pgd_formula.png", caption="Projected Gradient Descent[3] formula.", use_column_width=True)

# Results and Discussion Section
st.header("Results and Discussion")
st.write("""
### Quantitative Metrics
The project will evaluate models using the following metrics:
- **Clean Accuracy:** Measures performance on unperturbed test data. For clustering, we may use the mode in a cluster to represent the prediction for each image.
- **Robust Accuracy:** Measures performance under adversarial attacks (e.g., square attack [4](#ref4)). A black box attack is chosen so we can evaluate unsupervised techniques as well.
- **F-Score:** Precision and recall will be used to account for false positives and false negatives.
- **Confusion Matrix:** Used to better visualize which classes are being misclassified into other classes. Especially important when we attempt to explain how adversarial attacks are happening.

### Project Goals
- Compare the accuracy-robustness trade-off [5](#ref5) of resultant models from vanilla supervised / unsupervised algorithms.
- Use the F-Score and Confusion Matrix to explain the comparison results.
- Implement some variant of adversarial training techniques for unsupervised training.

### Expected Results
- Hypothesis: Adversarial training will yield the most robust models under adversarial attack, followed by vanilla unsupervised learning methods showing some level of robustness. Supervised learning is likely to have the highest clean accuracy but lower robustness to adversarial examples.
- Checking the confusion matrix, we should be able to identify whether the most easily misclassified classes are similar between supervised / unsupervised methods.
- Come up with a non-projected-gradient-based technique for a clustering model.
""")

# Gantt Chart
st.header("Gantt Chart")
st.image("./gantt_chart.png", caption="Gantt Chart", use_column_width=True)
st.write("""
Also viewable on [Google Sheets](https://docs.google.com/spreadsheets/d/1_U8uho-aOUsXM98wRW4f6Jyi_Dd3-Hm3HcUvwcsec08/edit?usp=sharing)
""")

# Contribution Table
st.header("Contribution Table")
st.write("""
| Name                        | Proposal Contributions                |
|-----------------------------|---------------------------------------|
| Jonathan Weiping W Li       | Proposal Document                     |
| Richard Hayden Narey        | Proposal Video                        |
| Rameen Gauher               | Presentation Slides                   |
| Rithik Appachi Senthilkumar | Streamlit and GitHub repository setup |
""")

# Proposal Video
st.header("Proposal Video")
st.write("""
[Proposal Video](https://www.youtube.com/watch?v=lfOaPJ_8ElQ)
""")

# References
st.header("References")
st.markdown("""
<a id="ref1">[1]</a> I. J. Goodfellow, J. Shlens, and C. Szegedy, “EXPLAINING AND HARNESSING ADVERSARIAL EXAMPLES,” International Conference on Learning Representations (ICLR), 2015. Available: [https://arxiv.org/abs/1412.6572](https://arxiv.org/abs/1412.6572)

<a id="ref2">[2]</a> A. Ilyas, S. Santurkar, D. Tsipras, L. Engstrom, B. Tran, and A. Madry, "Adversarial examples are not bugs, they are features," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019. Available: [https://arxiv.org/abs/1905.02175](https://arxiv.org/abs/1905.02175)

<a id="ref3">[3]</a> A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks," *International Conference on Learning Representations (ICLR)*, 2018. Available: [https://openreview.net/forum?id=rJzIBfZAb](https://openreview.net/forum?id=rJzIBfZAb)

<a id="ref4">[4]</a> M. Andriushchenko, F. Croce, N. Flammarion, and M. Hein, "Square Attack: A Query-Efficient Black-Box Adversarial Attack via Random Search," pp. 484–501, Aug. 2020. Available: [https://doi.org/10.1007/978-3-030-58592-1_29](https://doi.org/10.1007/978-3-030-58592-1_29)

<a id="ref5">[5]</a> H. Zhang, Y. Yu, J. Jiao, E. P. Xing, L. El Ghaoui, and M. I. Jordan, "Theoretically Principled Trade-off between Robustness and Accuracy," *International Conference on Machine Learning (ICML)*, 2019, pp. 7472-7482. Available: [https://arxiv.org/abs/1901.08573](https://arxiv.org/abs/1901.08573)
""", unsafe_allow_html=True)
