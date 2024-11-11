import streamlit as st
import pandas as pd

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
# Data Preprocessing Section
st.markdown("### Data Preprocessing")
st.write("""
We used three preprocessing techniques on our training data in an attempt to improve the resultant clean accuracies and robustness:
- **Dataset Class Balancing:** We were surprised to learn that the training data for MNIST had a relatively uneven distribution of classes,
         with the smallest class (5) having only about 80 percent as many samples as the largest (1). To provide more training data for
         underrepresented classes, we generated additional artifical samples by applying image translations and image scaling (to reduce
         the chance of overfitting) to samples from each class. Samples were created such that all classes in the resulting dataset had
         an equal number of samples.
""")
st.image(["./preprocessing_photos/augmentBefore.png", "./preprocessing_photos/augmentAfter.png"], caption=["Original", "New Synthetic Sample"])
st.write("""
- **Image Augmentation:** We applied a small random crop to to the training data as well as random horizontal flips in attempt to reduce
         overfitting and increase our model's invariance to the spatial location of the digits/objects in the images. Horizontal flips
         were not applied to data for MNIST since flipped digits are not accurate samples for most numbers.
- **Gaussian Noise:** We added random gaussian noise to training images in an effort to increase robustness and reduce the likelihood
         of the model overfitting to small details.
""")
st.image(["./preprocessing_photos/gaussianBefore.png", "./preprocessing_photos/gaussianAfter.png"], caption=["Original", "Gaussian Noise Added"])

# Machine Learning Models Section
st.markdown("### Machine Learning Techniques")
st.write("""
We intend to apply and evaluate the following machine learning methods:
- **Baseline Supervised Learning:** Perform classical supervised training on a convolutional neural network (CNN) using batch gradient descent.
- **Adversarial Supervised Training:** Perform adversarial training using PGD-10 (Projected Gradient Descent) [3] as an inner maximization step to improve robustness.
- **Baseline Unsupervised Learning:** Use Gaussian Mixture Model as a baseline model; adversarial techniques will be applied if adaptable.
         
This follows from our project proposal. For our midterm checkpoint, we have implemented and evaluated both our supervised learning techniques - the baseline classical training, and adversarial training.
Their implementations will be described below.
""")

st.markdown("#### Supervised Learning")
st.write("""
Here, we will describe the training configuration we used for both of our supervised training techniques. Our baseline supervised learning method follows the below exactly, while our adversarial training method follows the below settings but also has its own interesting properties which will be described in the next section.

- **Datasets:** We performed experiments for both the MNIST and CIFAR-10 datasets.
- **Convolutional Neural Network model architecture:** We trained a CNN with three convolutional layers, each of which is succeeded by a ReLU and Max-Pooling operation, finally concluded with two fully-connected layers. Our choice to use a CNN was based on its suitability and high performance on image data as compared to a regular multi-layered perceptron based on our initial iterations.
While our initial plan during the proposal was to use the `ResNet18` architecture, a simpler CNN performed satisfactory given the datasets we considered. It provided a better balance between model performance and training feasibility.
- **Training - Validation - Test split:** We split our data in the form of 60,000 - 8,000 - 2,000 respectively.
- **Common hyper-parameters:** For MNIST and CIFAR-10, we performed 10 and 50 epochs respectively (the RGB CIFAR-10 dataset is significantly more complex than the grayscale handwritten digits of MNIST). We set a learning rate of 0.1, momentum of 0.9 and weight decay 0.0005. For CIFAR-10, we also introduce a learning rate decay (gamma = 0.1) at epochs 25 and 40 to improve convergence and avoid overshooting minima.
- **Pocket learning criterion:** During training, we save the model with the highest validation set accuracy to use during test-time evaluation.
""")

st.markdown("#### (Supervised) PGD Adversarial Training")
st.write("""We leverage the same model architecture, training set-up and hyperparameters as the baseline to facilitate reliable comparison. We set up the following properties of adversarial training:""")
st.write("""- Inner Maximization: A PGD attack is performed on the training samples before fed to the Batch Gradient Descent training algorithm. The parameters of the PGD attacker L infinity norm perturbation bound epsilon, perturbation step size alpha, and step count are as follows:""")

st.markdown("**MNIST:**")
st.latex(r"""
\epsilon = \frac{16}{255}, \quad \alpha = \frac{2}{255}, \quad \text{steps} = 20
""")

st.markdown("**CIFAR-10:**")
st.latex(r"""
\epsilon = \frac{8}{255}, \quad \alpha = \frac{2}{255}, \quad \text{steps} = 10
""")

st.write("""
- **Validation:** PGD accuracy (the accuracy of the model on a PGD-attacked dataset) is also monitored.
- **Pocket Learning Criterion:** The model with the highest PGD validation accuracy is saved for test-time evaluation.
""")

st.write("The following formally depicts an individual 'step' of the Projected Gradient Descent attack")

st.image("./pgd_formula.png", caption="Projected Gradient Descent[3] formula.", use_column_width=True)

st.write("Here, the datapoint is perturbed by taking a step-size alpha in the direction of the gradient of the loss with respect to the input point - maximising the loss - and finally projecting it back onto the epsilon bound over the original input.")

# # Training Pipeline Section
# st.markdown("### Training Pipeline (Midterm Checkpoint)")
# st.write("""
# The following methods have been implemented, trained on MNIST/CIFAR-10 with a training-validation-test split of 60,000 - 8,000 - 2,000, and evaluated as of 11/08/24:
# """)

# st.markdown("#### Baseline Supervised Learning")
# st.write("""
# A CNN model with 3 convolution layers is trained using Batch Gradient Descent.
# - **MNIST:** 10 epochs with a fixed learning rate of 0.1, momentum = 0.9, and weight decay = 0.0005.
# - **CIFAR-10:** 50 epochs with the same initial hyperparameters as MNIST, but with learning rate decay (gamma = 0.1) at epochs 25 and 40.
# - **Pocket Learning Criterion:** The model with the highest clean validation accuracy is saved for test-time evaluation.
# """)

# st.markdown("#### PGD - Adversarial Training")
# st.write("""A cnn model with 3 convolution layers is trained with Batch Gradient Descent, using the same hyperparameters as the baseline, with the following modifications:""")
# st.write("""- Inner Maximization: A PGD attack is performed on the training samples before fed to the BGD training algorithm. The parameters of the PGD attacker L infinity norm perturbation bound epsilon, perturbation step size alpha, and step count are as follows:""")

# st.markdown("**MNIST:**")
# st.latex(r"""
# \epsilon = \frac{16}{255}, \quad \alpha = \frac{2}{255}, \quad \text{steps} = 20
# """)

# st.markdown("**CIFAR-10:**")
# st.latex(r"""
# \epsilon = \frac{8}{255}, \quad \alpha = \frac{2}{255}, \quad \text{steps} = 10
# """)

# st.write("""
# - **Validation:** PGD accuracy (the accuracy of the model on a PGD-modified dataset) is also monitored.
# - **Pocket Learning Criterion:** The model with the highest PGD validation accuracy is saved for test-time evaluation.
# """)

# Evaluation Methodology Section
st.markdown("### Evaluation Methodology")
st.write("""
To better understand the effects of preprocessing steps and the differences between baseline and adversarial training, we evaluate models trained with and without each preprocessing method (class balancing, image augmentation, and Gaussian noise) for both training algorithms.

For each model saved from the training pipeline, the following metrics are evaluated:
- **Clean Accuracy:** The classification accuracy of the model on the original (unperturbed) test images.
- **Robust Accuracy (Square Attack):** The classification accuracy of the model on test images perturbed (with epsilon as perturbation bound) by the black-box Square Attack. Black-box in the context of adversarial machine learning refers to attacks that do not leverage internal properties/parameters of the model, essentially treating it as a black-box and learning about it via repeated querying.
""")

st.markdown("#### Square Attack Parameters")
st.latex(r"""
\text{MNIST:} \quad \epsilon = \frac{16}{255}, \quad \text{random restarts} = 1, \quad \text{number of queries} = 5000
""")
st.latex(r"""
\text{CIFAR-10:} \quad \epsilon = \frac{8}{255}, \quad \text{random restarts} = 1, \quad \text{number of queries} = 5000
""")

st.write("""
We also display an example of a perturbed image versus the original in a successful Square Attack instance during test-time evaluation.
The original image of class **9** is perturbed to be classified as class **2**. Although not extremely obvious, a faint outline of a "2-like" shape can be seen in the background.
""")

st.image("./original.png", caption="Original Image, Class 9", use_column_width=True)
st.image("./perturbed.png", caption="Perturbed Image, Classified as 2", use_column_width=True)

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

### Results (Midterm Checkpoint):
Note: We do not perform data balancing on CIFAR-10, as the dataset itself is already balanced by design.
""")

# Explanation of Configuration
st.markdown("""
#### Configuration Legend
The configuration labels (e.g., `FFF`, `TTT`) indicate whether the following preprocessing steps were applied:
- The first character: **Balancing** (`T` = Applied, `F` = Not Applied)
- The second character: **Augmentation** (`T` = Applied, `F` = Not Applied)
- The third character: **Gaussian Noise** (`T` = Applied, `F` = Not Applied)
""")

# Data for MNIST Standard Training
mnist_standard_data = [
    ["FFF", "98.90%", "91.65%"],
    ["FFT", "98.75%", "91.90%"],
    ["FTF", "99.20%", "89.45%"],
    ["FTT", "98.75%", "91.05%"],
    ["TFF", "99.05%", "90.40%"],
    ["TFT", "98.75%", "86.40%"],
    ["TTF", "98.75%", "88.90%"],
    ["TTT", "98.70%", "79.20%"]
]

# Data for MNIST Adversarial Training
mnist_adversarial_data = [
    ["FFF", "98.90%", "97.55%"],
    ["FFT", "99.10%", "97.60%"],
    ["FTF", "98.65%", "96.40%"],
    ["FTT", "98.90%", "96.70%"],
    ["TFF", "99.25%", "97.80%"],
    ["TFT", "98.95%", "95.85%"],
    ["TTF", "99.05%", "97.85%"],
    ["TTT", "99.15%", "95.60%"]
]

# Data for CIFAR-10 Standard Training
cifar10_standard_data = [
    ["FF", "72.40%", "0.20%"],
    ["FT", "71.45%", "0.80%"],
    ["TF", "79.25%", "0.90%"],
    ["TT", "76.65%", "0.95%"]
]

# Data for CIFAR-10 Adversarial Training
cifar10_adversarial_data = [
    ["FF", "52.50%", "28.85%"],
    ["FT", "52.35%", "28.50%"],
    ["TF", "47.20%", "27.25%"],
    ["TT", "46.75%", "26.30%"]
]

# Creating DataFrames
mnist_standard_df = pd.DataFrame(mnist_standard_data, columns=["Preprocessing Config", "Clean Accuracy", "Square Accuracy"])
mnist_adversarial_df = pd.DataFrame(mnist_adversarial_data, columns=["Preprocessing Config", "Clean Accuracy", "Square Accuracy"])
cifar10_standard_df = pd.DataFrame(cifar10_standard_data, columns=["Preprocessing Config", "Clean Accuracy", "Square Accuracy"])
cifar10_adversarial_df = pd.DataFrame(cifar10_adversarial_data, columns=["Preprocessing Config", "Clean Accuracy", "Square Accuracy"])

# Displaying DataFrames in Streamlit
st.write("""
#### MNIST Standard Training Results
""")
st.dataframe(mnist_standard_df)

st.write("""#### MNIST PGD Adversarial Training Results""")
st.dataframe(mnist_adversarial_df)

st.write("""#### CIFAR-10 Standard Training Results""")
st.dataframe(cifar10_standard_df)

st.write("""#### CIFAR-10 PGD Adversarial Training Results""")
st.dataframe(cifar10_adversarial_df)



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
