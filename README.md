# UCS654 Predictive Analysis Using Statistics  
## Assignment–2  
## Learning Probability Density Functions Using Roll-Number-Parameterized Non-Linear Model

---

## 1. Introduction

This assignment focuses on learning an **unknown probability density function (PDF)** using real-world air quality data. A nonlinear transformation parameterized by the university roll number is applied to the data, and a **Generative Adversarial Network (GAN)** is used to learn the probability distribution of the transformed variable using samples only. No analytical or parametric form of the probability density function is assumed.

The explanations and results presented in this document are based strictly on the outputs shown in the provided screenshots.

---

## 2. Dataset Information

- **Dataset:** India Air Quality Dataset (Kaggle)
- **Feature Used:** Nitrogen Dioxide (NO₂) concentration
- **Variable Representation:** Original values are denoted by \(x\)

Before processing, missing and invalid NO₂ values are removed. Only the cleaned NO₂ column is used for further analysis.

---

## 3. Methodology

The complete methodology consists of three major steps: data transformation, GAN-based distribution learning, and PDF approximation.

---

### Step 1: Roll-Number-Based Nonlinear Transformation

Each NO₂ value \(x\) is transformed into a new variable \(z\) using the nonlinear transformation:

\[ z = x + a_r \sin(b_r x) \]

The transformation parameters depend on the university roll number \(r\):

\[ a_r = 0.5 \times (r \bmod 7) \]
\[ b_r = 0.3 \times ((r \bmod 5) + 1) \]

For the roll number **102317177**, the computed parameters (as shown in the execution output) are:

| Parameter | Value |
|----------|-------|
| \(a_r\) | 2.0 |
| \(b_r\) | 0.9 |

This nonlinear sinusoidal transformation alters the shape of the original distribution, ensuring that the resulting PDF has no simple analytical form.

After transformation, the data is standardized to improve GAN training stability.

---

### Step 2: Learning the Probability Distribution Using GAN

The transformed variable \(z\) is assumed to be sampled from an **unknown probability distribution**. Since no parametric form is available, a **Generative Adversarial Network (GAN)** is used to learn this distribution directly from samples.

The GAN consists of two neural networks:

- **Generator:** Produces synthetic samples that resemble the transformed data
- **Discriminator:** Distinguishes between real and generated samples

Both networks are trained simultaneously in an adversarial manner.

---

### Step 3: PDF Approximation from Generator Samples

After GAN training, a large number of samples are generated using the trained generator. Since GANs do not provide an explicit density function, **Kernel Density Estimation (KDE)** is applied to the generated samples to approximate the learned probability density function.

---

## 4. GAN Architecture

### Generator Network

Based on the model summary shown in the screenshots:

| Layer | Output Shape | Parameters |
|------|-------------|------------|
| Dense | (None, 64) | 576 |
| Dense | (None, 32) | 2,080 |
| Dense | (None, 1) | 33 |
| **Total Parameters** |  | **2,689** |

The generator maps random noise to scalar values representing generated \(z\) samples.

---

### Discriminator Network

| Layer | Output Shape | Parameters |
|------|-------------|------------|
| Dense | (None, 64) | 128 |
| Dense | (None, 32) | 2,080 |
| Dense | (None, 1) | 33 |
| **Total Parameters** |  | **2,241** |

During GAN training, the discriminator is frozen while training the generator, which explains the non-trainable parameter count observed in the output.

---

## 5. Training Results

### Loss Behavior

From the training logs shown in the screenshots:

- Initial discriminator loss is approximately **0.73**
- Generator loss remains close to **0.69** throughout training
- Loss values fluctuate slightly but do not diverge

This behavior indicates a stable adversarial training process.

---

## 6. Result Graph

The plot titled **"Probability Density Learned Using GAN"** shows the KDE-based probability density estimated from generator samples.

**Key observations from the graph:**
- A smooth, continuous density curve
- A single dominant peak around the central \(z\) value
- Gradual decay on both sides, forming realistic distribution tails

This confirms that the GAN has successfully learned the overall structure of the transformed data distribution.

---

## 7. Observations

### Mode Coverage

The learned density exhibits a clear dominant mode, indicating that the generator successfully captures the primary structure of the transformed data distribution. There is no evidence of mode collapse, and the generator does not degenerate into producing constant values.

### Training Stability

The generator and discriminator losses remain within a narrow range across epochs. Minor oscillations are observed, which are expected in GAN training. Overall, the training process remains stable without divergence.

### Quality of Generated Distribution

The KDE plot obtained from generator samples is smooth and closely aligns with the empirical distribution of the transformed data. This demonstrates that the GAN effectively models the underlying distribution without assuming any predefined parametric form.

---

## 8. Conclusion

In this assignment, a roll-number-based nonlinear transformation was applied to NO₂ air quality data. A Generative Adversarial Network was then used to learn the probability density function of the transformed variable using data samples only. The results demonstrate that GANs are effective tools for modeling unknown probability distributions in a data-driven manner.

---

## 9. Software and Tools Used

- Python
- NumPy
- Pandas
- TensorFlow / Keras
- Matplotlib
- SciPy
- Google Colab

