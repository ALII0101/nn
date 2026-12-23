# EMNIST Balanced – Deep Neural Network Training and Optimization

**Course:** Neural Networks (AIE231), King Salman International University (KSIU) – Final Project

> **How to read the numbers.** Every number in this README is copied from the outputs stored in the submitted notebook. For experiments trained **without** early stopping (baseline, activation experiment, Dropout, L2, Dropout + L2) the reported training/validation values are those of the **last epoch (epoch 25)**. For experiments trained **with** early stopping, see Sections 8 and 10 for the exact definition. The figures below are exported from the saved notebook outputs. Values that were read from a plot (not printed) are marked with "≈".

## Where to find each requirement

| Project part | README section | Notebook section |
|---|---|---|
| Part 1 – Dataset exploration and preprocessing | 2 | 1. Dataset Exploration and Preprocessing |
| Part 2 – Baseline DNN | 3 | 2. Baseline Deep Neural Network (+ Activation function experiment) |
| Part 3 – Overfitting techniques | 4, 5, 6 | 3. Improving the Model and Reducing Overfitting |
| Part 4 – Hyperparameter tuning | 7, 8, 9 | 4. Hyperparameter Tuning |
| Part 5 – Final model and test evaluation | 10 | 5. Final Model Training and Evaluation |
| Part 6 – Comparison and analysis | 11 | 6. Comparing and Analyzing the Results |

---

## 1. Project Title and Objective

**Title:** Deep Neural Network Training and Optimization for EMNIST Handwritten Character Classification.

**Objective:** Build and train a fully connected Deep Neural Network (DNN) with TensorFlow/Keras for 47-class classification on the EMNIST Balanced dataset, and investigate how regularization and hyperparameter tuning improve generalization. The project is not only about reaching a high accuracy; it answers these questions with experiments:

1. Does the baseline DNN overfit, and how large is the generalization gap?
2. What is the effect of Dropout and L2 regularization, first separately and then combined?
3. Which hyperparameter configuration (depth, width, optimizer, learning rate) gives the best validation performance under Random Search with Early Stopping?
4. How well does the final optimized model generalize to the held-out test set?

---

## 2. Dataset Description, Exploration and Preprocessing

### 2.1 Dataset

EMNIST Balanced contains 131,600 grayscale 28×28 images of handwritten characters in 47 classes: 10 digits, 26 uppercase letters and 11 lowercase letters (`a b d e f g h n q r t`); the remaining lowercase letters share a class with their uppercase form. The data is loaded with TensorFlow Datasets:

```python
(ds_tr, ds_te), info = tfds.load('emnist/balanced', split=['train', 'test'],
                                 as_supervised=True, with_info=True)
```

The notebook confirms: 47 classes, 112,800 training samples and 18,800 test samples (TensorFlow 2.22.0). The class names are stored in
`LABELS = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt')`.

### 2.2 Exploration

- **Sample images:** the notebook displays 10 training images, each titled with its numeric class ID and its character label (format `ID: character`).
- **Class distribution:** the notebook counts the images of every class in the training split and plots them as a bar chart. **All 47 classes have exactly 2,400 training images** (47 × 2,400 = 112,800), so the training data is perfectly balanced. The test split has 18,800 images (47 × 400 = 18,800, consistent with 400 images per class); the notebook prints the per-class counts for the training split only.
- **Consequence of the balance:** no class weighting or resampling is required and **accuracy is an appropriate primary metric**.

![Sample images](images/sample_images.png)

![Class distribution](images/class_distribution.png)

### 2.3 Data splits

The 112,800 training images are shuffled once with seed 42 (`reshuffle_each_iteration=False`, so the split is fixed and reproducible) and divided into disjoint parts:

| Dataset | Images | Batches (size 128) |
|---|---:|---:|
| Training | 101,520 | 794 |
| Validation | 11,280 | 89 |
| Test (official EMNIST test split) | 18,800 | 147 |

The official test split is never used for training, tuning or early stopping; it is evaluated only once, for the final model.

### 2.4 Preprocessing and justification

| # | Operation | Justification |
|---|---|---|
| 1 | **Orientation correction** with `tf.image.transpose` | Images loaded from TFDS are transposed; correcting them makes the samples readable and consistently oriented. |
| 2 | **Cast to `float32`** | Raw pixels are integers; neural-network computations need floating point values. |
| 3 | **Normalization** (divide by 255 → `[0, 1]`) | Keeps inputs in a small, uniform range, which improves numerical stability and gradient-based optimization. |
| 4 | **Flattening** (`Flatten` layer, 28×28×1 → 784) | Fully connected layers need a 1-D input vector. |
| 5 | **Integer labels** (no one-hot encoding) | Labels are class IDs used with `sparse_categorical_crossentropy`, so one-hot encoding is unnecessary. |
| 6 | **Shuffled 90 % / 10 % train–validation split** | Provides unseen data for monitoring overfitting, early stopping and model selection while keeping the test set untouched. |
| 7 | **`tf.data` pipeline:** `cache()`, training-only `shuffle(10000, seed=42)`, `batch(128)`, `prefetch(1)` | Reuses the preprocessed data, randomizes the order of the training batches every epoch, gives consistent batch sizes and overlaps data loading with training. Validation and test data are not shuffled. |
| 8 | **No data augmentation** | Dropout and L2 were chosen as the two required techniques (Section 4). Validation and test data are never augmented. |

Note: the 90/10 split is a random split, not a stratified one, so the per-class counts in the training and validation sets are approximately (not exactly) equal.

---

## 3. Baseline Neural Network – Architecture and Results

### 3.1 Architecture and training configuration

`Sequential` model:

| Layer | Output | Parameters |
|---|---|---:|
| Input (28×28×1) + Flatten | 784 | 0 |
| Dense 512, ReLU | 512 | 401,920 |
| Dense 256, ReLU | 256 | 131,328 |
| Dense 128, ReLU | 128 | 32,896 |
| Dense 47, Softmax | 47 | 6,063 |
| **Total** | | **572,207** |

(The parameter counts are computed from the layer sizes.)

- Optimizer: Adam (learning rate 0.001); loss: sparse categorical cross-entropy; metric: accuracy.
- Batch size 128, 25 epochs, no regularization, no early stopping.
- **ReLU** is a standard non-saturating activation for fully connected hidden layers. **Softmax with 47 units** is the appropriate output for 47 mutually exclusive classes, and sparse categorical cross-entropy is the matching multiclass loss.
- The baseline is also built with the same `build()` function used by all later experiments, so every experiment shares the same architecture code and compilation settings.

### 3.2 Baseline results (epoch 25)

| Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---:|---:|---:|---:|
| 0.1336 | 0.8519 | 94.58 % | 83.45 % |

Training–validation accuracy gap: **11.13 percentage points (pp)**; validation-minus-training loss gap: **0.7183**.

### 3.3 Overfitting / underfitting analysis

The baseline **overfits**; it does not underfit (its training accuracy is high).

- Training loss falls steadily from ≈0.96 to 0.1336 and training accuracy rises to 94.58 %.
- Validation loss reaches its minimum of ≈0.48 around epoch 6 and then **increases** continuously to 0.8519, while validation accuracy stays flat at ≈83.5–84.5 % (peak ≈84.5 % around epochs 7–8) for the rest of the training.
- The model keeps fitting the training set after validation performance has stopped improving, which is the typical overfitting signature (a widening gap between the training and validation curves).

![Baseline learning curves](images/baseline_learning_curves.png)

### 3.4 Activation-function experiment

To choose the hidden-layer activation, the baseline architecture (Dense 512 → 256 → 128, Adam, batch size 128, 25 epochs) was trained with ReLU, tanh and ELU. Only the hidden-layer activation changes.

| Hidden Activation | Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---|---:|---:|---:|---:|
| ReLU (Baseline) | 0.1336 | 0.8519 | 94.58 % | 83.45 % |
| tanh | 0.1286 | 0.6348 | 94.88 % | 83.48 % |
| ELU | 0.1474 | 0.8716 | 93.92 % | 83.59 % |

**Observations**

- All three activations show the same overfitting pattern: ≈94–95 % training accuracy versus ≈83.5 % validation accuracy.
- **ELU gave the highest validation accuracy (83.59 %)**, followed by tanh (83.48 %) and ReLU (83.45 %), but the whole spread is only 0.14 pp and each activation was trained once, so the difference is not conclusive.
- tanh has the lowest final validation loss (0.6348). Its validation loss reaches a minimum of ≈0.48 around epoch 6 and rises less afterwards than ReLU and ELU (which rise to 0.8519 and 0.8716), but its validation accuracy is no better.
- **ReLU is kept for all later experiments**: no alternative gives a meaningful accuracy gain, and keeping ReLU keeps every later result directly comparable with the baseline.

![tanh learning curves](images/tanh_learning_curves.png)

![ELU learning curves](images/elu_learning_curves.png)

---

## 4. Selected Overfitting Techniques and Why They Were Selected

The project requires at least two techniques; **Dropout** and **L2 regularization** were selected because they reduce overfitting through different mechanisms and fit Dense networks naturally:

- **Dropout (rate 0.3)** randomly disables hidden units during training. This reduces co-adaptation between units and the dependence on individual units. It is applied after each hidden Dense layer (not after the output layer).
- **L2 regularization (coefficient 1e-4)** adds a penalty on the squared kernel weights to the loss, which encourages smaller weights and smoother decision functions. It is applied to the kernels of all hidden Dense layers (not to the output layer).

L1 regularization and data augmentation were not selected. The baseline showed the classic overfitting pattern (Section 3.3), which both selected techniques address directly. As required, each technique is first tested **separately** and only then **combined**, always with the baseline architecture (512 → 256 → 128), Adam (0.001), batch size 128 and 25 epochs.

---

## 5. Detailed Explanation of Each Experiment and Its Results

| Experiment | Applied techniques |
|---|---|
| 1 | Baseline (no regularization) |
| 2 | Dropout only |
| 3 | L2 only |
| 4 | Dropout + L2 |

**Note on the loss values.** Keras includes the L2 penalty in the loss it reports (for both training and validation). Loss values of models with L2 (Experiments 3 and 4) therefore contain an extra penalty term and are not strictly comparable with the pure cross-entropy of the baseline and Dropout-only models. Accuracy is the cleaner metric for comparing across experiments. Training metrics of models with Dropout are measured while Dropout is active, which also lowers the reported training accuracy.

### Experiment 1 – Baseline

Configuration and results: Section 3 (training 94.58 %, validation 83.45 %, gap 11.13 pp). This is the reference for all comparisons below.

### Experiment 2 – Dropout only

Dropout 0.3 after each of the three hidden layers; no L2.

| Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---:|---:|---:|---:|
| 0.4119 | 0.4302 | 85.23 % | 85.45 % |

- **Learning curves:** training and validation curves stay close together during the whole run. Validation loss is below training loss for most epochs and the two curves meet around epoch 20 (final 0.4302 vs 0.4119). Validation accuracy is at or above training accuracy and both are still rising slightly at epoch 25.
- **Versus baseline:** validation accuracy **+2.00 pp** (83.45 % → 85.45 %), validation loss **−0.4217** (0.8519 → 0.4302), accuracy gap from +11.13 pp to −0.22 pp.
- **Effect:** Dropout almost removes the generalization gap. Training accuracy is lower than the baseline's because units are dropped during training and the network cannot memorize the training set as easily.

![Dropout learning curves](images/dropout_learning_curves.png)

### Experiment 3 – L2 regularization only

L2 coefficient 1e-4 on every hidden Dense kernel; no Dropout.

| Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---:|---:|---:|---:|
| 0.3760 | 0.6259 | 90.74 % | 85.09 % |

- **Learning curves:** validation loss flattens at ≈0.59–0.63 after epoch ≈5 and does not rise like the baseline's, while training loss keeps decreasing to 0.3760. Training accuracy keeps rising (90.74 %); validation accuracy plateaus around 84–85 % and ends at 85.09 %.
- **Versus baseline:** validation accuracy **+1.64 pp**, validation loss **−0.2260** (the loss includes the L2 penalty, see the note above), gap reduced from 11.13 pp to 5.65 pp.
- **Effect:** L2 stops the divergence of the validation loss and roughly halves the gap, but a clear gap remains. It is less effective than Dropout at closing the gap in this run.

![L2 learning curves](images/l2_learning_curves.png)

### Experiment 4 – Dropout + L2

Dropout 0.3 after each hidden layer and L2 1e-4 on every hidden kernel.

| Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---:|---:|---:|---:|
| 0.6661 | 0.6073 | 83.33 % | 85.14 % |

- **Learning curves:** smooth curves with validation above training for the whole run. Training accuracy is still rising slowly at epoch 25 (83.33 %). The printed history shows the best validation epoch at epoch 20 (validation loss 0.5967, validation accuracy 85.68 %); the table reports the last epoch (epoch 25), like all experiments without early stopping.
- **Versus baseline:** validation accuracy **+1.69 pp**, validation loss **−0.2446** (0.8519 → 0.6073, includes the L2 penalty), gap from +11.13 pp to −1.81 pp (validation above training).
- **Effect:** the strongest regularization of the four experiments. The training accuracy is the lowest of all (83.33 %), i.e. combining both techniques limits the capacity to fit the training data more than either technique alone.

![Dropout + L2 learning curves](images/dropout_l2_learning_curves.png)

---

## 6. Comparison Between Individual Techniques and Their Combination

| Model | Validation Accuracy | Validation Loss | Train − Val accuracy gap |
|---|---:|---:|---:|
| Baseline | 83.45 % | 0.8519 | +11.13 pp |
| Dropout only | **85.45 %** | **0.4302** | −0.22 pp |
| L2 only | 85.09 % | 0.6259 | +5.65 pp |
| Dropout + L2 | 85.14 % | 0.6073 | −1.81 pp |

**Does combining the techniques improve the results?**

- Compared with the **baseline**, every technique and the combination improve validation accuracy (+1.64 to +2.00 pp) and strongly reduce the gap.
- Compared with the **individual techniques**, the combination is only marginally better than L2 alone in accuracy (85.14 % vs 85.09 %, a difference that is negligible) and its validation loss is slightly lower (0.6073 vs 0.6259). It is **below Dropout alone** in validation accuracy (−0.31 pp) and in validation loss (0.6073 vs 0.4302; part of this difference is the L2 penalty included in the loss).
- So, with these settings (Dropout 0.3, L2 1e-4, 25 epochs, learning rate 0.001), **combining the two techniques did not beat the best single technique (Dropout)**. A likely explanation is that Dropout alone already controls most of the overfitting of this network, so the additional L2 penalty mainly lowers training performance (83.33 %, still rising at epoch 25) without improving generalization. This is an interpretation, not something the experiments isolate.
- The differences between 85.09 %, 85.14 % and 85.45 % are a few tenths of a percentage point from a single run each; they should not be over-interpreted. The clear conclusions are that Dropout is the most effective single technique here and that the combination does not automatically give the best result.
- The combination is still used later (Section 10) because it is the most strongly regularized setup, and together with the tuned hyperparameters it reaches the best validation accuracy of the project (this last point is a combined effect of tuning and regularization, not of the combination alone).

---

## 7. Hyperparameter Tuning – Method and Investigated Parameters

- **Method: Random Search** (`keras_tuner.RandomSearch`), seed 42, **8 trials**. Random Search samples 8 of the 216 configurations of the search space (Section 8); a full Grid Search would need 216 trainings, i.e. 27 times more.
- **Search objective:** `val_accuracy` (maximize). The best trial is the one with the highest validation accuracy.
- **Investigated hyperparameters (4; at least 3 are required):** number of hidden layers, number of neurons per hidden layer, optimizer, learning rate.
- **Fixed during tuning:** Dropout 0.3 after every hidden layer, L2 1e-4 on every hidden kernel, batch size 128, ReLU hidden activation, softmax output, sparse categorical cross-entropy, accuracy metric. The two selected overfitting techniques are therefore part of every trial.
- **Early Stopping in every trial:**

```python
keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)
```

  Each trial trains for at most **20 epochs**.

### How Early Stopping helps and how it affects the final performance

- **Prevents unnecessary training:** a trial stops when validation loss has not improved for 4 consecutive epochs. The baseline curves (Section 3.3) show why this matters: validation loss is lowest around epoch 6 and then rises for the remaining ≈19 epochs, which only wastes computation and makes the model worse.
- **Keeps the best model:** `restore_best_weights=True` returns the weights of the epoch with the lowest validation loss instead of the weights of the last epoch, so a trial's result is not degraded by the extra epochs spent after the optimum.
- **Effect on final performance:** it limits overfitting caused by training too long and saves time across the 8 trials and the final run. A side effect is that the validation set is also used to decide when to stop, so validation numbers are slightly optimistic; this is why the untouched test set is used for the final evaluation. A patience that is too small could stop a run during a noisy plateau; patience 4 (tuning) and 5 (final training) were set by hand and not tuned.
- Note that early stopping monitors **`val_loss`**, while the tuner ranks trials by **`val_accuracy`**; these two criteria can rank configurations differently (see Section 8).

---

## 8. Search Space and Number of Trials

### 8.1 Search space

| Hyperparameter | Values |
|---|---|
| Hidden layers | 2, 3 |
| Neurons per hidden layer (chosen independently for each layer) | 256, 512, 768 |
| Optimizer | Adam, RMSprop |
| Learning rate | 0.001, 0.0005, 0.0001 |

Size of the space: 2 hidden layers → 3² = 9 unit combinations, 3 hidden layers → 3³ = 27, so 36 architectures × 2 optimizers × 3 learning rates = **216 configurations**. **8 trials** were conducted, i.e. about 3.7 % of the space.

### 8.2 Results of all 8 trials (ranked by validation accuracy)

| Rank | Trial | Hidden Layers | Units by Layer | Optimizer | Learning Rate | Validation Loss | Validation Accuracy |
|---:|---:|---:|---|---|---:|---:|---:|
| 1 | 6 | 3 | 768 → 256 → 256 | Adam | 0.0005 | 0.5520 | 85.88 % |
| 2 | 1 | 2 | 512 → 256 | Adam | 0.0010 | 0.5712 | 85.87 % |
| 3 | 3 | 2 | 256 → 512 | RMSprop | 0.0005 | 0.5145 | 85.29 % |
| 4 | 7 | 2 | 768 → 256 | RMSprop | 0.0010 | 0.5901 | 85.12 % |
| 5 | 5 | 2 | 256 → 256 | RMSprop | 0.0005 | 0.5231 | 84.76 % |
| 6 | 2 | 3 | 768 → 256 → 512 | RMSprop | 0.0010 | 0.6127 | 84.35 % |
| 7 | 0 | 3 | 256 → 512 → 256 | Adam | 0.0001 | 0.5994 | 83.61 % |
| 8 | 4 | 2 | 256 → 256 | RMSprop | 0.0001 | 0.6165 | 82.05 % |

Per trial, "Validation Loss" and "Validation Accuracy" are the best values reached during that trial (the lowest `val_loss` and the highest `val_accuracy` over its epochs; they can come from different epochs). All trials include Dropout 0.3 and L2 1e-4, so their (L2-penalized) losses are comparable with each other.

### 8.3 Observations

- **The top two trials are practically tied:** 85.88 % (Trial 6) vs 85.87 % (Trial 1) differ by a single validation image out of 11,280. Trial 1 is the smaller network (2 hidden layers, 545,327 parameters vs 877,615 for Trial 6). The tuner selected Trial 6 because its objective is the highest validation accuracy.
- **Accuracy and loss rank differently:** the lowest validation losses come from Trial 3 (0.5145) and Trial 5 (0.5231), both RMSprop with learning rate 0.0005, while the two highest validation accuracies come from Adam trials (Trials 6 and 1).
- **Learning rate 0.0001 gave the two worst results** (Trial 0: 83.61 %, Trial 4: 82.05 %). A likely reason is slow convergence within the 20-epoch limit; the notebook does not record the number of epochs of each trial, so this is an interpretation.
- Only 8 of 216 configurations were evaluated, each once, so the search shows a good region of the space but not necessarily the global optimum.

---

## 9. Best Hyperparameter Combination and Its Results

**Best combination (Trial 6):**

| Hyperparameter | Value |
|---|---|
| Hidden layers | 3 |
| Units | 768 → 256 → 256 |
| Optimizer | Adam |
| Learning rate | 0.0005 |

| Validation Loss | Validation Accuracy |
|---:|---:|
| **0.5520** | **85.88 %** |

The "Best Hyperparameter Configuration" row of the comparison table (Section 11.1) uses these validation values together with the training values recorded by the tuner at the **last epoch of the trial** (training loss 0.5478, training accuracy 85.71 %). Because the validation values are best-over-epochs values and the training values are last-epoch values, this row is a tuner summary and not a single-epoch measurement. The consistent single-epoch measurement of the best configuration is the "Final Model" row.

---

## 10. Final Model – Architecture, Configuration and Evaluation Metrics

### 10.1 Architecture and configuration

The final model is rebuilt from the best hyperparameters and trained from scratch with both selected overfitting techniques:

| Layer | Output | Parameters |
|---|---|---:|
| Input (28×28×1) + Flatten | 784 | 0 |
| Dense 768, ReLU, L2 1e-4 | 768 | 602,880 |
| Dropout 0.3 | 768 | 0 |
| Dense 256, ReLU, L2 1e-4 | 256 | 196,864 |
| Dropout 0.3 | 256 | 0 |
| Dense 256, ReLU, L2 1e-4 | 256 | 65,792 |
| Dropout 0.3 | 256 | 0 |
| Dense 47, Softmax | 47 | 12,079 |
| **Total** | | **877,615** |

- Optimizer: Adam, learning rate 0.0005; loss: sparse categorical cross-entropy; metric: accuracy; batch size 128.
- Trained for **up to 35 epochs** with:

```python
keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)
```

- The plotted curves end at ≈34 epochs, i.e. early stopping triggered just before the 35-epoch limit; the restored weights are those of the epoch with the lowest validation loss (≈ epoch 29, since the patience is 5). The reported training and validation metrics are taken at that best epoch.

### 10.2 Final training and validation results

| Training Loss | Validation Loss | Training Accuracy | Validation Accuracy |
|---:|---:|---:|---:|
| 0.5198 | 0.5398 | 86.63 % | 86.48 % |

**Learning curves:** training and validation loss decrease together and flatten at ≈0.54–0.56 after epoch ≈15 without any divergence; the training and validation accuracy curves overlap and both reach ≈86–87 %. The training–validation accuracy gap is only 0.15 pp (86.63 % vs 86.48 %).

![Final model learning curves](images/final_model_learning_curves.png)

### 10.3 Test evaluation (held-out test set, 18,800 images)

| Test Loss | Test Accuracy |
|---:|---:|
| 0.5579 | 86.09 % |

Test accuracy (86.09 %) is 0.39 pp below validation accuracy (86.48 %), which is small; the model therefore generalizes to unseen data about as well as it does on the validation data. The test set was not used for any training or tuning decision.

### 10.4 Test predictions

The notebook shows 10 test images taken from the first 1,000 test samples: the first five correctly classified (true → predicted: `a→a`, `B→B`, `V→V`, `q→q`, `t→t`) and the first five misclassified (`2→Z`, `F→f`, `F→f`, `g→G`, `G→Q`). The five errors shown are visually ambiguous pairs (a similarly shaped digit/letter or the same letter in a different case, e.g. a handwritten `F` that looks like `f`), which suggests that many of the remaining errors come from genuinely confusable characters. This is an observation from the ten displayed images, not a full error analysis.

![Correct and incorrect test predictions](images/correct_and_incorrect_test_predictions.png)

### 10.5 Baseline vs final model

| | Baseline | Final model |
|---|---:|---:|
| Training accuracy | 94.58 % | 86.63 % |
| Validation accuracy | 83.45 % | **86.48 %** |
| Training–validation accuracy gap | 11.13 pp | 0.15 pp |
| Validation loss | 0.8519 | 0.5398 |

The comparison plot in the notebook (Section 6) shows the baseline training curve moving away from its validation curve (validation loss rising from epoch ≈6), while the final model's training and validation curves stay together until the end. Validation accuracy improves by **3.03 pp** and the overfitting gap almost disappears. Training accuracy is lower than the baseline's on purpose, because the regularized model no longer memorizes the training set.

![Baseline vs final model curves](images/baseline_vs_final_model_curves.png)

---

## 11. Discussion and Conclusions

### 11.1 Complete comparison table (Part 6)

| Model / Experiment | Training Loss | Validation Loss | Training Accuracy | Validation Accuracy | Train − Val gap |
|---|---:|---:|---:|---:|---:|
| Baseline Model | 0.1336 | 0.8519 | 94.58 % | 83.45 % | +11.13 pp |
| Technique 1 – Dropout | 0.4119 | 0.4302 | 85.23 % | 85.45 % | −0.22 pp |
| Technique 2 – L2 | 0.3760 | 0.6259 | 90.74 % | 85.09 % | +5.65 pp |
| Combined Techniques (Dropout + L2) | 0.6661 | 0.6073 | 83.33 % | 85.14 % | −1.81 pp |
| Best Hyperparameter Configuration (tuner summary, see Section 9) | 0.5478 | 0.5520 | 85.71 % | 85.88 % | −0.17 pp |
| Final Model | 0.5198 | 0.5398 | 86.63 % | 86.48 % | +0.15 pp |

Supplementary experiments (activation function, Section 3.4): tanh 0.1286 / 0.6348 / 94.88 % / 83.48 %; ELU 0.1474 / 0.8716 / 93.92 % / 83.59 %.
Final model on the **test set**: loss 0.5579, accuracy **86.09 %**.

### 11.2 Discussion

- **Baseline:** it overfits substantially (94.58 % training vs 83.45 % validation, validation loss rising from epoch ≈6 to 0.8519). The activation experiment shows that changing ReLU to tanh or ELU does not fix this (validation accuracy 83.45–83.59 % for all three).
- **Single techniques:** Dropout is the most effective single technique (validation accuracy 85.45 %, lowest validation loss 0.4302, gap ≈ 0). L2 improves validation accuracy (85.09 %) and stops the rise of the validation loss, but a gap of 5.65 pp remains.
- **Combination:** Dropout + L2 is the most regularized model (training accuracy 83.33 %) and reaches 85.14 %, which is better than the baseline and L2 alone by a small margin but not better than Dropout alone (Section 6).
- **Hyperparameter tuning:** Random Search over depth, width, optimizer and learning rate, with Dropout and L2 fixed, found configurations between 82.05 % and 85.88 % validation accuracy. The best (3 layers, 768 → 256 → 256, Adam, 0.0005) is about 0.4 pp better than the best fixed-architecture single technique (Dropout, 85.45 %), but this comparison mixes architecture, optimizer, learning rate and regularization changes, so the gain cannot be attributed to a single factor. The two trials with learning rate 0.0001 ranked last within the 20-epoch limit.
- **Early Stopping:** it stops unproductive training, restores the best weights and keeps trials comparable; for the final model it triggered shortly before the 35-epoch limit.
- **Final model:** 86.48 % validation and 86.09 % test accuracy, with a 0.15 pp training–validation gap. The improvement over the baseline is +3.03 pp validation accuracy.
- **Caution when comparing losses:** the baseline's best validation loss (≈0.48 around epoch 6) is actually lower than the final model's (0.5398), because the baseline's reported value is the last epoch (after it started to overfit) and the final model's loss includes the L2 penalty. The improvement is therefore clearest in **accuracy and in training stability** (no divergence between training and validation curves), rather than in the raw loss value.

### 11.3 Limitations

- Each configuration was trained once (seed 42). Differences of a few tenths of a percentage point (e.g. between activation functions, or between Dropout-only and Dropout + L2) are within what a different random initialization could change.
- The validation set was used for early stopping, for ranking the tuning trials and for model selection, so the validation accuracy is slightly optimistic; the test accuracy is the unbiased estimate.
- Only 8 of the 216 configurations were searched; Dropout rate, L2 strength and batch size were fixed and not tuned.
- The train/validation split is random and not stratified.
- The number of epochs actually run in each tuning trial is not recorded in the notebook.

### 11.4 Conclusions

1. The baseline DNN overfits (11.13 pp gap), and early epochs already contain its best validation loss.
2. Dropout and L2 both improve generalization; Dropout is the stronger technique in this study, and combining them does not automatically give the best single result.
3. Random Search with Early Stopping identified a better architecture and optimizer setting (3 hidden layers 768 → 256 → 256, Adam, learning rate 0.0005) at low cost.
4. The final tuned and regularized model raises validation accuracy from 83.45 % to 86.48 %, removes the overfitting gap and achieves **86.09 % accuracy on the held-out test set** (test loss 0.5579).

---

## Reproducibility notes

- Dataset: `tfds.load('emnist/balanced')`; random seed 42 (`tf.random.set_seed`, `np.random.seed`, dataset shuffles and KerasTuner).
- Libraries: TensorFlow 2.22.0 (as printed in the notebook), KerasTuner (installed with `pip install keras-tuner` in the first notebook cell), NumPy, pandas, Matplotlib.
- Re-running the notebook can change the numbers slightly (hardware, library versions and non-deterministic operations), so the values in this README correspond to the outputs saved in the submitted notebook.
