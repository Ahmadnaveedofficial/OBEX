"""Long page texts (Markdown), kept apart from layout code."""

# Keep the text unindented so Markdown renders correctly.

# Overview page texts
CATEGORIES_MD = """
- **Glioma:** a tumor that starts in glial cells, the cells that support and protect nerve cells. It grows within the brain or spinal cord tissue.
- **Meningioma:** a tumor that grows from the meninges, the protective layers around the brain and spinal cord. It is often slow growing, and was the hardest class for this model.
- **Pituitary Tumor:** a growth in the pituitary gland, a small gland at the base of the brain that helps control hormones.
- **No Tumor:** scans labeled in the dataset as showing no tumor. It does not rule out other conditions.
"""


HOW_IT_WORKS_MD = """
1. **Upload:** choose a brain MRI image in JPG, PNG, BMP or WEBP format.
2. **Preprocess:** the image is converted to RGB and resized to 224 × 224, the same way as during training.
3. **Classify:** EfficientNetB0 gives each of the four categories a score, and the highest score becomes the result.
4. **Inspect:** a Grad-CAM heatmap shows which areas influenced that score. It is not a tumor outline.
5. **Review:** every analysis is saved, so you can reopen it later or export it as CSV, JSON or ZIP.
"""


# About page texts
STORY_MD = """
#### Why we built it
An accuracy number says how often a model is right, but not where it fails or what it relied on. We wanted
to build the whole path ourselves: check the data, train the models, test them once on unseen images, and
then put the result in front of a user together with its weak points.

#### What happens to an image
You upload a scan. It is converted to RGB and resized to 224 × 224, the same way as during training. The
network returns one score for each of four categories. Grad-CAM then traces the winning score back to the
last convolutional layer and paints the areas that pushed it up.

#### What it is not
It cannot say that a person has or does not have a tumor. It only knows four labels, so even an unrelated
picture will be forced into one of them.
"""


FACTS_MD = """
**Field:** Medical image classification

**Model:** EfficientNetB0

**Built with:** Python, TensorFlow, Keras, scikit-learn, Streamlit, Plotly

**Training:** Kaggle GPU

**Purpose:** University project
"""


JOURNEY_MD = """
#### The journey, step by step
1. **Audit:** every file was opened to find unreadable images and exact copies.
2. **Split:** unique images were divided into training, validation and test sets.
3. **Baseline:** a small CNN set the score to beat.
4. **Transfer learning:** EfficientNetB0 was trained and then fine-tuned.
5. **Evaluation:** the chosen model was measured on the test set.
6. **Application:** the model, Grad-CAM and history were put into this dashboard.
"""


DATA_MD = """
#### Cleaning came first
The folders held 10,417 readable images, but 2,947 of them were exact copies of other files. If a copy
lands in training and its twin in testing, the score looks better than it is. We compared file hashes and
kept one of each, which left **7,470 images**.

The split keeps the class mix similar in all three parts: training teaches the model, validation guides
our choices, and the test set is used for the final score.

[Dataset on Kaggle](https://www.kaggle.com/datasets/ahmadnaveedofficial/obex-seeing-beyond-the-scan)
"""


SPLIT_TABLE_MD = """
#### How each class was split
| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Glioma | 1,630 | 349 | 349 | 2,328 |
| Meningioma | 1,145 | 245 | 245 | 1,635 |
| Pituitary Tumor | 1,242 | 267 | 267 | 1,776 |
| No Tumor | 1,211 | 260 | 260 | 1,731 |

Glioma has the most images and Meningioma the fewest. This gap is moderate, and it may be one reason
Meningioma is harder, although we have not tested that.
"""


TRAINING_INTRO_MD = """
#### Two models, one comparison
We first built a small three-block CNN to have a reference point. Its validation results jumped around a lot
and peaked at 71.19%. EfficientNetB0 starts with visual features learned on ImageNet. We trained a new
classification layer first, then fine-tuned the last layers with a much smaller learning rate, reaching 88.22%.
"""


TRAINING_DETAILS_MD = """
#### Inside the two models
**Baseline CNN:** three blocks of convolution, batch normalization, ReLU and max pooling with 32, 64 and
128 filters, followed by global average pooling, dropout of 0.35 and a four-way softmax layer.

**EfficientNetB0:** a pretrained backbone, followed by global average pooling, dropout of 0.3 and a
four-way softmax layer. It has 4,054,695 parameters in total.

#### Training settings
| Setting | Value |
|---|---|
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001, then 0.00001 for fine-tuning |
| Fine-tuned part | Last 30 backbone layers, batch normalization kept frozen |
| Loss | Sparse categorical cross-entropy |
| Early stopping | After 5 epochs without lower validation loss |
| Learning rate reduction | After 2 such epochs |
| Random seed | 42 |

#### Why these choices
Pretrained features help when there are only a few thousand images. A small learning rate during
fine-tuning changes those features gently instead of overwriting them. Early stopping ends training
once the model stops improving on images it is not learning from.
"""


RESULTS_MD = """
#### 87.60% overall, but not equally
No Tumor and Glioma are handled well. Meningioma is the hard one: of 245 test images, only 160 were
correct. 47 were called Pituitary Tumor and 32 Glioma.

This also explains why Pituitary Tumor has very high recall (98.9%) but lower precision (80.2%): it
collects many of the Meningioma mistakes.

The next things worth trying are class weights, deeper fine-tuning and a close look at the misread
Meningioma scans.
"""


REPORT_MD = """
#### Full test report
| Class | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| Glioma | 0.895 | 0.905 | 0.900 | 349 |
| Meningioma | 0.851 | 0.653 | 0.739 | 245 |
| Pituitary Tumor | 0.802 | 0.989 | 0.886 | 267 |
| No Tumor | 0.964 | 0.931 | 0.947 | 260 |
| Macro average | 0.878 | 0.870 | 0.868 | 1,121 |

#### How to read these numbers
- **Precision:** when the model names a class, how often it is right.
- **Recall:** of all real images in a class, how many it finds.
- **F1:** one score that balances precision and recall.
- **Macro average:** every class counts equally, whatever its size.

Across all classes, 139 of 1,121 test images were misclassified. 9 tumor images were called No Tumor,
which would be the most serious kind of mistake in a medical setting.
"""


LIMITS_MD = """
#### Read these before trusting a result
- The model has not been clinically validated and must not guide diagnosis or treatment.
- We could not confirm that one patient's images stay within a single split.
- Near-identical images were not fully checked, so the test score may be optimistic.
- It has not been tested on other hospitals or scanners.
- A high score is not a probability of being correct.
- A Grad-CAM heatmap is a rough guide, not a tumor outline.

#### What would make it stronger
- Data grouped by patient, from a documented source.
- Testing on scans from a different hospital.
- Better handling of Meningioma, for example with class weights.
- Calibrated scores and a way to reject images that are not brain MRI.
- Review of the heatmaps by a radiologist.
"""
