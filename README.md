# DS170-FINAL-PROJECT 

## Project Overview

This project implements a text classification and routing system for customer-support messages.

The system predicts the intent behind a customer's message and uses a manually defined routing policy to determine whether the request should be automated, sent to a department queue, or escalated to a human agent.

## Objectives

- Classify customer messages into their corresponding intents.
- Implement a Multinomial Naive Bayes classifier from scratch.
- Compare the classifier against simpler and alternative baselines.
- Evaluate classification performance using accuracy, precision, recall, and macro-F1.
- Apply a confidence-based decision layer and routing policy.

## Dataset

The project uses a customer support dataset obtained from Kaggle.
The dataset contains customer support messages that are used to train and evaluate the text classification model.

### Dataset Statistics

- Total records: 26,872
- Number of intent classes: 27
- Unique text entries: 23,733
- Duplicate entries: 3,139
- Conflicting labels: 0

### Data Files

- `cleaned_data_for_training.csv` — cleaned customer support messages and their corresponding intent labels.
- `label_mapping.json` — maps numerical class identifiers to their corresponding intent categories.

**Dataset Source:** Kaggle — [Insert exact dataset title and URL]

The dataset was cleaned and prepared for model training and evaluation.


## Methodology

The implementation includes:

1. Text preprocessing and tokenization
2. Grouped train, validation, and test splitting
3. Multinomial Naive Bayes implemented from scratch
4. Alpha hyperparameter tuning
5. Baseline comparisons
6. Preprocessing ablation experiments
7. Confidence calibration and threshold selection
8. Rule-based routing and escalation

## Model Evaluation

The current notebook reports the following test-set results:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority class | 0.0334 | 0.0024 |
| Keyword rules | 0.1996 | 0.2567 |
| Logistic Regression (TF-IDF) | 0.9763 | 0.9757 |
| Multinomial Naive Bayes | 0.9753 | 0.9743 |

The Naive Bayes model uses an alpha value of 0.01.

The routing decision layer uses a confidence threshold of 0.65.

## Repository Contents

- `DS170_FinalProject.ipynb` — Main implementation and evaluation notebook.
- `README.md` — Project overview and documentation.

## How to Run

1. Open the notebook using Google Colab.
2. Upload the required CSV dataset and JSON label-mapping file when prompted.
3. Run the notebook cells in order.
4. Review the model evaluation, baseline comparisons, and routing results.

The notebook currently uses Google Drive for storing generated evaluation outputs.

## Limitations

- Classification performance depends on the quality and coverage of the training data.
- The routing policy uses manually defined rules.
- Confidence scores should not automatically be interpreted as guaranteed probabilities of correctness.
- The model may misclassify ambiguous, unfamiliar, or multi-intent messages.

## Contributors 
Jemina B. Jaictin 
Cahleil Jadyn C. Lumapas

- [Insert your names and GitHub usernames]

