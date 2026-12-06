Multi-Class Helpdesk Intent Classification and Confidence-Gated Ticket Routing Using Multinomial Naive Bayes

Jemina B. Jaictin and Cahleil Jadyn C. Lumapas

1. Project Overview
This project classifies customer-support messages into one of 27 intents and decides where each ticket should be sent. A Multinomial Naive Bayes classifier, implemented from scratch, predicts the intent of a message together with a confidence score. A rule-based routing policy then directs the ticket to automated resolution or a department queue, or escalates it to a human agent.

2. Objectives
The project has five objectives. The first is to classify customer messages into 27 support intents. The second is to implement Multinomial Naive Bayes without a machine learning library. The third is to compare the classifier against a majority-class baseline, a keyword-rule baseline, and logistic regression. The fourth is to evaluate performance using accuracy, per-class precision and recall, and macro-F1. The fifth is to route tickets through a confidence threshold and a hand-written policy that escalates sensitive or uncertain requests.

3. Dataset
The data comes from the Customer Support Intent Classification Dataset by Akshat Sharma, published on Kaggle under the CDLA-Sharing 1.0 license. The working file contains 26,872 rows across 27 intent classes, with 950 to 1,000 rows per class. Of these rows, 23,733 are unique texts and 3,139 repeat a text that appears elsewhere in the file. No repeated text has conflicting labels. The repeated rows are kept. Because the grouped split places every copy of a text in the same partition, the repeats cannot leak between training and testing.


The project uses two data files. The file cleaned_data_for_training.csv holds one message per row, with a cleaned_text column and an integer label from 0 to 26. The file label_mapping.json maps each label to an intent name; for example, label 0 corresponds to cancel_order. The CSV is a cleaned version of the original dataset: its text is lowercased, and some specific details are replaced by the token unk_placeholder.

4. Methodology
Each message is first preprocessed. The text is lowercased, characters other than letters, digits, and underscores are replaced with spaces, the text is split on whitespace, and stopwords are removed. Negation words ("not," "no," and "nor") are deliberately kept so that they reach the classifier.

The data is then divided into training, validation, and test sets using a grouped split. Rows are grouped by their normalized text (lowercased, with unk_placeholder removed and whitespace collapsed), so copies of the same text never appear on both sides of a split.

The core model is Multinomial Naive Bayes. Class priors and smoothed word likelihoods are estimated from training counts. Prediction sums log-probabilities rather than multiplying probabilities, which avoids numerical underflow. The vocabulary is built from the training data only. The smoothing parameter α is tuned on the validation set.

The classifier is compared against three baselines: a majority-class predictor, a set of hand-written keyword rules, and scikit-learn logistic regression on TF-IDF features. Ablation experiments test preprocessing variants, with and without stopword removal and with and without the unk_placeholder token. A random-split comparison estimates how much near-duplicate leakage would inflate the results.

For routing, the classifier's posterior scores are softmax-normalized to produce a confidence value. The calibration of this value is checked by comparing average confidence with actual accuracy within confidence bins. A routing threshold is then selected on the validation set. The routing rules fire in priority order. A message predicted as a sensitive intent (complaint, contact_human_agent, delete_account, or payment_issue) is escalated to a human agent. Otherwise, a message whose confidence falls below the threshold is also escalated. All remaining messages follow the destination assigned to their intent in the policy table.

5. Results
Table 1 reports the test-set results from the current notebook.

Table 1. Test-set performance of the classifier and baselines

Model | Accuracy | Macro-F1
Majority class | 0.0334 | 0.0024
Keyword rules | 0.1996 | 0.2567
Logistic regression (TF-IDF) | 0.9763 | 0.9757
Multinomial Naive Bayes (ours) | 0.9753 | 0.9743

The final model uses α = 0.01, and the routing layer uses a confidence threshold of 0.65. Multinomial Naive Bayes performs within 0.002 macro-F1 of logistic regression and far above both simple baselines. These figures come from a single grouped split. Because the grouping merges only exact duplicates, reworded paraphrases of the same request may still appear in both the training and test data. 

6. Implementation and Reproducibility

The full pipeline, from data loading to routing evaluation, is contained in the notebook DS170_FinalProject.ipynb, which is designed to run in Google Colab. The notebook mounts Google Drive to store generated outputs, such as metrics, the confusion matrix, and the ablation and threshold tables. It prompts the user to upload the CSV and JSON data files, and its cells are run in order. A fixed random seed makes the splits and results repeatable. The notebook relies on pandas, NumPy, scikit-learn, and Matplotlib, all of which are preinstalled in Colab. To run it outside Colab, the Drive-mount and file-upload cells can be replaced with local file paths.

7. Limitations

The dataset is clean, English-only, and nearly balanced. Real support tickets are longer, imbalanced, and often contain several requests, so performance may not transfer to production data. The model assigns exactly one intent per message, which means multi-intent, ambiguous, and negated messages can be misclassified, sometimes with high confidence. The confidence scores are not calibrated probabilities; Naive Bayes tends to be overconfident, so a high score does not guarantee a correct prediction. Finally, the routing policy is hand-written and has not been validated with a support team.
