# Email Spam Detection — Team Responsibilities and Tasks

**Course:** Fundamentals of Machine Learning  
**Project:** Email Spam Detection Using Machine Learning  
**Team size:** 5 members

## 1. Team

| Member | Name | Main responsibility |
| :--- | :--- | :--- |
| Chhay | Chhay | Dataset collection, inspection, preprocessing and splitting |
| Seaklang | Seaklang | Feature extraction, cross-validation setup, Naive Bayes and Logistic Regression experiments |
| Sitharath | Sitharath | Linear SVM and Random Forest experiments, model comparison and selection |
| Punleu | Punleu | Final model training, testing and error analysis |
| Sotheara | Sotheara | Streamlit application, technical report and project integration |

> This document proposes a division of responsibilities based on the existing project implementation. The team should confirm the names and assignments before using it as a record of individual contributions.

## 2. Overview

The goal of this project is to build a machine learning system that classifies an email as **Ham (0)** or **Spam (1)** based on its text.

The project uses an existing email dataset, two text representation methods (Bag of Words and TF-IDF), and four machine learning algorithms (Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest). Combining each algorithm with both text representations gives eight baseline experiments. The experiments use the same training data and cross-validation folds so that their results can be compared fairly.

The work is divided into five connected responsibilities. Chhay prepares reliable data. Seaklang and Sitharath develop and compare the eight configurations. Punleu trains the selected configuration on the full training set and evaluates it on the held-out test set. Sotheara connects the saved model to a Streamlit application.

The selected configuration in the existing project is **Linear SVM + TF-IDF**. The final application uses the saved fitted pipeline to classify new email text without retraining the model.

## 3. Individual Responsibilities and Tasks

### Chhay — Dataset Collection, Inspection and Preparation

**Objective:** Provide clean, correctly labelled training and testing datasets that the other members can use without having to repeat data preparation.

#### Task 1.1 — Dataset collection and understanding

- Obtain the existing email classification dataset from its [Hugging Face source](https://huggingface.co/datasets/haoxianc/haldonmez_spam-or-ham-a-dataset-for-email-classification).
- Place the original CSV in `data/Raw/combined_dataset.csv` and keep it unchanged.
- Understand the three columns: `text` contains the email content, `label_num` contains the numerical label, and `label` contains the class name.
- Confirm that Ham is represented by 0 and Spam by 1, and that both label columns agree.
- Record the source and explain what the dataset represents. The project uses an existing dataset rather than collecting new emails.

#### Task 1.2 — Exploratory data analysis (EDA)

**Notebook:** `notebooks/01_dataset_inspection.ipynb`

Inspect the original dataset before making any changes.

- Check the number of rows, columns and data types, and inspect short examples from both classes.
- Count Ham and Spam emails and visualize the class distribution.
- Check missing values, blank email text, invalid labels, repeated rows and repeated email texts.
- Check whether the same text appears with both Ham and Spam labels.
- Inspect text characteristics such as the `subject` prefix, letter case, whitespace, numbers and punctuation. Mask recognizable personal details when displaying examples.


#### Task 1.3 — Data cleaning and preprocessing

**Notebook:** `notebooks/02_preprocessing.ipynb`

Prepare a reliable dataset while preserving useful email content.

- Validate the original columns and class labels before cleaning.
- Handle missing labels, invalid labels and empty email texts if present. Record the number of rows removed for each reason.
- Normalize whitespace by removing unnecessary spaces at the beginning and end of text and replacing repeated whitespace with a single space.
- Preserve the original columns, word order, numbers, punctuation and `subject` token. Do not add stemming, lemmatization or stop-word removal to this cleaning stage.
- Save and reload `data/Processed/cleaned_dataset.csv` to verify that it contains the expected data and that the raw file was not changed.

#### Task 1.4 — Training and testing data split

**Notebook:** `notebooks/03_data_splitting.ipynb`

- Split the cleaned dataset into approximately 80% training data and 20% testing data using stratification and random seed 42.
- Keep the class proportions similar in both sets. Shuffle complete rows so texts remain connected to their correct labels.
- Verify that neither set contains duplicate text and that no email text appears in both sets.
- Check that the combined sets contain exactly the cleaned dataset's rows, with no lost or added records.
- Give Seaklang and Sitharath the training set for model development. Reserve the testing set for Punleu's final evaluation.

#### Deliverables

| Deliverable | Purpose |
| :--- | :--- |
| `notebooks/01_dataset_inspection.ipynb` | Dataset understanding, quality checks and EDA findings |
| `notebooks/02_preprocessing.ipynb` | Cleaning procedure and validation |
| `notebooks/03_data_splitting.ipynb` | Reproducible stratified split and overlap checks |
| `data/Raw/combined_dataset.csv` | Original dataset (local file) |
| `data/Processed/cleaned_dataset.csv` | Cleaned dataset (local file) |
| `data/Processed/train.csv` | Training data for Seaklang, Sitharath and Punleu (local file) |
| `data/Processed/test.csv` | Held-out test data for Punleu (local file) |

---

### Seaklang — Feature Extraction, Experiment Setup, Naive Bayes and Logistic Regression

**Objective:** Build a consistent experiment framework and evaluate the first four model configurations using the training data prepared by Chhay.

**Main notebook:** `notebooks/04_model_training_experiments.ipynb` (shared with Sitharath)

#### Task 2.1 — Text feature extraction

Convert email text into numerical features using two approaches:

- **Bag of Words (BoW):** Use `CountVectorizer` to represent an email using word counts.
- **TF-IDF:** Use `TfidfVectorizer` to represent words using weights based on their frequency in the email and across the training documents.
- Use the project's unigram settings (single-word features), without stop-word removal or a fixed vocabulary limit.
- Place each vectorizer inside a scikit-learn `Pipeline` together with its classifier. Fit the vectorizer only on the fitting portion of each cross-validation fold.

#### Task 2.2 — Shared cross-validation and evaluation setup

Prepare the common experiment setup in the training experiments notebook.

- Load and validate `data/Processed/train.csv`. Do not use `test.csv` in the experiments.
- Use stratified 5-fold cross-validation with shuffling and the shared random seed from `config.py`.
- Create the fold indices once and reuse them in all eight experiments. Each round fits on four folds and validates on the remaining fold.
- Set up the common evaluation metrics: accuracy, Spam precision, Spam recall, Spam F1, Macro-F1 and pipeline fitting time.
- Calculate the mean and standard deviation across the five folds. Record actual solver iterations where the classifier supports them.
- Treat Macro-F1 as the primary comparison metric and also examine Spam precision and recall.
- Share the setup with Sitharath so both members use the same folds, metrics and feature extraction settings.

#### Task 2.3 — Naive Bayes experiments

| Experiment | Model | Text representation |
| :--- | :--- | :--- |
| 1 | Multinomial Naive Bayes | BoW |
| 2 | Multinomial Naive Bayes | TF-IDF |

- Build and evaluate both pipelines using the shared five folds.
- Record the results independently for each configuration.
- Explain how Naive Bayes uses word features to classify email text and compare its performance with BoW and TF-IDF.

#### Task 2.4 — Logistic Regression experiments

| Experiment | Model | Text representation |
| :--- | :--- | :--- |
| 3 | Logistic Regression | BoW |
| 4 | Logistic Regression | TF-IDF |

- Build and evaluate both Logistic Regression pipelines using the same five folds.
- Record the model settings, fold metrics, fitting time and actual solver iterations where available.
- Compare the results with the Naive Bayes configurations, including precision and recall trade-offs.
- Check for errors or convergence warnings. Report failures rather than treating incomplete runs as valid results.
- Hand over the four configurations and their results to Sitharath for the combined model comparison.

#### Deliverables

| Deliverable | Purpose |
| :--- | :--- |
| Notebook 04 | Shared feature extraction, folds and evaluation setup |
| Notebook 04 | Experiments 1–4: Naive Bayes and Logistic Regression |
| `config.py` (shared with the team) | Common random seed for repeatable experiments |
| Experiment 1–4 fold metrics, timings and available iteration counts | Inputs to the combined results exported by Sitharath |
| Short comparison of the four configurations | Findings for model selection and the technical report |

---

### Sitharath — Linear SVM, Random Forest and Final Model Selection

**Objective:** Evaluate the remaining four baseline configurations, compare all eight experiments and select the most suitable model for final training.

**Main notebook:** `notebooks/04_model_training_experiments.ipynb` (shared with Seaklang)

#### Task 3.1 — Linear SVM experiments

| Experiment | Model | Text representation |
| :--- | :--- | :--- |
| 5 | Linear SVM (`LinearSVC`) | BoW |
| 6 | Linear SVM (`LinearSVC`) | TF-IDF |

- Reuse the feature extraction settings and cross-validation folds prepared by Seaklang.
- Build both Linear SVM pipelines and evaluate them only on the training data.
- Record the five-fold results, fit time and actual solver iterations.
- Explain how Linear SVM learns a boundary that separates Ham from Spam and compare the two representations.

#### Task 3.2 — Random Forest experiments

| Experiment | Model | Text representation |
| :--- | :--- | :--- |
| 7 | Random Forest | BoW |
| 8 | Random Forest | TF-IDF |

- Build both Random Forest pipelines using the same experiment framework.
- Evaluate them using identical folds and metrics to the other models.
- Compare their classification performance and fitting time with Linear SVM and the earlier configurations.
- Record unavailable solver iteration counts as N/A, not zero.

#### Task 3.3 — Compare all eight experiments

- Check that all eight experiments have results from the same five folds.
- Create a comparison table containing accuracy, Spam precision, Spam recall, Spam F1, Macro-F1 and average fitting time.
- Preserve fold-level results, standard deviations and iteration statistics where available.
- Identify the highest Macro-F1 and explain the trade-offs in the other metrics. A model with the highest recall does not necessarily have the highest precision.
- Export the comparison, individual fold results, fold assignments and iteration statistics to `results/`.

#### Task 3.4 — Select the final model

- Rank the configurations using mean CV Macro-F1 as the primary metric.
- Send the exact selected pipeline configuration and its CV results to Punleu. Check that the notebook settings and saved results agree before any new training run.
- Do not use final test results to choose the model or change its settings.

#### Deliverables

| Deliverable | Purpose |
| :--- | :--- |
| Notebook 04 | Experiments 5–8: Linear SVM and Random Forest |
| Notebook 04 | Combined comparison and results export |
| `results/cv_baseline_summary.csv` | Mean performance of all eight configurations |
| `results/cv_baseline_folds.csv` | Metrics for individual cross-validation folds |
| `results/cv_fold_assignments.csv` | Shared fold assignments for reproducibility |
| `results/cv_actual_iterations.csv` | Recorded solver iterations |
| `results/cv_average_iterations.csv` | Average iteration statistics |
| Selected model configuration and explanation | Handover to Punleu for final training |

---

### Punleu — Final Model Training, Testing and Error Analysis

**Objective:** Train the selected pipeline on all training emails, save it for future predictions and evaluate its performance on unseen test emails.

#### Task 4.1 — Final model configuration and training

**Notebook:** `notebooks/05_final_model_training.ipynb`

- Load and validate the training emails from Chhay.
- Use the Linear SVM + TF-IDF configuration selected by Sitharath. Confirm its parameters against the experiment evidence.
- Fit a fresh pipeline using the entire training set. The vectorizer learns its vocabulary and TF-IDF weights from training emails only.
- Record training time, vocabulary size, actual solver iterations and the model's settings.


#### Task 4.2 — Save and verify the final model

- Save the fitted TF-IDF vectorizer and Linear SVM using joblib.
- Save the training metadata in `models/spam_pipeline_metadata.json`, including the label mapping, parameters, training data fingerprint, class counts, library versions and training statistics.
- Verify the saved pipeline and provide both files to Sotheara so the application can classify new emails using the same feature extraction process.

#### Task 4.3 — Final testing and evaluation

**Notebook:** `notebooks/06_final_model_testing.ipynb`

- Load the saved pipeline and the held-out test emails.
- Validate the dataset without changing test text or labels. Generate predictions and SVM decision scores without retraining the pipeline.
- Calculate accuracy, Ham and Spam precision, recall and F1, Macro-F1 and weighted-F1.
- Create the confusion matrix and record true negatives, false positives, false negatives and true positives.
- Calculate additional error metrics, ROC-AUC and Average Precision. Generate ROC and precision–recall curves using decision scores, not probability estimates.
- Record batch prediction time, model size and other available inference statistics.
- Save the evaluation tables, metrics and figures for the technical report.


#### Deliverables

| Deliverable | Purpose |
| :--- | :--- |
| `notebooks/05_final_model_training.ipynb` | Training and saving the selected pipeline |
| `models/spam_pipeline.joblib` | Fitted pipeline for testing and the application |
| `models/spam_pipeline_metadata.json` | Training details and model configuration |
| `notebooks/06_final_model_testing.ipynb` | Final evaluation and error analysis |
| `results/final_test_metrics.json` | Recorded evaluation metrics and timing |
| `results/final_classification_report.csv` | Per-class and aggregate classification metrics |
| `results/final_confusion_matrix.png` | Confusion matrix visualization |
| `results/final_roc_curve.png` | ROC curve |
| `results/final_pr_curve.png` | Precision–recall curve |
| `results/test_misclassifications.csv` | Misclassified emails for local error analysis |
| `results/final_cv_vs_test_comparison.csv` | Cross-validation and final test comparison |

---

### Sotheara — Streamlit Application, Technical Report and Project Integration

**Objective:** Make the trained model usable through a simple application and bring all members' work together into a clear, reproducible final project.

#### Task 5.1 — Build the Streamlit application

**Main file:** `app.py`

- Load Punleu's saved pipeline with joblib and cache it so the model is not loaded again unnecessarily.
- Verify that the pipeline contains a fitted TF-IDF vectorizer and Linear SVM with the correct class labels.
- Display available model information from the metadata file, such as training samples and learned features.
- Handle empty input, missing model files and incompatible model versions with clear messages. Clear stale predictions when the input is changed.
- Keep inference offline and avoid storing submitted email text permanently or sending it to external services.


#### Task 5.2 — Technical report preparation

**Notebook:** `notebooks/07_technical_report.ipynb`

Combine the work and findings from all five members into one technical report using Markdown cells.

- Introduce the problem, objectives, dataset and label mapping.
- Explain dataset inspection, cleaning, splitting, text representation and the four machine learning algorithms in simple English.
- Describe the experimental design and compare the actual eight baseline results.
- Explain the selection of Linear SVM + TF-IDF, the final training procedure and the final testing results.
- Include the confusion matrix, ROC curve and precision–recall curve using relative paths to the existing figures in `results/`.
- Discuss errors, limitations, the Streamlit application, future improvements and conclusions.
- Verify numerical values against the saved artifacts and notebook code. Clearly identify any differences in recorded configurations rather than silently choosing one value.
- Use tables and simple diagrams where helpful. Do not invent experiments or report suggested future improvements as completed work.


#### Deliverables

| Deliverable | Purpose |
| :--- | :--- |
| `app.py` | Streamlit email classification application |
| `notebooks/07_technical_report.ipynb` | Complete technical report |
| `README.md` | Project overview and usage instructions |
| Final repository and application demonstration | Integrated project for review and submission |

## 4. Shared Responsibilities for All Members and Workflow

### 4.1 Shared responsibilities and collaboration

Although each member has a main responsibility, the project works as one connected system. Each member must provide usable outputs to the next member and explain any changes that may affect the rest of the project.

| Handover | How members work together |
| :--- | :--- |
| Chhay → Seaklang and Sitharath | Provide validated `train.csv`, class labels and preprocessing decisions for the experiments. |
| Seaklang and Sitharath ↔ Each other | Share one cross-validation setup, use the same folds and metrics, and combine all eight experiment results. |
| Chhay → Punleu | Provide the full training partition and untouched testing partition. |
| Sitharath → Punleu | Provide the selected pipeline configuration and cross-validation comparison. |
| Punleu → Sotheara | Provide the saved model, metadata, evaluation results and figures. |
| All members → Sotheara | Review the technical report and explain their own methods, findings and limitations. |

All members are responsible for the following:

- **Consistency:** Use the agreed label mapping, dataset split, file paths, shared random seed and experiment settings.
- **Data leakage prevention:** Never fit vectorizers, select models or tune settings using the held-out test dataset. Seaklang and Sitharath must fit their pipelines inside the training-only cross-validation folds.
- **Code and result quality:** Verify outputs, record errors and avoid changing another member's files without communication.
- **Git collaboration:** Work on separate branches and submit pull requests for review. Seaklang and Sitharath should coordinate changes to Notebook 04, integrate the common setup first and avoid overwriting each other's experiment outputs.
- **Privacy and sharing:** Keep raw and processed datasets out of GitHub, and review any saved email text before public sharing. Do not publish personal information or files without the required permissions.
- **Documentation:** Explain actual implementation choices and support every reported result with a project artifact. Do not invent metrics or claim unfinished features as completed.
- **Presentation:** Understand the entire pipeline, explain individual work clearly and help review the final demonstration.

### 4.2 Overall project workflow

The project begins with an existing labelled email dataset. After inspection and cleaning, the data is divided into training and testing sets. The training set is used for eight baseline configurations under the same five-fold cross-validation setup. The best configuration is selected using mean Macro-F1 and trained on all training data. The saved pipeline is then evaluated on the separate test set and used by the Streamlit application. Finally, the report combines evidence from all stages.

```mermaid
flowchart TD
    A[Raw Email Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Stratified Data Splitting]
    D --> E[Training Set - 80%]
    D --> F[Testing Set - 20%]

    E --> G[5-Fold Cross-Validation]
    G --> H[Bag of Words]
    G --> I[TF-IDF]

    H --> J[Machine Learning Models]
    I --> J

    J --> K[Multinomial Naive Bayes]
    J --> L[Logistic Regression]
    J --> M[Linear SVM]
    J --> N[Random Forest]

    K --> O[Compare All 8 Configurations]
    L --> O
    M --> O
    N --> O

    O --> P[Select Best Model: Linear SVM + TF-IDF]
    P --> Q[Final Model Training]
    E --> Q

    Q --> R[Saved Model Pipeline]
    R --> S[Final Model Evaluation]
    F --> S
    S --> T[Evaluation Results and Error Analysis]

    R --> U[Streamlit Application]
    V[New Email Input] --> U
    U --> W[Spam or Ham Prediction]
```

The held-out test set is connected only to final testing. The application loads the saved model directly and does not need the training or test dataset to predict a new email.

**Application prediction workflow**

```mermaid
flowchart LR
    A[New email text] --> B[Saved TF-IDF vectorizer]
    B --> C[Saved Linear SVM]
    C --> D[Spam or Ham]
    C --> E[SVM decision score]
    D --> F[Streamlit result]
    E --> F
```

