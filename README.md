# Email Spam Detection

## Objective

Build a model that classifies email text as spam or not spam. The source data is `data/Raw/combined_dataset.csv`, which contains the email text and its label.


In notebooks or scripts, import `config` before splitting data or training. Use `RANDOM_SEED` as the `random_state` value in scikit-learn so results can be repeated.

## Run the Streamlit application

Activate your project Python environment (Python 3.11 is used for the saved model), then install dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

Make sure `models/spam_pipeline.joblib` exists. If it is missing, run `notebooks/05_final_model_training.ipynb` to create the fitted pipeline and `models/spam_pipeline_metadata.json`. The app reads the complete saved pipeline; it does not train a model.

Use an environment compatible with the model's metadata. The current artifact was saved with scikit-learn 1.6.1, NumPy 2.4.6, SciPy 1.17.1, and joblib 1.5.3. The scikit-learn version is pinned in requirements to match this artifact.

Start the app from the project root:

```bash
streamlit run app.py
```

Paste an email and click **Analyze Email**. Counters update when you leave the input field or press Ctrl+Enter. Changing the input clears the previous result when the edit is committed. **Clear** resets the input and result. The SVM score is a decision score, not a probability; the default boundary is zero.

Prediction timing covers both model prediction and decision-score generation. Submitted emails are held only in the active session; the app does not write them to disk or send them to external services. All inference works offline after installation. This is an educational demonstration and does not guarantee email safety.
