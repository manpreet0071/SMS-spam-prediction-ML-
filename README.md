# SMS Spam Prediction

A simple SMS spam classifier using machine learning and a Streamlit web app.

## Project Overview

This project cleans and preprocesses SMS text data, builds classification models, and exposes a prediction interface through Streamlit.

## Files

- `main.ipynb` - Exploratory data analysis, preprocessing, feature extraction, model training, and evaluation.
- `app.py` - Streamlit application for classifying new SMS messages as spam or not spam.
- `spam.csv` - Dataset containing labeled SMS messages.
- `vectorizer.pkl` - Saved TF-IDF vectorizer used for transforming input text.
- `model.pkl` - Saved trained classification model.

## Setup

1. Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

If `requirements.txt` does not exist, install these packages:

```powershell
pip install pandas numpy scikit-learn nltk streamlit matplotlib seaborn wordcloud
```

3. Download NLTK resources if needed:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## Running the Streamlit App

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Notes

- `app.py` loads the pre-trained model and vectorizer from `model.pkl` and `vectorizer.pkl`.
- If you retrain the model, save the new artifacts with the same file names.

## Improvements

- Add model evaluation metrics and confusion matrix visualization.
- Experiment with text preprocessing and different classifier algorithms.
- Add tests and package version pinning.
