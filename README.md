# AI Resume Analyzer & Career Navigator

A Streamlit application that analyzes uploaded PDF resumes using a saved text-classification model, extracts skills from a configurable list, estimates keyword overlap with a supplied job description, and compares extracted skills with career requirements stored in Neo4j.

> **Important:** This is an educational prototype. Its predicted category, confidence, and keyword-coverage percentage are automated estimates—not hiring decisions, a validated ATS score, or a guarantee of job suitability. Review results manually and do not upload resumes without the owner's permission.

## Features

- **PDF text extraction:** Uses pdfplumber to extract text from uploaded PDF files. Scanned image-only PDFs may not yield readable text.
- **Resume category prediction:** Cleans extracted text, transforms it with a saved TF-IDF vectorizer, and predicts a category with a saved Multinomial Naive Bayes classifier.
- **Skill extraction:** Matches resume text against entries in `skills.csv`.
- **Job-description comparison:** Computes a simple keyword-overlap percentage and lists matched and missing terms. This is not a commercial ATS score and does not assess context or skill proficiency.
- **Career navigation:** Queries a Neo4j graph of `Career` and `Skill` nodes to report matching and missing required skills.
- **Visual summaries:** Uses Plotly for interactive charts in Streamlit.

## Technology

- Python
- Streamlit
- pandas and NumPy
- scikit-learn (TF-IDF and Multinomial Naive Bayes)
- joblib (saved model artifacts)
- pdfplumber (PDF text extraction)
- Neo4j Python driver
- NetworkX and Plotly

## Repository structure

```text
.
├── app.py                    # Streamlit user interface and analysis workflow
├── career_navigator.py       # Neo4j career/skill graph queries
├── train_model.py            # TF-IDF + MultinomialNB training script
├── dataset.csv               # Resume text/category training data
├── skills.csv                # Skill vocabulary used for extraction
├── model/
│   ├── resume_classifier.pkl # Saved classifier
│   └── tfidf.pkl              # Saved TF-IDF vectorizer
├── requirements.txt
└── test_streamlit.py          # Basic Streamlit rendering smoke app
```

## Run locally

Use Python 3.10+ (or a version compatible with the pinned/installed dependencies).

### 1. Clone and create an environment

```bash
git clone https://github.com/Rakshitha-P286/resumeanalyser.git
cd resumeanalyser
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install python-dotenv
```

The application imports `python-dotenv` from `career_navigator.py`; it is not currently listed in `requirements.txt`, so the additional install is required unless the dependency file is updated.

### 3. Configure Neo4j

The career navigator reads these environment variables:

```env
NEO4J_URI=neo4j+s://<your-instance>.databases.neo4j.io
NEO4J_USERNAME=<your-username>
NEO4J_PASSWORD=<your-password>
```

Set them in your shell or in a local `.env` file (the repository's `.gitignore` excludes `.env`). The graph should contain `(:Career)-[:REQUIRES]->(:Skill)` relationships with a `name` property on both node types. Neo4j connectivity is needed for career graph features; verify the database is reachable and populated.

### 4. Launch Streamlit

```bash
python -m streamlit run app.py
```

Streamlit prints the local URL (usually `http://localhost:8501`).

## Train the classifier

The repository includes `train_model.py`, which reads `dataset.csv`, selects the `Resume_str` and `Category` columns, fits a TF-IDF vectorizer and Multinomial Naive Bayes classifier, prints a held-out accuracy value, and saves artifacts under `model/`.

Run from the repository root:

```bash
python train_model.py
```

Training overwrites the saved model artifacts. The script currently performs a random train/test split with `random_state=42`; the printed accuracy is specific to this dataset and split and should not be interpreted as independent validation or evidence of fair performance across candidate groups.

## How the estimates work

1. PDF text is extracted with pdfplumber.
2. The saved TF-IDF vectorizer converts cleaned text into features.
3. The saved classifier predicts a resume category. If supported, the UI also displays the maximum predicted class probability as a confidence-like value; this is not a calibrated probability of correctness.
4. Skill extraction searches for terms from `skills.csv`.
5. The job-description comparison measures overlap between sets of words after basic cleaning and stop-word removal.
6. Career recommendations compare normalized resume skills against required skills returned from Neo4j.

## Limitations and responsible use

- PDF text extraction may not work for scanned documents without an OCR layer.
- Skill extraction is dictionary-based and can miss synonyms, context, and skills absent from `skills.csv`.
- Keyword overlap can reward repeated/common terms and does not understand meaning, seniority, or actual ability.
- Classifier output depends on the training dataset, labels, preprocessing, and saved model artifacts. No independent fairness or generalization evaluation is documented here.
- Neo4j recommendations depend on the quality and completeness of the graph data.
- Resume documents contain personal information. Use only resumes you are authorized to process, avoid committing real resumes or credentials, and delete uploaded files when no longer needed.

## Tests

`test_streamlit.py` is a small Streamlit rendering smoke app. It is not an automated test suite for the complete analyzer. No full end-to-end test coverage is currently documented.

## Contributing

Issues and pull requests are welcome. Please include reproduction steps, explain changes to model/data assumptions, and avoid adding real candidate resumes or personal information to the repository.

## License

No license file was present in the repository when this README was updated. Unless a license is added, standard copyright applies and reuse permissions are not explicitly granted.
