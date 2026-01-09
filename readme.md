# Fake News Detection System

## Executive Summary

This project delivers a no-nonsense, end-to-end **Fake News Detection pipeline** using classical Machine Learning. It operationalizes text preprocessing, feature extraction, model training, and inference in a single, production-aligned workflow. The objective is simple: classify news articles as **Real** or **Fake** with speed, clarity, and measurable accuracy.

If you're looking for deep learning hype, this isn’t it. This is a **battle-tested, interpretable baseline** that actually gets you hired.

---

## Tech Stack

* **Language**: Python 3.x
* **Core Libraries**:

  * pandas
  * scikit-learn
* **Model**: Logistic Regression
* **Vectorization**: TF-IDF

This stack is recruiter-friendly, interview-safe, and aligns perfectly with placement expectations.

---

## Dataset Requirements

The system expects a CSV dataset with the following schema:

| Column Name | Description                          |
| ----------- | ------------------------------------ |
| id          | Unique identifier                    |
| title       | News headline                        |
| author      | Author name                          |
| text        | Full article content                 |
| label       | Target variable (0 = Real, 1 = Fake) |

> Missing values are automatically handled. No babysitting required.

---

## Architecture Overview

**Pipeline Flow:**

1. Load dataset
2. Clean and normalize text
3. Merge relevant text fields into a single feature
4. Convert text to numerical vectors using TF-IDF
5. Train Logistic Regression classifier
6. Evaluate and predict

This is a clean, modular ML workflow — exactly what interviewers expect you to explain on a whiteboard.

---

## How to Run

### 1. Install Dependencies

```bash
pip install pandas scikit-learn
```

### 2. Prepare Dataset

Place your dataset in the project directory and name it:

```text
fake_news_dataset.csv
```

### 3. Execute the Script

```bash
python fake-news.py
```

The script will:

* Train the model
* Evaluate it on test data
* Run a sample prediction on new input text

---

## Sample Prediction Output

```text
Prediction: [1]
```

* `0` → Real News
* `1` → Fake News

Binary, explicit, no ambiguity.

---

## Why This Project Matters

Let’s be direct:

* This covers **ML fundamentals** interviewers actually ask about
* TF-IDF + Logistic Regression is a **classic screening favorite**
* Demonstrates understanding of **text pipelines**, not just API calls

This project punches above its weight for placements.

---

## Limitations (Reality Check)

* No deep learning (by design)
* No hyperparameter tuning
* Dataset quality directly impacts accuracy

These are **trade-offs**, not flaws.

---

## Future Enhancements

If you want to scale this beyond baseline:

* Add n-grams
* Perform hyperparameter optimization
* Experiment with Naive Bayes or SVM
* Deploy as a REST API (Flask / FastAPI)

Do these only *after* fundamentals are locked.

---

## Author

Built as part of a **placement-focused Machine Learning portfolio**.

Execution > Theory. Baselines > Buzzwords.
