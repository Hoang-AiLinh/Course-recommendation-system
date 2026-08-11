# Udemy Course Recommendation System

A course recommendation system that provides personalized Udemy course suggestions using **Matrix Factorization** and **K-Nearest Neighbors (KNN)**.

## Overview

The project applies collaborative filtering to user rating data and provides recommendations through a **Flask web application**.

## Algorithms

* **Matrix Factorization** – predicts user-course ratings using latent factors.
* **KNN** – recommends courses based on similar users or items.

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Flask
* Jupyter Notebook
* Matplotlib, Seaborn

## Key Features

* Personalized course recommendations
* Matrix Factorization and KNN comparison
* Pre-trained recommendation model
* Top course suggestions with predicted ratings
* Interactive Flask web interface

## Project Structure

```text
├── app.py
├── knn_rec.ipynb
├── matrix_factorization.ipynb
├── mf_model.npz
├── requirements.txt
├── dataset/
│   └── udemy/
└── templates/
    └── home.html
```

## Run

```bash
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Authors

* Trinh Duong Hoan
* Nguyen Hoang Ai Linh
