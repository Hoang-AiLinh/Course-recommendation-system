# app.py
from flask import Flask, request, render_template
import pandas as pd
import numpy as np

DATA_DIR = "dataset/udemy"

# Load data
def load_data():
    users = pd.read_csv(f"{DATA_DIR}/users.csv")
    courses = pd.read_csv(f"{DATA_DIR}/courses.csv")
    reviews = pd.read_csv(f"{DATA_DIR}/ratings.csv")
    return users, courses, reviews

users, courses, reviews = load_data()

# Backup ID gốc
users["raw_user_id"] = users["user_id"]
courses["raw_course_id"] = courses["course_id"]
reviews["raw_user_id"] = reviews["user_id"]
reviews["raw_course_id"] = reviews["course_id"]

# Mapping raw ID → index
user_ids = reviews["raw_user_id"].unique()
item_ids = reviews["raw_course_id"].unique()
user2idx = {uid: i for i, uid in enumerate(user_ids)}
item2idx = {iid: i for i, iid in enumerate(item_ids)}
idx2user = {v: k for k, v in user2idx.items()}
idx2item = {v: k for k, v in item2idx.items()}

# Áp dụng mapping (giữ ID gốc)
reviews["user"] = reviews["raw_user_id"].map(user2idx)
reviews["item"] = reviews["raw_course_id"].map(item2idx)
users["user_id"] = users["raw_user_id"].map(user2idx)
courses["item"] = courses["raw_course_id"].map(item2idx)

# Load model MF
model = np.load("mf_model.npz", allow_pickle=True)
pu = model['user_factors']
qi = model['item_factors']
bu = model['user_biases']
bi = model['item_biases']
global_mean = model['model_bias']

# Hàm gợi ý
def model_recommend(user_id, known_items, top_n=5):
    scores = global_mean + bu[user_id] + bi + np.dot(qi, pu[user_id])

    if known_items is not None:
        scores[known_items] = -np.inf

    recommended_indices = np.argsort(scores)[-top_n:][::-1]
    recommended_items = [idx2item[i] for i in recommended_indices]  # raw_course_id
    return recommended_items, scores[recommended_indices]

# Flask app
app = Flask(__name__)

@app.route('/')
def index():
    user_options = [(index, raw_id) for raw_id, index in user2idx.items()]
    return render_template('home.html', user_options=user_options)

@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = int(request.form['user_id'])
    raw_user_id = idx2user[user_id]

    known_items = reviews[reviews["user"] == user_id]["item"].values
    recommended_items, scores = model_recommend(user_id, known_items, top_n=5)

    recommend_df = pd.DataFrame({
        "raw_course_id": recommended_items,
        "predicted_score": scores
    })

    # Merge bằng raw_course_id để lấy course_title
    recommend_df = recommend_df.merge(courses[['raw_course_id', 'course_title', 'subject']], on="raw_course_id", how="left")
    recommendations = recommend_df[['course_title', 'predicted_score', 'subject']].to_dict(orient='records')

    user_options = [(index, raw_id) for raw_id, index in user2idx.items()]
    return render_template("home.html",
                           user_options=user_options,
                           recommendations=recommendations,
                           selected_user=user_id,
                           selected_raw_user_id=raw_user_id)

if __name__ == '__main__':
    app.run(debug=True)
