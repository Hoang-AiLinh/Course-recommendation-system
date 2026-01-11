# Udemy Course Recommendation System

A recommendation system that suggests Udemy courses to users based on Matrix Factorization and KNN algorithms. The project includes a web interface built with Flask to provide interactive course recommendations.

## 📋 Project Overview

This project implements two collaborative filtering approaches for course recommendations:
- **Matrix Factorization (MF)**: Uses latent factor models to predict user ratings for courses
- **K-Nearest Neighbors (KNN)**: Recommends courses based on similarity between users or items

The system analyzes user ratings and course data from Udemy to generate personalized course recommendations.

## 🚀 Features

- **Matrix Factorization Model**: Pre-trained model for fast recommendations
- **Web Interface**: Interactive Flask application to get course recommendations
- **Multiple Algorithms**: Compare KNN and Matrix Factorization approaches
- **User-based Recommendations**: Personalized suggestions based on user history
- **Course Metadata**: Includes course titles and subjects in recommendations

## 📁 Project Structure

```
Final_Project/
│
├── app.py                          # Flask web application
├── knn_rec.ipynb                   # KNN recommendation notebook
├── matrix_factorization.ipynb     # Matrix Factorization notebook
├── mf_model.npz                   # Pre-trained MF model
├── requirements.txt               # Python dependencies
│
├── dataset/
│   └── udemy/
│       ├── courses.csv            # Course information
│       ├── ratings.csv            # User ratings data
│       └── users.csv              # User information
│
└── templates/
    └── home.html                  # Web interface template
```

## 🛠️ Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup Steps

1. **Clone or download the project**
   ```bash
   cd Final_Project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify data files**
   Ensure the following files exist in `dataset/udemy/`:
   - `courses.csv`
   - `ratings.csv`
   - `users.csv`

## 🎯 Usage

### Running the Web Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Access the application**
   - Open your browser and navigate to: `http://127.0.0.1:5000`
   - Select a user ID from the dropdown
   - Click "Get Recommendations" to see personalized course suggestions

3. **View recommendations**
   - The system will display top 5 recommended courses
   - Each recommendation includes:
     - Course title
     - Predicted rating score
     - Subject category

### Exploring the Notebooks

#### Matrix Factorization
```bash
jupyter notebook matrix_factorization.ipynb
```
- Train the Matrix Factorization model
- Tune hyperparameters
- Evaluate model performance
- Generate and save the model

#### KNN Recommendation
```bash
jupyter notebook knn_rec.ipynb
```
- Implement user-based and item-based KNN
- Compare different similarity metrics
- Analyze recommendation quality

## 📊 Dataset

The project uses Udemy course data with three main files:

- **courses.csv**: Contains course information (ID, title, subject, etc.)
- **ratings.csv**: User ratings for courses (user_id, course_id, rating)
- **users.csv**: User profile information

## 🔬 Algorithms

### Matrix Factorization
- Decomposes user-item rating matrix into latent factors
- Predicts ratings using: `score = global_mean + user_bias + item_bias + user_factors · item_factors`
- Optimized using gradient descent or ALS (Alternating Least Squares)

### K-Nearest Neighbors
- Finds similar users or items based on rating patterns
- Uses cosine similarity or Pearson correlation
- Recommends courses liked by similar users

## 🧪 Model Details

The pre-trained Matrix Factorization model (`mf_model.npz`) contains:
- **user_factors**: Latent representations of users
- **item_factors**: Latent representations of courses
- **user_biases**: User-specific bias terms
- **item_biases**: Item-specific bias terms
- **model_bias**: Global average rating

## 📈 Performance Metrics

Models can be evaluated using:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **Precision@K**
- **Recall@K**
- **NDCG** (Normalized Discounted Cumulative Gain)

## 🛡️ Requirements

```
numpy
pandas
scikit-learn
matplotlib
seaborn
tqdm
flask
requests
```

## 💡 Future Improvements

- [ ] Add content-based filtering using course descriptions
- [ ] Implement hybrid recommendation system
- [ ] Add user authentication
- [ ] Include course ratings and reviews in recommendations
- [ ] Deploy to cloud platform (Heroku, AWS, etc.)
- [ ] Add A/B testing framework
- [ ] Implement real-time model updates

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 👥 Authors
Trịnh Dương Hoan

Nguyễn Hoàng Ái Linh

## Acknowledgments

- Udemy for providing the course dataset
- Flask framework for web development
- scikit-learn for machine learning tools

---

**Note**: Make sure to have the pre-trained model file (`mf_model.npz`) before running the Flask application. If not available, train the model using the `matrix_factorization.ipynb` notebook first.
