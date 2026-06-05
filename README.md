# 🩺 Diabetes Prediction System

A Machine Learning-powered web application that predicts whether a person is likely to have diabetes based on medical parameters. The application is built using Python, Scikit-Learn, and Streamlit.

## 📌 Project Overview

This project uses the Pima Indians Diabetes Dataset to train a machine learning model that predicts diabetes risk. Users can enter medical details through an interactive Streamlit interface and receive an instant prediction.

## 🚀 Features

- Predicts diabetes risk using Machine Learning
- Interactive and user-friendly Streamlit interface
- Real-time predictions
- Data preprocessing and feature scaling
- Model training and evaluation
- Saved model deployment using Pickle

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Pickle

## 📊 Dataset

The project uses the Pima Indians Diabetes Dataset.

Features used:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

Target Variable:

- Outcome
  - 0 = Non-Diabetic
  - 1 = Diabetic

## ⚙️ Machine Learning Workflow

1. Load Dataset
2. Data Preprocessing
3. Train-Test Split
4. Feature Scaling using StandardScaler
5. Model Training using Random Forest Classifier
6. Model Evaluation
7. Save Model using Pickle
8. Deploy with Streamlit

## 📂 Project Structure

```text
diabetes-prediction-system/
│
├── diabetes.csv
├── train_model.py
├── app.py
├── diabetes_model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md
```

## ▶️ Installation and Setup

### Clone the Repository

```bash
git clone https://github.com/yourusername/diabetes-prediction-system.git
cd diabetes-prediction-system
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python train_model.py
```

### Run the Streamlit Application

```bash
streamlit run app.py
```

## 📈 Model Performance

The model is trained using the Random Forest Classifier and evaluated using accuracy score on the test dataset.

Example Output:

```text
Model Accuracy: 84%
```

(Note: Accuracy may vary depending on dataset split and model parameters.)

## 🎯 Future Improvements

- Compare multiple ML algorithms
- Hyperparameter tuning
- Add data visualization dashboard
- Deploy on Streamlit Cloud
- Add probability score and risk analysis
- Improve UI/UX design

## 👨‍💻 Author

Arnav

B.Tech Computer Science Engineering  
SRM Institute of Science and Technology

---

⭐ If you found this project useful, consider giving it a star on GitHub.
