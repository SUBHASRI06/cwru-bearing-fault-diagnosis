🔧 Machine Learning-Based Fault Detection Using CWRU Bearing Dataset
📌 Project Overview

This project implements a Machine Learning-based fault detection system using vibration signal data from the Case Western Reserve University (CWRU) Bearing Dataset.

The system analyzes bearing vibration signals under different fault conditions and classifies equipment health using supervised learning models such as Random Forest and XGBoost.

This work demonstrates the application of data-driven predictive maintenance techniques in rotating machinery fault diagnosis.

🎯 Objectives

Analyze vibration signals from CWRU dataset

Perform preprocessing and feature extraction

Train and evaluate ML classification models

Compare algorithm performance

Build a structured and reproducible ML pipeline

📊 Dataset
📌 Case Western Reserve University (CWRU) Bearing Dataset

Source: Case Western Reserve University Bearing Data Center

Type: Vibration signal data

Application: Bearing fault diagnosis

Fault Types:

Normal

Inner Race Fault

Outer Race Fault

Ball Fault

The dataset contains vibration signals collected from bearings under different load conditions and fault severities.

🔗 Official Dataset Source:
https://engineering.case.edu/bearingdatacenter

🛠 Technologies & Tools

Python

NumPy

Pandas

SciPy

Scikit-learn

XGBoost

Joblib

📂 Project Structure
Fault-Detection-ML/
│
├── fault_detection.py
├── requirements.txt
├── README.md
└── .gitignore

⚙️ Installation
Clone Repository
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name

Create Virtual Environment
python -m venv venv
venv\Scripts\activate

Install Dependencies
pip install -r requirements.txt

▶️ Run the Project
python fault_detection.py

🤖 Machine Learning Models Used

Random Forest Classifier

XGBoost Classifier

These models classify bearing conditions based on extracted vibration signal features.

📈 Results

High classification accuracy achieved

XGBoost showed improved performance in comparison

Feature scaling significantly enhanced prediction stability

🔮 Future Improvements

Deep Learning-based fault diagnosis (CNN/LSTM)

Real-time monitoring dashboard

Model optimization and hyperparameter tuning

Deployment for industrial usage

👩‍💻 Author

Subhasri N M
Engineering Student
AI & Machine Learning Enthusiast