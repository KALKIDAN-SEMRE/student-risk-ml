
# Student Risk Prediction Project

## Project Overview
This project aims to predict whether a student is 'at risk' based on various academic and environmental factors. It utilizes machine learning models to identify students who might need additional support, enabling early intervention.

## Data
The project uses a dataset named `student_data.csv` which contains the following features:
- `attendance`: Student attendance percentage.
- `study_hours`: Number of hours a student studies per day.
- `assignments_completed`: Number of assignments completed.
- `quiz_score`: Average quiz score.
- `midterm_score`: Midterm examination score.
- `internet_access`: Binary indicator (1 if student has internet access, 0 otherwise).
- `past_failures`: Number of past academic failures.
- `at_risk`: Target variable, binary indicator (1 if at risk, 0 otherwise).

## Models
Two machine learning models were trained and evaluated for this prediction task:
1.  **Logistic Regression**: A linear model used for binary classification.
2.  **Decision Tree Classifier**: A non-linear model that partitions the data based on features to make predictions.

Both models were trained on scaled features (for Logistic Regression) and original features (for Decision Tree) after splitting the data into training and testing sets.

## Evaluation
The models were evaluated using `classification_report`, which provides precision, recall, f1-score, and support for each class. Both models achieved perfect scores on the small test set in this demonstration.

## Saved Models and Scaler
The trained models and the `StandardScaler` used for feature scaling have been saved for future use:
-   `logistic_model.joblib`: The trained Logistic Regression model.
-   `decision_tree_model.joblib`: The trained Decision Tree Classifier model.
-   `scaler.joblib`: The fitted `StandardScaler` object.

## Usage
To use the trained models for new predictions:

1.  **Load the models and scaler**:
    ```python
    import joblib
    import pandas as pd

    logistic_model = joblib.load('logistic_model.joblib')
    decision_tree_model = joblib.load('decision_tree_model.joblib')
    scaler = joblib.load('scaler.joblib')
    ```

2.  **Prepare new data**:
    Ensure your new student data has the same features as the training data (`attendance`, `study_hours`, `assignments_completed`, `quiz_score`, `midterm_score`, `internet_access`, `past_failures`).

3.  **Scale the new data (for Logistic Regression)**:
    ```python
    # Assuming X is defined from the original data preparation, or reconstruct column names if needed
    # For this example, we'll use a placeholder for X.columns if not available in the current context.
    # If X is not available, replace `columns=X.columns` with a list of column names like:
    # columns=['attendance', 'study_hours', 'assignments_completed', 'quiz_score', 'midterm_score', 'internet_access', 'past_failures']
    new_data = pd.DataFrame([[80, 3, 7, 65, 60, 1, 0]], columns=['attendance', 'study_hours', 'assignments_completed', 'quiz_score', 'midterm_score', 'internet_access', 'past_failures']) # Example new data
    new_data_scaled = scaler.transform(new_data)
    ```

4.  **Make predictions**:
    ```python
    # Logistic Regression prediction
    log_prediction = logistic_model.predict(new_data_scaled)
    print(f"Logistic Regression Prediction: {log_prediction[0]}")

    # Decision Tree prediction
    tree_prediction = decision_tree_model.predict(new_data)
    print(f"Decision Tree Prediction: {tree_prediction[0]}")
    ```

    A prediction of `1` indicates the student is 'at risk', while `0` indicates they are not.
