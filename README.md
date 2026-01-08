# Explainable Academic Risk Assessment System

An intelligent decision-support system designed to predict academic risk levels for students and provide transparent, interpretable explanations using SHAP (SHapley Additive exPlanations). This tool empowers educators and administrators to make data-driven decisions to support student success.

## 🚀 Features

-   **Risk Prediction**: specific prediction of student risk levels (High, Medium, Low) based on academic and behavioral data.
-   **Explainable AI (XAI)**:
    -   **Local Explanations**: Understand *why* a specific student received a certain risk prediction.
    -   **Global Explanations**: View which features drive the model's decisions overall.
-   **Interactive Dashboard**: A user-friendly Streamlit interface for real-time analysis.
-   **PDF Reporting**: Generate downloadable PDF reports containing risk assessment, confidence scores, and actionable suggestions.
-   **Actionable Insights**: Automated suggestions for students based on their input data (e.g., study habits, sleep schedule).

## 🛠️ Technologies Used

-   **Python**: Core programming language.
-   **Streamlit**: For the interactive web dashboard.
-   **Scikit-learn**: For machine learning modeling (Random Forest).
-   **SHAP**: For model interpretability and explanation.
-   **Pandas & NumPy**: For data manipulation and analysis.
-   **ReportLab**: For generating dynamic PDF reports.
-   **Matplotlib**: For visualizing data and SHAP plots.

## 📂 Project Structure

```
Explain-AI/
├── dashboard/          # Dashboard specific code
├── data/               # Datasets for training and testing
├── experiments/        # Jupyter notebooks or experiment logs
├── outputs/            # Generated reports and saved models
├── src/                # Core source code
│   ├── app.py          # Application entry point/logic
│   ├── train.py        # Model training script
│   ├── evaluate.py     # Model evaluation script
│   ├── preprocessing.py# Data preprocessing pipelines
│   ├── shap_explain.py # SHAP explanation logic
│   └── ...
├── stream.py           # Main Streamlit dashboard application
└── utils/              # Helper functions
```

## ⚙️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/saranraj1/Explainable-Academic-Risk-Assessment-System.git
    cd Explainable-Academic-Risk-Assessment-System
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: If `requirements.txt` is missing, ensure you have the libraries mentioned in "Technologies Used" installed, such as `streamlit`, `scipy`, `pandas`, `joblib`, `shap`, `matplotlib`, `reportlab`.)*

## 🎬 How to Run

1.  **navigate to the project directory.**

2.  **Start the Streamlit Dashboard:**
    ```bash
    streamlit run stream.py
    ```

3.  **Access the Dashboard:**
    Open your browser and navigate to the URL provided in the terminal (usually `http://localhost:8501`).

## 📊 Usage

1.  **Choose Input Mode**:
    -   **Explore Dataset**: Select a student from the test dataset to see how the model evaluates existing records.
    -   **Manual Input**: Input custom values for Study Hours, Sleep Hours, and Past Marks to simulate different scenarios.
2.  **View Results**:
    -   See the predicted Risk Level (High/Medium/Low) and Model Confidence.
    -   Review specific suggestions to lower academic risk.
3.  **Analyze Explanations**:
    -   Check the "Local Explanation" chart to see which factors contributed most to the specific prediction.
    -   View "Global Feature Importance" to understand overall model behavior.
4.  **Download Report**:
    -   Click "Generate Explanation Report" to create a PDF summary.
    -   Download and share the PDF for offline review.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📜 License

[MIT](LICENSE)
