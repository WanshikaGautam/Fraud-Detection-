# End-to-End Fraud Detection Data Pipeline

An industry-ready, end-to-end Machine Learning pipeline to ingest, process, and predict fraudulent financial transactions using Python, FastAPI, and Streamlit.

## Highlights
- **Data Ingestion**: Synthetic transaction generator simulating real-world schemas, saved to SQLite (easily switchable to PostgreSQL).
- **Data Processing (ETL)**: Automated extraction, feature engineering (temporal features, frequency-based aggregates), scaling, and encoding.
- **Model Building**: Evaluates Logistic Regression and Random Forest models on imbalanced data using SMOTE techniques.
- **REST API**: FastAPI application to serve the trained model and expose a `/predict` endpoint.
- **Real-time Dashboard**: Streamlit app for real-time inference monitoring, data distributions, and alerting.
- **Deployable**: Dockerfiles and `docker-compose` included.

---

## 📁 Project Structure
```
fraud_detection_pipeline/
├── api/
│   ├── app.py              # FastAPI Service
│   ├── schemas.py          # Pydantic validation Models
│   └── Dockerfile          # API Docker Image
├── dashboard/
│   ├── app.py              # Streamlit Web App
│   └── Dockerfile          # Dashboard Docker Image
├── data/
│   ├── raw/
│   └── processed/          # Cleaned CSVs
├── src/
│   ├── ingestion/
│   │   ├── data_generator.py  # Synthetic data script
│   │   ├── database.py        # SQLAlchemy Setup
│   │   └── models.py          # SQLite Entities
│   ├── processing/
│   │   └── etl.py          # Data cleaning & Engineering
│   └── models/
│       └── train.py        # RF and LR Model Training
├── artifacts/              # Contains saved .pkl models/scalers
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run Locally

### Approach 1: Docker Compose (Fully Automated & Recommended)
Since this project requires heavy Machine Learning libraries, local setups (especially on bleeding-edge Python versions like 3.12+) might fail due to missing C++ build tools or binary wheels. Docker completely bypasses this.

Run:
```bash
docker compose up --build

```
This will automatically:
1. Spin up a Python 3.10 container.
2. Auto-generate 10,000 synthetic transactions to the SQLite database.
3. Auto-run the ETL pipeline to engineer features.
4. Auto-train the Logistics Regression and Random Forest models.
5. Boot up the FastAPI Backend on `localhost:8000`.
6. Boot up the Streamlit Frontend on `localhost:8501`.

Go to [http://localhost:8501](http://localhost:8501) to explore the system!

**2. Install Dependencies:**
```bash
pip install -r requirements.txt
```

**3. Generate Synthetic Data:**
```bash
python -m src.ingestion.data_generator
```
*(This generates 10,000 transaction records into `data/fraud_detection.db` with an approx 5% fraud rate).*

**4. Run the ETL Pipeline:**
```bash
python src/processing/etl.py
```
*(This adds temporal features, drops strings, scales numbers, and produces your `artifacts/scaler.pkl`).*

**5. Train the Model:**
```bash
python src/models/train.py
```
*(This uses SMOTE for Class Imbalance on Logistic Regression and Random Forest. Outputs models in `artifacts/`).*

**6. Start the API:**
Open a separate terminal, activate the venv, and run:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```
Interactive docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

**7. Start the Monitor Dashboard:**
Open a separate terminal, activate the venv, and run:
```bash
streamlit run dashboard/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

### Approach 2: Native Python (Virtual Environment)
Ensure Python 3.10 is installed (Avoid Python 3.14/3.12 due to pip wheel lack).

**1. Set up Virtual Environment:**
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

**2. Install Dependencies:**
```bash
pip install -r requirements.txt
```

**3. Generate Synthetic Data:**
```bash
python src/ingestion/data_generator.py
```
*(This generates 10,000 transaction records into `data/fraud_detection.db` with an approx 5% fraud rate).*

**4. Run the ETL Pipeline:**
```bash
python src/processing/etl.py
```
*(This adds temporal features, drops strings, scales numbers, and produces your `artifacts/scaler.pkl`).*

**5. Train the Model:**
```bash
python src/models/train.py
```
*(This uses SMOTE for Class Imbalance on Logistic Regression and Random Forest. Outputs models in `artifacts/`).*

**6. Start the API:**
Open a separate terminal, activate the venv, and run:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```
Interactive docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

**7. Start the Monitor Dashboard:**
Open a separate terminal, activate the venv, and run:
```bash
streamlit run dashboard/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📈 Tools & Techniques Used
- **Database**: SQLite (SQLAlchemy ORM)
- **Data Eng**: Pandas, Numpy
- **Machine Learning**: Scikit-Learn, Imbalanced-Learn (SMOTE)
- **Deployment**: FastAPI, Uvicorn, Streamlit, Docker

## Evaluation Metrics Output Sample
```
--- Random Forest Performance ---
Accuracy:  0.9850
Precision: 0.9400
Recall:    0.8500
F1 Score:  0.8927
ROC-AUC:   0.9912
```
Enjoy your End-to-End MLOps Pipeline!
