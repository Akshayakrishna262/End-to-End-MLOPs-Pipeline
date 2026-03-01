# End-to-End MLOps Disease Prediction System

## Features
- ML Model Training
- Flask API
- Docker Support
- GitHub Actions CI/CD
- Production-ready with Gunicorn

## Run Locally
pip install -r requirements.txt
python src/train.py
python app.py

## API Endpoint
POST /predict
{
  "features": [63,1,3,145,233,1,0,150,0,2.3,0,0,1]
}
