# PulseGuard: streaming anomaly detection and segmentation

Segments customers, scores each transaction against the habits of its segment, and explains every alert.
All customer and transaction data is **simulated**.

## Layout
- `tasks/`: the six practical experiments
- `core.py`: simulator, detectors and scorer
- `train.py`: detector comparison, selection and evaluation
- `api.py`: FastAPI scoring service
- `app.py`: Streamlit dashboard
- `test_core.py`: tests

## Run
```
pip install -r requirements.txt pytest scipy matplotlib river
cd tasks
python task2_stability.py
python task3_profiles.py
cp customers_segmented.csv ..      # Windows: copy customers_segmented.csv ..
cd ..
python train.py
pytest
streamlit run app.py
uvicorn api:app --reload           # docs at http://127.0.0.1:8000/docs
```

## Docker (API only)
```
docker build -t pulseguard .
docker run -p 8000:8000 pulseguard
```

See [REPORT.md](REPORT.md) for results and limitations.
