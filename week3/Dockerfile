FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir numpy pandas scikit-learn catboost joblib \
    fastapi uvicorn pydantic streamlit

COPY src ./src
COPY artifacts/catboost_final.joblib artifacts/model_meta.json ./artifacts/

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]