FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY services services
COPY models models
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "services.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]