FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 SOLAR_MODEL=/models/solar_model.joblib
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY solarcast ./solarcast
USER nobody
EXPOSE 8000
# mount a trained model (python -m solarcast.train) at /models
CMD ["python", "-m", "solarcast.api"]
