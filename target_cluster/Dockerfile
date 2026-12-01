ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
RUN python -m pip --disable-pip-version-check install --no-cache-dir fastapi==0.165.0 uvicorn==0.54.0
WORKDIR /app
COPY service.py .
USER 65534:65534
CMD ["python", "-B", "-m", "uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
