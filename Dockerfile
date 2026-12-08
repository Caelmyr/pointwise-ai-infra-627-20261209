FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY kilntrain kilntrain
COPY sample_data sample_data
COPY tests tests
ENTRYPOINT ["python3", "-m", "kilntrain"]
CMD ["--help"]
