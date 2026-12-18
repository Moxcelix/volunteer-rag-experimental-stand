FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY intent_classifier/ ./intent_classifier/

# Default: run CLI help
CMD ["python", "-m", "intent_classifier", "--help"]
