FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY intent_classifier/ ./intent_classifier/
COPY event_store/ ./event_store/
COPY chat_store/ ./chat_store/
COPY profile_store/ ./profile_store/
COPY rag_system/ ./rag_system/
COPY benchmark/ ./benchmark/
COPY shared/ ./shared/
COPY static/ ./static/
COPY server.py .

# Create data directory for persistence
RUN mkdir -p /app/data

# Default: run the API server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
