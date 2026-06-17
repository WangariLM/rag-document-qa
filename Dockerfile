# Dockerfile
# Builds a container image for the RAG Document Q&A system

# Use official Python slim image — smaller size, faster builds
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install system dependencies needed by faiss and other libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first — this layer gets cached if requirements don't change
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create necessary directories
RUN mkdir -p logs data

# Expose port (for future API version)
EXPOSE 8000

# Run the application
CMD ["python", "main.py"]
