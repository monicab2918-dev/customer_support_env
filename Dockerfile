FROM python:3.11-slim

LABEL description="Customer Support Chat Environment — OpenEnv-compatible simulation"
LABEL version="1.0.0"

WORKDIR /app

# Install dependencies (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY customer_support_env/ ./customer_support_env/
COPY baseline.py .
COPY openenv.yaml .
COPY README.md .
COPY pyproject.toml .

# Install package in editable mode
RUN pip install --no-cache-dir -e .

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

CMD ["python", "baseline.py"]
