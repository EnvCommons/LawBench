FROM python:3.11-slim

RUN apt update && apt upgrade -y && apt install -y curl

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scoring.py .
COPY task_config.py .
COPY lawbench.py .
COPY server.py .
COPY cherrant/ cherrant/

EXPOSE 8080

CMD ["python", "server.py"]
