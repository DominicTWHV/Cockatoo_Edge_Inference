FROM python:3.12.3-slim

# cpu or gpu, selects requirements-<target>.txt
ARG TARGET=cpu

WORKDIR /app

COPY requirements*.txt .

RUN pip install --no-cache-dir -r requirements-${TARGET}.txt

COPY . .

CMD ["python3", "main.py"]
