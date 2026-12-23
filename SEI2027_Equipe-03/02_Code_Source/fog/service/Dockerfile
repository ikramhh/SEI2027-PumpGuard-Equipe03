# 02_Code_Source/fog/service/Dockerfile - service Python du Fog (Jalon 3 : + modèle IA)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DB_PATH=/data/fog_buffer.db

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY service.py .
COPY modeles/ ./modeles/

# Utilisateur non privilégié (bonne pratique de sécurité)
RUN useradd --create-home --uid 1000 fog && mkdir -p /data && chown fog:fog /data
USER fog
VOLUME ["/data"]

CMD ["python", "service.py"]
