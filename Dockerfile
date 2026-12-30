FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/models
WORKDIR /app

# CPU-only PyTorch first: the default Linux build adds gigabytes of GPU libraries
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies before code, so a code change does not reinstall them
COPY pyproject.toml ./
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies'], sep='\n')" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# The app runs without root
RUN useradd --create-home --uid 1000 app && mkdir /opt/models && chown app /opt/models

# Bake the embedding model in, so starting a container needs no download
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-base
ENV EMBEDDING_MODEL=$EMBEDDING_MODEL
USER 1000
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBEDDING_MODEL'])"
ENV HF_HUB_OFFLINE=1

USER root
COPY src ./src
RUN pip install --no-deps .
USER 1000

# Hosts that choose the port themselves set PORT
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"]
CMD ["sh", "-c", "exec uvicorn nepali_qa.api:app --host 0.0.0.0 --port ${PORT}"]
