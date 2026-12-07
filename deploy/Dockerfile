FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY aegistrace ./aegistrace
COPY evals ./evals

RUN pip install --no-cache-dir .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "aegistrace.api:app", "--host", "0.0.0.0", "--port", "8000"]
