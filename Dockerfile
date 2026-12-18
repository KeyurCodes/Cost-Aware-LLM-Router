FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md router.yaml ./
COPY llm_router ./llm_router
RUN pip install --no-cache-dir .
EXPOSE 8080
CMD ["llm-router", "serve", "--host", "0.0.0.0", "--port", "8080"]
