FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1     && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir .     && mkdir -p /app/runtime     && chown -R 10001:10001 /app/runtime
USER 10001:10001
EXPOSE 8000
CMD ["crowd-hazard", "serve", "--host", "0.0.0.0"]
