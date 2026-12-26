# Build from the root of the repository:
#   docker build -f docker/Dockerfile -t bodhi-unwatermark .
# With the AI engine:
#   docker build -f docker/Dockerfile --build-arg EXTRAS="[ai]" -t bodhi-unwatermark:ai .
FROM python:3.12-slim

ARG EXTRAS=""

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".${EXTRAS}"

# The model is stored here. Mount a volume to keep it between runs.
ENV BODHI_CACHE_DIR=/cache
RUN useradd --create-home bodhi && mkdir /cache /work && chown bodhi /cache /work
USER bodhi
WORKDIR /work

ENTRYPOINT ["bodhi-unwatermark"]
CMD ["--help"]
