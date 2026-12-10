# Small image for running the CLI without a local Python setup.
#   docker build -t skill-agent .
#   docker run --rm -it --env-file .env skill-agent              # chat
#   docker run --rm --env-file .env skill-agent ask "2^10?"      # one request
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .
COPY eval ./eval

# Run as an unprivileged user that can write logs and evaluation reports.
RUN useradd --create-home agent && mkdir -p /app/logs && chown -R agent /app/logs /app/eval
USER agent

ENTRYPOINT ["skill-agent"]
CMD ["chat"]
