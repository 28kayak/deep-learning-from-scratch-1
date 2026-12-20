FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1 \
    PYTHONPATH=/workspace

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --torch-backend cpu -r /tmp/requirements.txt

ARG UID=1000
RUN useradd -m -u ${UID} app
COPY --chown=app:app marimo.toml /home/app/.config/marimo/marimo.toml

USER app
WORKDIR /workspace
EXPOSE 2718

# Source is bind-mounted at /workspace (see compose.yaml), so edits appear instantly.
CMD ["marimo", "edit", "--host", "0.0.0.0", "-p", "2718", "--headless", "--no-token", "/workspace"]
