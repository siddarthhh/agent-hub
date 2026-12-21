FROM python:3.12-slim

# Hugging Face Spaces run containers as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PORT=7860
WORKDIR $HOME/app

COPY --chown=user pyproject.toml README.md ./
COPY --chown=user agent_hub ./agent_hub
RUN pip install --no-cache-dir --user .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn agent_hub.api:app --host 0.0.0.0 --port ${PORT}"]
