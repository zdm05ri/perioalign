FROM python:3.12.12-slim
WORKDIR study
ENV PYTHONDONTWRITEBYTECODE=1
COPY . .
RUN python -m pip install --no-cache-dir .
ENTRYPOINT ["python", "-m", "perioalign.cli"]
