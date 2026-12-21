# Build with the verified distribution directory as context.
# docker build -f Dockerfile -t bayesmith dist
FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/Vasudeva-bit/Bayesmith" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.description="Bayesmith with Gemini support, Optuna, BoTorch, scikit-learn and sktime"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake perl \
    && rm -rf /var/lib/apt/lists/*
COPY bayesmith-*.whl /tmp/wheels/
RUN set -eu; set -- /tmp/wheels/bayesmith-*.whl; test "$#" -eq 1; \
    python -m pip install --no-cache-dir "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu; \
    python -m pip install --no-cache-dir "${1}[optuna,llm,botorch,sklearn]" "sktime==0.40.1"; \
    python -m pip check; \
    useradd --uid 10001 --create-home bayesmith; \
    mkdir /work; chown bayesmith:bayesmith /work
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
USER bayesmith
ENTRYPOINT ["bayesmith"]
CMD ["--help"]
