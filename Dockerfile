FROM python:3.12-slim AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MLFLOW_ENABLE_TELEMETRY=false
WORKDIR /work
RUN python -m pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY clinicalreason ./clinicalreason
RUN python -m pip install --no-cache-dir '.[bench,tracking,nf4]' && useradd --create-home researcher && mkdir runs sources && chown researcher runs sources /work
USER researcher
ENTRYPOINT ["python","-m"]
CMD ["clinicalreason.train","--seeds","7","--steps","2","--sft","3","--out","runs/smoke"]
