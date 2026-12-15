FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user
ENV HF_HOME=/home/user/.cache/huggingface \
    ABHI_BASE_MODEL=unsloth/gemma-3-4b-pt \
    ABHI_ADAPTER=/home/user/app/adapter \
    PYTHONPATH=/home/user/app
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
