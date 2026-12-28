FROM python:3.12-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
# PyTorch version CPU (léger). Pour un GPU NVIDIA, retirez cette ligne et utilisez l'image CUDA de votre choix.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-core.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
ENV PITCH_VISION_DATA=/data PITCH_VISION_WEIGHTS=yolov8s.pt
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
