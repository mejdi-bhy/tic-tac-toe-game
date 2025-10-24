FROM nvidia/cuda:12.0.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN sed -i 's|http://archive.ubuntu.com|http://azure.archive.ubuntu.com|g' /etc/apt/sources.list && \
    apt update && apt install -y \
    python3 python3-pip python3-venv \
    libsndfile1 ffmpeg sox libasound2 portaudio19-dev \
    && apt clean && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip==25.0.1 setuptools==78.1.0 wheel==0.45.1

COPY requirements.txt /app/requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

RUN pip3 install --force-reinstall ctranslate2==4.4.0

COPY . .

EXPOSE 5051

CMD ["python3", "run.py"]
