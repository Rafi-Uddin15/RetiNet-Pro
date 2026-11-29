FROM python:3.11-slim

WORKDIR /app

# grad-cam pulls in the full opencv-python, which needs libGL and GLib at import time.
# (libgl1 replaces libgl1-mesa-glx, which current Debian no longer ships.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
