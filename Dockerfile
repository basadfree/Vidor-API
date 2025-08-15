FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ffmpeg \
    ca-certificates \
    && update-ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (to leverage Docker cache)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download ModelScope model to avoid runtime issues
RUN python - <<EOF
from modelscope.pipelines import pipeline
print("Pre-downloading model...")
t2v_pipe = pipeline(
    'text-to-video-synthesis',
    'damo/text-to-video-synthesis',
    local_files_only=False,
    ignore_file_metadata=True,
    trust_remote_code=True
)
print("Model downloaded and verified successfully.")
EOF

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run the app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]