import os
import uvicorn
from fastapi import FastAPI
from dotenv import load_dotenv
from pydantic import BaseModel
import uuid
import boto3

# AI Libraries
from modelscope.pipelines import pipeline
from modelscope.outputs import OutputKeys

load_dotenv()

app = FastAPI(
    title="Vidor AI Video Generation API",
    description="API for generating videos based on user prompts.",
    version="1.0.0",
)

# Load AI models once at startup
print("Loading AI models...")
try:
    # First try to load from local cache (fast startup)
    t2v_pipe = pipeline(
        'text-to-video-synthesis',
        'damo/text-to-video-synthesis',
        local_files_only=True,
        trust_remote_code=True
    )
    print("Model loaded from local cache.")
except Exception as e:
    print(f"Local load failed: {e}")
    print("Attempting to download from ModelScope hub...")
    t2v_pipe = pipeline(
        'text-to-video-synthesis',
        'damo/text-to-video-synthesis',
        local_files_only=False,
        ignore_file_metadata=True,
        trust_remote_code=True
    )
    print("Model downloaded and loaded successfully.")

class VideoRequest(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the Vidor AI Video Generation API!"}

@app.post("/generate-video")
async def generate_video(request: VideoRequest):
    # 1. Generate video using ModelScope
    output_path = f"/tmp/generated_video_{uuid.uuid4()}.mp4"
    result = t2v_pipe({
        'text': request.text,
        'output_video': output_path
    })

    video_file_path = result[OutputKeys.OUTPUT_VIDEO]
    video_filename = os.path.basename(video_file_path)

    # 2. Upload video to AWS S3
    s3_client = boto3.client(
        's3',
        aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
    )
    s3_client.upload_file(video_file_path, os.getenv("S3_BUCKET_NAME"), video_filename)

    # 3. Get the URL of the uploaded video
    video_url = f"https://{os.getenv('S3_BUCKET_NAME')}.s3.{os.getenv('S3_REGION')}.amazonaws.com/{video_filename}"

    # Clean up the local file
    os.remove(video_file_path)

    return {"video_url": video_url}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)