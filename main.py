import os
import tempfile
import logging
import asyncio
from typing import Optional
import yt_dlp
import whisper
import httpx
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Video Summarizer API",
    description="Automatically summarize videos from URLs",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Environment validation
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
if not SARVAM_API_KEY:
    logger.warning("SARVAM_API_KEY not found. Summarization will fail.")

# Load fastest Whisper model on startup
try:
    logger.info("Loading Whisper model...")
    # Use 'tiny' model for fastest processing (10x faster than base)
    whisper_model = whisper.load_model("tiny")
    logger.info("Whisper tiny model loaded successfully (optimized for speed)")
except Exception as e:
    logger.error(f"Failed to load Whisper model: {e}")
    whisper_model = None

class VideoRequest(BaseModel):
    url: str
    max_summary_length: Optional[int] = 512
    summary_type: Optional[str] = "comprehensive"  # comprehensive, bullet_points, key_insights, executive

class VideoResponse(BaseModel):
    summary: str
    transcript_length: int
    processing_time: float

async def download_audio(url: str) -> str:
    """Download audio from video URL and return path to audio file."""
    try:
        tmpdir = tempfile.mkdtemp()
        audio_path = os.path.join(tmpdir, "audio.%(ext)s")
        # Download audio with better format selection
        ydl_opts = {
            'format': 'bestaudio[ext=m4a]/bestaudio[ext=mp3]/bestaudio',  # Better format selection
            'outtmpl': audio_path,
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
            'writethumbnail': False,
            'writeinfojson': False,
            'writedescription': False,
            'writesubtitles': False,
            'writeautomaticsub': False,
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '128',
            }],
        }
        
        def download():
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        
        # Run download in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, download)
        
        # Find the actual audio file
        audio_file = None
        for file in os.listdir(tmpdir):
            if file.startswith("audio."):
                audio_file = os.path.join(tmpdir, file)
                break
        
        if not audio_file or not os.path.exists(audio_file):
            raise Exception("Audio file not found after download")
            
        logger.info(f"Audio downloaded successfully: {audio_file}")
        return audio_file
        
    except Exception as e:
        logger.error(f"Failed to download audio: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to download video: {str(e)}")

async def transcribe_audio(audio_path: str) -> str:
    """Transcribe audio file using Whisper with enhanced error handling."""
    try:
        logger.info("Starting audio transcription")
        
        if not whisper_model:
            raise Exception("Whisper model not loaded")
        
        # Check if audio file exists and has content
        if not os.path.exists(audio_path):
            raise Exception(f"Audio file not found: {audio_path}")
        
        file_size = os.path.getsize(audio_path)
        if file_size < 1024:  # Less than 1KB
            raise Exception("Audio file is too small or empty")
        
        logger.info(f"Audio file size: {file_size} bytes")
        
        # Run transcription in thread pool for async processing
        def transcribe():
            try:
                # More robust transcription settings
                result = whisper_model.transcribe(
                    audio_path,
                    fp16=False,
                    language=None,  # Auto-detect language for better results
                    task="transcribe",
                    beam_size=1,
                    best_of=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    word_timestamps=False,
                    verbose=False
                )
                return result
            except Exception as e:
                logger.error(f"Whisper transcription error: {e}")
                # Try with different settings as fallback
                try:
                    logger.info("Trying fallback transcription settings...")
                    result = whisper_model.transcribe(
                        audio_path,
                        fp16=False,
                        verbose=False
                    )
                    return result
                except Exception as e2:
                    logger.error(f"Fallback transcription also failed: {e2}")
                    raise e
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, transcribe)
        
        transcript = result["text"].strip()
        logger.info(f"Transcription completed. Length: {len(transcript)} characters")
        
        if not transcript or len(transcript) < 10:
            raise Exception("No meaningful speech detected in audio. The audio might be too short, silent, or contain no speech.")
            
        return transcript
        
    except Exception as e:
        logger.error(f"Failed to transcribe audio: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        # Clean up audio file
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
                logger.info(f"Cleaned up audio file: {audio_path}")
        except Exception as e:
            logger.warning(f"Failed to clean up audio file: {e}")

async def summarize_transcript(transcript: str, max_tokens: int = 512, summary_type: str = "comprehensive"):
    """Summarize transcript using Sarvam AI with enhanced prompting."""
    try:
        logger.info(f"Starting transcript summarization with type: {summary_type}")
        
        if not SARVAM_API_KEY:
            raise Exception("SARVAM_API_KEY not configured")
        
        # Simple prompts to avoid any encoding or formatting issues
        prompts = {
            "comprehensive": f"Summarize this video transcript. Include main topics and key points. Transcript: {transcript[:1500]}",
            "bullet_points": f"Create bullet points from this transcript: {transcript[:1500]}",
            "key_insights": f"Extract key insights from this transcript: {transcript[:1500]}",
            "executive": f"Create an executive summary of this transcript: {transcript[:1500]}"
        }
        
        # Select appropriate prompt
        prompt = prompts.get(summary_type, prompts["comprehensive"])
        
        # Optimize for speed - truncate very long transcripts
        if len(transcript) > 2500:  # Limit transcript length for speed
            transcript = transcript[:2500] + "..."
            
        payload = {
            "model": "sarvam-m",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": min(max_tokens, 400),
            "temperature": 0.1
        }
        
        logger.info(f"API Request payload: {payload}")
        
        headers = {
            "Authorization": f"Bearer {SARVAM_API_KEY}",
            "Content-Type": "application/json"
        }
        
        async with httpx.AsyncClient(timeout=10.0) as client:  # Reduced timeout for speed
            response = await client.post(
                "https://api.sarvam.ai/v1/chat/completions",
                headers=headers,
                json=payload
            )
            
        logger.info(f"API Response status: {response.status_code}")
        logger.info(f"API Response text: {response.text}")
        
        if response.status_code != 200:
            raise Exception(f"API request failed with status {response.status_code}: {response.text}")
            
        data = response.json()
        summary = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        
        if not summary:
            raise Exception("Empty response from summarization API")
            
        logger.info("Summarization completed successfully")
        return summary.strip()
        
    except Exception as e:
        logger.error(f"Failed to summarize transcript: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to summarize: {str(e)}")

@app.get("/")
async def root():
    return {"message": "Video Summarizer API", "status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "whisper_loaded": whisper_model is not None,
        "sarvam_configured": SARVAM_API_KEY is not None
    }

@app.post("/summarize", response_model=VideoResponse)
async def summarize_video(request: VideoRequest):
    """Summarize a video from URL."""
    import time
    start_time = time.time()
    
    try:
        logger.info(f"Starting video summarization for URL: {request.url}")
        
        # Step 1: Download audio
        audio_path = await download_audio(request.url)
        
        # Step 2: Transcribe audio
        transcript = await transcribe_audio(audio_path)
        
        if not transcript:
            raise HTTPException(status_code=400, detail="No speech detected in video")
        
        # Step 3: Summarize transcript with enhanced processing
        summary = await summarize_transcript(
            transcript, 
            request.max_summary_length or 512,
            request.summary_type or "comprehensive"
        )
        
        processing_time = time.time() - start_time
        logger.info(f"Video summarization completed in {processing_time:.2f} seconds")
        
        return VideoResponse(
            summary=summary,
            transcript_length=len(transcript),
            processing_time=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error during video summarization: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# Legacy endpoint for backward compatibility
@app.post("/summarize-form")
async def summarize_video_form(url: str = Form(...)):
    """Legacy form-based endpoint."""
    request = VideoRequest(url=url)
    result = await summarize_video(request)
    return JSONResponse({"summary": result.summary})