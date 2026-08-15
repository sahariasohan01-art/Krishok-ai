import io

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from app.models.voice_pipeline import voice_pipeline, route_intent, VOICE_ENABLED

router = APIRouter(prefix="/voice-query", tags=["voice"])


@router.post("")
async def voice_query(file: UploadFile = File(...)):
    if not VOICE_ENABLED:
        raise HTTPException(
            503,
            "Voice interface not configured on this server. "
            "Set GOOGLE_APPLICATION_CREDENTIALS in .env to enable it.",
        )

    audio_bytes = await file.read()
    transcript = voice_pipeline.speech_to_text(audio_bytes)
    reply_text = route_intent(transcript)
    reply_audio = voice_pipeline.text_to_speech(reply_text)

    return StreamingResponse(
        io.BytesIO(reply_audio),
        media_type="audio/mpeg",
        headers={
            "X-Transcript": transcript,
            "X-Reply-Text": reply_text,
        },
    )
