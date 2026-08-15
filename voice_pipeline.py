from app.config import settings

VOICE_ENABLED = bool(settings.google_application_credentials)

if VOICE_ENABLED:
    from google.cloud import speech, texttospeech


class BanglaVoicePipeline:
    """Uses Google Cloud Speech APIs for the MVP (fastest path to a working
    Bangla voice interface). Swap internals for self-hosted Whisper-bn /
    Coqui TTS later without changing the router interface."""

    def __init__(self):
        if VOICE_ENABLED:
            self.stt_client = speech.SpeechClient()
            self.tts_client = texttospeech.TextToSpeechClient()

    def speech_to_text(self, audio_bytes: bytes) -> str:
        if not VOICE_ENABLED:
            raise RuntimeError(
                "Voice pipeline not configured. Set GOOGLE_APPLICATION_CREDENTIALS in .env"
            )
        audio = speech.RecognitionAudio(content=audio_bytes)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="bn-BD",
        )
        response = self.stt_client.recognize(config=config, audio=audio)
        if not response.results:
            return ""
        return response.results[0].alternatives[0].transcript

    def text_to_speech(self, text_bn: str) -> bytes:
        if not VOICE_ENABLED:
            raise RuntimeError(
                "Voice pipeline not configured. Set GOOGLE_APPLICATION_CREDENTIALS in .env"
            )
        synthesis_input = texttospeech.SynthesisInput(text=text_bn)
        voice = texttospeech.VoiceSelectionParams(
            language_code="bn-IN", ssml_gender=texttospeech.SsmlVoiceGender.FEMALE
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )
        response = self.tts_client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )
        return response.audio_content


def route_intent(text_bn: str) -> str:
    """Simple keyword-based intent router for MVP.
    Replace with a proper NLU classifier or LLM prompt once you have
    real usage data."""
    if "দাম" in text_bn or "বাজার" in text_bn:
        return "এই মুহূর্তে ধানের বাজার দর প্রতি মণ ১২০০ টাকা।"
    if "রোগ" in text_bn or "পাতা" in text_bn:
        return "ফসলের ছবি তুলে আপলোড করুন, আমি রোগ শনাক্ত করে দিচ্ছি।"
    return "দুঃখিত, আমি বুঝতে পারিনি। আবার বলুন।"


voice_pipeline = BanglaVoicePipeline()
