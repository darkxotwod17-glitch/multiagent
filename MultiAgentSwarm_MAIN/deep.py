import re
import string
import asyncio
import requests
import wave
import pyaudio
import io
from deepgram import DeepgramClient, DeepgramClientOptions, LiveTranscriptionEvents, LiveOptions, Microphone
from rich.console import Console
import os
from dotenv import load_dotenv

load_dotenv()


# Configuration
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
SAMPLE_RATE = 16000
DEEPGRAM_TTS_URL = 'https://api.deepgram.com/v1/speak?model=aura-luna-en&encoding=linear16&sample_rate=24000'

console = Console()

# config
deepgram_config = DeepgramClientOptions(options={'keepalive': 'true'})

deepgram = DeepgramClient(DEEPGRAM_API_KEY, config=deepgram_config)

dg_connection_options = LiveOptions(
    model='nova-2',
    language='en',
    smart_format=True,
    encoding='linear16',
    channels=1,
    sample_rate=SAMPLE_RATE,
    interim_results=True,
    utterance_end_ms='1500',
    vad_events=True,
    endpointing=500,
)

headers = {
    "Authorization": f"Token {DEEPGRAM_API_KEY}",
    "Content-Type": "application/json"
}

class VoiceHandler:
    
    def __init__(self):
        self.deepgram_client = deepgram
        self.console = console
    
    def text_to_speech(self, text, voice_model="aura-luna-en"):
        if not self.deepgram_client:
            self.console.print("Deepgram client not initialized, skipping TTS", style='red')
            return False
        
        tts_url = f'https://api.deepgram.com/v1/speak?model={voice_model}&encoding=linear16&sample_rate=24000'
        
        try:
            response = requests.post(tts_url, headers=headers, json={"text": text}, stream=True)
            response.raise_for_status()
            
            audio_data = io.BytesIO()
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    audio_data.write(chunk)
            audio_data.seek(0)

            try:
                with wave.open(audio_data, 'rb') as wf:
                    p = pyaudio.PyAudio()
                    stream = p.open(
                        format=p.get_format_from_width(wf.getsampwidth()),
                        channels=wf.getnchannels(),
                        rate=wf.getframerate(),
                        frames_per_buffer=1024,
                        output=True
                    )
                    while len(data := wf.readframes(1024)):
                        stream.write(data)
                    stream.close()
                    p.terminate()
                return True
            except wave.Error as e:
                self.console.print(f"TTS error: Invalid WAV file - {e}", style='red')
                return False
        except requests.RequestException as e:
            self.console.print(f"TTS error: Failed to fetch audio - {e}", style='red')
            return False
        except Exception as e:
            self.console.print(f"TTS error: {e}", style='red')
            return False

    async def speech_to_text(self):
        transcript_parts = []
        full_transcript = ''
        transcription_complete = asyncio.Event()
        dg_connection = None
        microphone = None

        try:
            dg_connection = self.deepgram_client.listen.asyncwebsocket.v('1')

            async def on_message(self, result, **kwargs):
                nonlocal transcript_parts, full_transcript
                sentence = result.channel.alternatives[0].transcript
                if not sentence:
                    return
                if result.is_final:
                    transcript_parts.append(sentence)
                    self.console.print(f"Transcribed: {sentence}", style='green')
                    if result.speech_final:
                        full_transcript = ' '.join(transcript_parts)
                        transcription_complete.set()
                else:
                    self.console.print(sentence, style='green', end='\r')

            async def on_utterance_end(self, utterance_end, **kwargs):
                nonlocal transcript_parts, full_transcript
                if transcript_parts:
                    full_transcript = ' '.join(transcript_parts)
                    transcription_complete.set()

            async def on_error(self, error, **kwargs):
                self.console.print(f"Transcription error: {error}", style='red')
                transcription_complete.set()  

            dg_connection.on(LiveTranscriptionEvents.Transcript, on_message)
            dg_connection.on(LiveTranscriptionEvents.UtteranceEnd, on_utterance_end)
            dg_connection.on(LiveTranscriptionEvents.Error, on_error)

            if not await dg_connection.start(dg_connection_options):
                self.console.print("Failed to connect to Deepgram", style='red')
                return ""

            try:
                microphone = Microphone(dg_connection.send)
                microphone.start()
                self.console.print("Starting microphone... Speak now.", style="green")
                
                try:
                    await asyncio.wait_for(transcription_complete.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    self.console.print("Transcription timeout", style='yellow')
                    if transcript_parts:
                        full_transcript = ' '.join(transcript_parts)
                    
            finally:
                if microphone:
                    microphone.finish()
                if dg_connection:
                    try:
                        await dg_connection.finish()
                    except Exception as finish_error:
                        self.console.print(f"Error finishing connection: {finish_error}", style='yellow')
                        
            return full_transcript

        except Exception as e:
            self.console.print(f"Transcription error: {e}", style='red')
            if microphone:
                try:
                    microphone.finish()
                except:
                    pass
            if dg_connection:
                try:
                    await dg_connection.finish()
                except:
                    pass
            return ""

    def should_end_conversation(self, text):
        if not text:
            return False
        text = text.translate(str.maketrans('', '', string.punctuation)).strip().lower()
        return re.search(r'\b(goodbye|bye|exit|quit)\b$', text) is not None

voice_handler = VoiceHandler()

AGENT_VOICES = {
    "poet": "aura-asteria-en",
    "mathematician": "aura-2-diana-es", 
    "weather_specialist": "aura-orpheus-en",
    "crypto_specialist": "aura-zeus-en",
    "default": "aura-2-jupiter-en"
}

def speak(text, agent_name=None):
    voice_model = AGENT_VOICES.get(agent_name, AGENT_VOICES["default"])
    return voice_handler.text_to_speech(text, voice_model)

async def listen():
    return await voice_handler.speech_to_text()

def should_quit(text):
    return voice_handler.should_end_conversation(text)