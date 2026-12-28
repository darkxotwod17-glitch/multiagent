# Fundamentals of AI voice agents and conversational AI
- LLM : Model that will interpret, reason and generate response
- Speech Recognition : Convert human spoken words to 
- Text to Speech : Converting text to spoken language to allow the agent to reply in a natural human voice.
- Natural Language Processing : Enable agent to understand, interpret and generate human like responses.
- Memory : To manage conversational flow
- Decision Making : Planning and deciding whether to use tools.



# Speech-to-Text (STT) and Text-to-Speech (TTS) integration
## Speech-to-Text
This is the technology that Voice AI agents use to translate spoken language into text by processing the waveform of the audio by using ML models.

Speech -> Spectogram -> Analysis of Spectogram using models -> Output

## Text-to-Speech
Text-to-Speech is used to generate audio content using the context and making it more natural to match.
- Prosody : Rhythm
- Intonation : Variation in Pitch
- Stress Patterns : Emphasis on syllables

These features are used to make the output natural by putting on an accent.

Text -> Speech Recognition -> Feature Output -> Spectogram -> Vocoder -> Waveform -> Output

## Audio Intelligence
Allows the model to detect sentiment, recognize intent and summarize conversations



# Multi-turn conversation handling and context management
Using previous conversational dialogues to build new dialogue for interaction is called multi-turn conversation handling and this is done be managing context by storing all messages in a HumanMessageVSAIMessage format.

When the model is able to answer queries that are dependent on previous queries its call multi-turn conversational agent.

## Core Concepts
- Context and State Management
- Memory Management
- Clarification from user when required
- Recovery from Errors
- Real-Time Processing



# Real-time audio processing and streaming
## Steps
1. Capturing Audio input
2. Process audio frames - compress, feature extract, echo cancellation
3. Stream output - transmit over network, synthesize, playback

## Protocols
1. WebRTC : peer-to-peer audio
2. RTP : Voice over Internet Protocol
3. QUIC : low-latency streaming


<br>

# Voice-enabled applications with LLMs
- Voice Assistants like Alexa
- Customer Support for businesses
- Appointment Scheduling
- Healthcare Inquiries