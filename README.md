# Korli - Language Learning Chat Assistant

A conversational AI tutor powered by LangGraph for personalized language learning experiences. Korli creates adaptive chat conversations with voice support, real-time grammar correction, and bilingual responses tailored to a student's proficiency level.

## Features

- **🎯 Adaptive Language Learning**: Personalized conversations based on CEFR levels (A1-C2)
- **🌍 Multi-language Support**: Learn any language from any native language
- **🎤 Voice Integration**: Full voice chat support with audio responses via OpenAI TTS
- **✅ Real-time Grammar Correction**: Automatic correction of user messages with audio pronunciation
- **💬 Bilingual Responses**: Every message shown in both target and native languages
- **⚡ Parallel Processing**: Concurrent response generation and correction for faster interactions
- **📝 Smart Memory Management**: Automatic conversation summarization to maintain context
- **🔄 Streaming Support**: Server-sent events (SSE) for real-time streaming responses
- **📊 Observability**: Built-in Langfuse integration for monitoring and tracing
- **🔐 Persistent State**: Conversation checkpointing for multi-session continuity

## Architecture

The application uses a FastAPI + LangGraph architecture with sophisticated conversation orchestration.

### Chat Graph Flow

#### First Turn (Initialization)

```
START → initialize_state → generate_initial_question → END
```

- Validates required parameters (student_level, foreign_language, native_language)
- Generates a level-appropriate greeting in both languages
- Returns pre-generated audio for instant response

#### Subsequent Turns (Conversation)

```
START → initialize_state → fanout_after_init
                               ↓
                   ┌───────────┴───────────┐
                   ↓                       ↓
             call_model              correct_response
                   ↓                       ↓
                   └───────────┬───────────┘
                               ↓
                   fanin_after_processing
                               ↓
                        should_summarize?
                         ↙           ↘
                   summarize         END
```

**Parallel Processing:**

- **call_model**: Generates AI response + translation + audio (async)
- **correct_response**: Analyzes user's message for grammar errors + audio for corrections (async)

Both run concurrently for optimal performance!

**Memory Management:**

- When messages exceed threshold (20), automatically summarizes older messages
- Keeps recent messages (6) in full context
- Summary in foreign language maintains conversation flow

### Key Components

- **FastAPI Routes**: RESTful API with `/chat/text` and `/chat/voice` endpoints
- **State Management**: `ChatState` tracks messages, corrections, summary, and language config
- **Graph Nodes**: Async nodes for LLM operations (generation, correction, summarization)
- **Streaming Presenter**: Server-sent events (SSE) for real-time response streaming
- **Audio Pipeline**: OpenAI TTS generation + Supabase storage for audio responses
- **Prompt System**: Dynamic prompt generation based on CEFR level and language pair
- **Language Validation**: Comprehensive language mapping with locale support

## Installation

### Prerequisites

- Python 3.13+
- pip

### Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd korli
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file with your configuration:

```bash
# OpenAI API Key (required)
OPENAI_API_KEY=your_api_key_here

# Supabase Configuration (required for audio storage)
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your_supabase_anon_key

# Langfuse Configuration (optional - for observability)
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

## Usage

### Running the API Server

Start the FastAPI development server:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`. Access the interactive API docs at `http://localhost:8000/docs`.

### Running with LangGraph Studio (Development)

For visual debugging and graph inspection:

```bash
langgraph dev
```

This starts the LangGraph Studio interface for interactive testing.

### API Endpoints

#### `POST /chat/text` - Text Chat

**First Turn (Initialization):**

```bash
curl -X POST http://localhost:8000/chat/text \
  -H "Content-Type: application/json" \
  -d '{
    "student_level": "B2",
    "foreign_language": "Russian",
    "native_language": "English"
  }'
```

**Response:**

```json
{
	"thread_id": "abc-123-...",
	"result": {
		"messages": [
			{
				"content": "Привет! Как дела? О чём поговорим?",
				"additional_kwargs": {
					"translation": "Hello! How are you? What should we talk about?",
					"audio_url": "https://supabase.../greeting.mp3"
				}
			}
		]
	}
}
```

**Follow-up Messages:**

```bash
curl -X POST http://localhost:8000/chat/text \
  -H "Content-Type: application/json" \
  -d '{
    "thread_id": "abc-123-...",
    "message": "Я хочу говорить о путешествии",
    "stream": false
  }'
```

**Streaming Response:**
Set `"stream": true` to receive Server-Sent Events (SSE) for real-time streaming.

#### `POST /chat/voice` - Voice Chat

**First Turn (Initialization - no audio):**

```bash
curl -X POST http://localhost:8000/chat/voice \
  -F "student_level=B2" \
  -F "foreign_language=Russian" \
  -F "native_language=English"
```

**Follow-up with Audio:**

```bash
curl -X POST http://localhost:8000/chat/voice \
  -F "thread_id=abc-123-..." \
  -F "audio_file=@recording.webm" \
  -F "stream=false"
```

**Response:**

```json
{
	"thread_id": "abc-123-...",
	"transcript": "Я хочу говорить о путешествии",
	"result": {
		"messages": [
			{
				"content": "Отлично! Куда ты хочешь поехать?",
				"additional_kwargs": {
					"translation": "Great! Where do you want to go?",
					"audio_url": "https://supabase.../response.mp3"
				}
			}
		],
		"corrections": {
			"msg_id": {
				"corrected": false,
				"translation": "I want to talk about travel"
			}
		}
	}
}
```

### CEFR Levels Supported

- **A1**: Beginner
- **A2**: Elementary
- **B1**: Intermediate
- **B2**: Upper Intermediate
- **C1**: Advanced
- **C2**: Proficient

### Response Structure

Every AI response includes:

- **content**: Message in the target (foreign) language
- **translation**: Message in the native language
- **audio_url**: Pre-generated audio pronunciation (Supabase URL)
- **corrections**: Grammar corrections for user's previous message (if any)

## Configuration

### Chat Feature Settings

Located in `app/features/chat/config.py`:

- `MESSAGES_BEFORE_SUMMARY`: Number of messages before triggering summarization (default: 20)
- `MESSAGES_TO_KEEP`: Number of recent messages to keep after summarization (default: 6)
- `GENDER_TO_VOICE`: Voice mapping for tutor gender (male: "ash", female: "shimmer")

### Audio Settings

Located in `app/services/audio/config.py`:

- Audio format: MP3, 24kHz
- TTS Model: OpenAI `tts-1`
- Storage: Supabase bucket `chat-audio`

### Route Settings

Located in `app/routes/config.py`:

- `_MAX_AUDIO_BYTES`: Maximum audio upload size (default: 10MB)

## Project Structure

```
korli/
├── app/
│   ├── features/
│   │   ├── chat/                       # Chat feature implementation
│   │   │   ├── config.py               # Chat configuration (thresholds, voices)
│   │   │   ├── graph.py                # LangGraph workflow definition
│   │   │   ├── nodes.py                # Graph node implementations (async)
│   │   │   ├── state.py                # ChatState schema
│   │   │   ├── models.py               # Pydantic models for LLM responses
│   │   │   ├── schemas.py              # Additional schemas
│   │   │   └── utils.py                # Utility functions
│   │   └── prompts/                    # Prompt templates
│   │       ├── chat/                   # Chat-specific prompts
│   │       │   ├── chat_system/        # System prompts
│   │       │   ├── initial_question/   # Greeting prompts
│   │       │   ├── response_correction/# Correction prompts
│   │       │   ├── summary/            # Summarization prompts
│   │       │   └── prompt_utils.py     # Prompt helper class
│   │       └── level_information.py    # CEFR level descriptions
│   ├── routes/                         # FastAPI routes
│   │   ├── chat_route.py               # /chat/text, /chat/voice endpoints
│   │   └── config.py                   # Route configuration
│   ├── interfaces/                     # Presentation layer
│   │   └── streaming_presenter.py      # SSE streaming logic
│   ├── services/                       # Core services
│   │   ├── audio/                      # Audio generation & upload
│   │   │   ├── config.py               # Audio settings
│   │   │   ├── openai_audio.py         # TTS & transcription
│   │   │   ├── pipeline.py             # Audio generation pipeline
│   │   │   └── supabase_upload.py      # Supabase storage
│   │   ├── concurrency.py              # Async utilities
│   │   ├── graph_runtime.py            # Graph compilation & checkpointing
│   │   ├── http_utils.py               # HTTP helpers
│   │   ├── language_validation.py      # Language mapping & validation
│   │   └── llm.py                      # LLM service wrappers
│   └── main.py                         # FastAPI application entry point
├── scripts/                            # Utility scripts
│   ├── generate_greeting_audio.py      # Pre-generate greeting audio
│   ├── greeting_audio_urls.json        # Pre-generated audio URLs
│   └── update_language_map.py          # Language mapping utilities
├── langgraph.json                      # LangGraph Studio configuration
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

## Technology Stack

### Core Framework

- **FastAPI**: Modern async web framework for API endpoints
- **LangGraph**: State machine and conversation workflow orchestration
- **LangChain**: LLM framework and integrations
- **Pydantic**: Data validation and serialization

### AI & Language Models

- **OpenAI API**: GPT-4o-mini for chat, GPT-4o for summarization
- **OpenAI TTS**: Text-to-speech audio generation
- **OpenAI Whisper**: Audio transcription

### Storage & Infrastructure

- **Supabase**: Audio file storage and hosting
- **LangGraph Checkpointer**: Conversation state persistence

### Observability & Monitoring

- **Langfuse**: LLM call tracing and monitoring
- **Structured Outputs**: Type-safe LLM responses

### Utilities

- **python-dotenv**: Environment configuration
- **tiktoken**: Token counting
- **orjson**: Fast JSON serialization
- **pydub**: Audio processing (optional)

## Development

### Local Development

1. **Start the FastAPI server:**

   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

2. **Access API documentation:**

   - Swagger UI: `http://localhost:8000/docs`
   - ReDoc: `http://localhost:8000/redoc`

3. **Test endpoints with curl or Postman**

### LangGraph Studio

The project includes a `langgraph.json` configuration for visual debugging:

```bash
langgraph dev
```

Features:

- Visual graph flow debugging
- State inspection at each node
- Message history tracking
- Interactive graph testing
- Time-travel debugging with checkpoints

### Testing Audio Features

Use the scripts in `scripts/` directory:

```bash
# Generate pre-recorded greeting audio for all languages/levels
python scripts/generate_greeting_audio.py

# Preview greeting audio URLs
python scripts/preview_greeting_audio.py
```

### Adding New Features

1. **New Graph Nodes**: Add async functions in `app/features/chat/nodes.py`
2. **New Routes**: Extend `app/routes/chat_route.py` or create new route files
3. **New Prompts**: Add prompt templates in `app/features/prompts/`
4. **New Services**: Add service modules in `app/services/`

### Key Development Patterns

- **Async/await**: All LLM operations are async for better concurrency
- **Structured Outputs**: Use Pydantic models for type-safe LLM responses
- **State Reducers**: Use `preserve_existing` reducer for persistent fields
- **Checkpointing**: thread_id maintains conversation state across requests

## Contributing

Contributions are welcome! Please ensure:

- **Code Quality**: Follow existing async/await patterns
- **Type Safety**: Use Pydantic models and type hints
- **Testing**: Test endpoints via Swagger UI or curl
- **Documentation**: Update docstrings and this README
- **Prompts**: New features requiring LLM calls should include prompt templates
- **State Management**: Use appropriate reducers in ChatState
- **Audio**: Ensure audio features work with both streaming and non-streaming modes

## License

[Add your license information here]

## Support

For questions or issues, please [add contact information or issue tracker link].
