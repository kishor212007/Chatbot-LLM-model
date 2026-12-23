# AutoGen AI

FastAPI + AutoGen `AssistantAgent` web chat with RAG (`docs/`), Skills (`skills/`), and Workspace MCP filesystem tools.

## Setup

1. Install dependencies in `venv`:
   ```powershell
   .\venv\Scripts\pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add API keys for the providers you want to use:
   - `GEMINI_API_KEY`
   - `ANTHROPIC_API_KEY`
   - `OPENAI_API_KEY`
3. Start the app:
   ```powershell
   .\venv\Scripts\python app.py
   ```

## Model Registry (`models.json`)

You can add, remove, or rename models directly in `models.json` without changing any Python or frontend code.

> **Note:** Replace the `"model"` IDs in `models.json` with the latest model IDs from each provider's documentation:
> - **Gemini** (`"provider": "gemini"`): [Google Gemini API models](https://ai.google.dev/gemini-api/docs/models)
> - **Anthropic** (`"provider": "anthropic"`): [Anthropic Claude models](https://docs.anthropic.com/en/docs/about-claude/models/overview)
> - **OpenAI** (`"provider": "openai"`): [OpenAI models](https://platform.openai.com/docs/models)

Each entry supports:
- `id`: unique identifier used by the API and UI
- `label`: display name shown in the model dropdown
- `provider`: `"gemini"`, `"anthropic"`, or `"openai"`
- `model`: exact provider model ID
- `vision` *(optional, default `true`)*: whether the model supports image input
