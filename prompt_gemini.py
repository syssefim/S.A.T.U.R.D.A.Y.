"""Send a prompt to a free-tier Gemini model and return the text response.

Requires GEMINI_API_KEY in your environment or .env file.
Get a free key at https://aistudio.google.com/apikey

The bot's personality is read from PERSONALITY_FILE (default: personality.txt
next to this script) and sent as Gemini's system instruction.

Usage:
    python prompt_gemini.py "Tell me a joke"
    python prompt_gemini.py            # prompts interactively
"""

import json
import logging
import os
import sys
import tomllib
from collections import deque
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Flash models are available on the Gemini API free tier.
# Override with GEMINI_MODEL in .env if you want a different one.
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Text file describing the bot's personality, sent to Gemini as the system
# instruction. Override with PERSONALITY_FILE in .env. Relative paths are
# resolved against this script's folder. If the file is missing or empty,
# Gemini runs with no personality.
PERSONALITY_FILE = os.getenv("PERSONALITY_FILE", "personality.txt")

# SATURDAY settings file (non-secret options). Read once at startup.
CONFIG_FILE = Path(__file__).parent / "config.toml"


def load_config() -> dict:
    """Return the parsed config.toml, or {} if it doesn't exist."""
    try:
        with CONFIG_FILE.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}


_config = load_config()

# How many past messages (user + model) to remember per conversation.
# Set max_history_messages in config.toml; defaults to 40.
MAX_HISTORY_MESSAGES = int(_config.get("max_history_messages", 40))

# Folder where conversation history is saved so it survives restarts.
# Set history_dir in config.toml; relative paths are resolved against this
# script's folder. Defaults to history/.
HISTORY_DIR = Path(_config.get("history_dir", "history"))
if not HISTORY_DIR.is_absolute():
    HISTORY_DIR = Path(__file__).parent / HISTORY_DIR

# Each bot session gets its own history file, named after the time it started.
# The timestamp uses '-' instead of ':' so the name is valid on every OS, and
# the format sorts alphabetically in chronological order.
SESSION_FILE = HISTORY_DIR / f"session_{datetime.now():%Y-%m-%dT%H-%M-%S}.json"

_client = None


def _latest_session_file() -> Path | None:
    """Return the most recent previous session file in HISTORY_DIR, or None."""
    sessions = sorted(
        p for p in HISTORY_DIR.glob("session_*.json") if p != SESSION_FILE
    )
    return sessions[-1] if sessions else None


def _load_histories() -> dict[int, deque[types.Content]]:
    """Load conversation history from the most recent previous session file.

    This way a new session picks up where the last one left off. Returns {} if
    there is no previous session. If the file can't be read or parsed, logs a
    warning and returns {} rather than stopping the bot.
    """
    latest = _latest_session_file()
    if latest is None:
        return {}
    try:
        raw = json.loads(latest.read_text(encoding="utf-8"))
        return {
            int(conversation_id): deque(
                (types.Content.model_validate(turn) for turn in turns),
                maxlen=MAX_HISTORY_MESSAGES,
            )
            for conversation_id, turns in raw.items()
        }
    except Exception:
        logging.warning(
            "Could not load conversation history from %s; starting fresh.",
            latest,
            exc_info=True,
        )
        return {}


def _save_histories() -> None:
    """Write all conversation history to this session's SESSION_FILE.

    The file is only created on the first save, so a session with no
    exchanges leaves no empty file behind. Writes to a temporary file first
    and then swaps it in, so a crash mid-write can't leave a half-written
    history file behind.
    """
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        str(conversation_id): [
            turn.model_dump(mode="json", exclude_none=True) for turn in history
        ]
        for conversation_id, history in _histories.items()
    }
    tmp = SESSION_FILE.with_name(SESSION_FILE.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, SESSION_FILE)


# Conversation history, keyed by conversation ID (e.g. a Discord channel ID).
# Loaded from the previous session's file at startup and saved to this
# session's file after every exchange.
_histories: dict[int, deque[types.Content]] = _load_histories()


def load_personality(path: str | os.PathLike | None = PERSONALITY_FILE) -> str | None:
    """Return the personality text from `path`, or None if missing/empty.

    Read on every call, so edits to the file take effect without a restart.
    """
    if not path:
        return None
    file = Path(path)
    if not file.is_absolute():
        file = Path(__file__).parent / file
    try:
        text = file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return text or None


def _build_config(personality_file: str | os.PathLike | None) -> types.GenerateContentConfig | None:
    personality = load_personality(personality_file)
    if personality is None:
        return None
    return types.GenerateContentConfig(system_instruction=personality)


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file "
                "(get one free at https://aistudio.google.com/apikey)."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def prompt_gemini(
    prompt: str,
    model: str = DEFAULT_MODEL,
    personality_file: str | os.PathLike | None = PERSONALITY_FILE,
) -> str:
    """Send `prompt` to Gemini and return the response text (blocking)."""
    response = _get_client().models.generate_content(
        model=model, contents=prompt, config=_build_config(personality_file)
    )
    return response.text or ""


async def prompt_gemini_async(
    prompt: str,
    model: str = DEFAULT_MODEL,
    personality_file: str | os.PathLike | None = PERSONALITY_FILE,
) -> str:
    """Async version, safe to await inside discord.py event handlers."""
    response = await _get_client().aio.models.generate_content(
        model=model, contents=prompt, config=_build_config(personality_file)
    )
    return response.text or ""


async def chat_gemini_async(
    conversation_id: int,
    prompt: str,
    model: str = DEFAULT_MODEL,
    personality_file: str | os.PathLike | None = PERSONALITY_FILE,
) -> str:
    """Send `prompt` to Gemini along with this conversation's earlier messages.

    History is kept per `conversation_id` and saved to this session's
    SESSION_FILE; the next session loads it, so it survives restarts.
    """
    history = _histories.setdefault(
        conversation_id, deque(maxlen=MAX_HISTORY_MESSAGES)
    )
    user_turn = types.Content(role="user", parts=[types.Part(text=prompt)])

    response = await _get_client().aio.models.generate_content(
        model=model,
        contents=[*history, user_turn],
        config=_build_config(personality_file),
    )
    reply = response.text or ""

    # Only record successful, non-empty exchanges so user/model turns alternate.
    if reply.strip():
        history.append(user_turn)
        history.append(types.Content(role="model", parts=[types.Part(text=reply)]))
        _save_histories()

    return reply


if __name__ == "__main__":
    user_prompt = " ".join(sys.argv[1:]) or input("Prompt: ")
    print(prompt_gemini(user_prompt))
