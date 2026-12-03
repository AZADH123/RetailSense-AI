
"""Azure OpenAI v1 client, shared by POST /forecast/explain and POST /chat.

Reads credentials from environment variables.
Never hardcode API keys in this file.
"""

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage


# Load backend/.env explicitly
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")


# Azure OpenAI configuration
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")


# Cached OpenAI client
_client: Optional[OpenAI] = None


class LLMConfigError(RuntimeError):
    """Raised when required Azure OpenAI environment variables are missing."""


def get_client() -> OpenAI:
    """Return a cached OpenAI v1 client."""

    global _client

    if _client is None:

        required = {
            "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
            "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
            "AZURE_OPENAI_DEPLOYMENT_NAME": AZURE_OPENAI_DEPLOYMENT_NAME,
        }

        missing = [
            name for name, value in required.items()
            if not value
        ]

        if missing:
            raise LLMConfigError(
                f"Missing Azure OpenAI environment variable(s): "
                f"{', '.join(missing)}"
            )

        # Use the existing v1 endpoint without duplicating its path
        endpoint = AZURE_OPENAI_ENDPOINT.rstrip("/") + "/"

        # Initialize OpenAI v1 client
        _client = OpenAI(
            base_url=endpoint,
            api_key=AZURE_OPENAI_API_KEY,
        )

    return _client


def call_chat_json(
    system_prompt: str,
    user_message: str
) -> str:
    """Call the Azure OpenAI deployment in JSON mode.

    Used by POST /forecast/explain.
    Returns the raw JSON response as a string.
    """

    client = get_client()

    response = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT_NAME,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ],
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError(
            "Azure OpenAI returned an empty JSON response."
        )

    return content


def call_chat(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]] = None,
    json_mode: bool = False,
) -> ChatCompletionMessage:
    """General-purpose chat completion with optional tool calling.

    Used by POST /chat.
    Supports normal chat, function calling and JSON mode.
    """

    client = get_client()

    kwargs: dict[str, Any] = {
        "model": AZURE_OPENAI_DEPLOYMENT_NAME,
        "messages": messages,
    }

    # Enable tool calling when tools are provided
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    # Enable JSON response mode when requested
    if json_mode:
        kwargs["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(**kwargs)

    return response.choices[0].message


# Independent module testing
if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Quick manual test for Azure OpenAI v1 client."
    )

    parser.add_argument(
        "--name",
        default="World",
        help="Name to greet in the test prompt",
    )

    args = parser.parse_args()

    reply = call_chat_json(
        'You are a helpful assistant. Respond with JSON '
        'in this exact shape: {"message": "..."}.',
        f"Say hello to {args.name} in one short sentence.",
    )

    print(reply)
