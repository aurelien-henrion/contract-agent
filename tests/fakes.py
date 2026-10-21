"""Test doubles: a scripted chat model and a deterministic embedding function.

They let the tests exercise the real graph, tools and vector store without any
network call, API key or model download.
"""

import hashlib
import math
import re
from collections.abc import Sequence

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Returns the given AI messages one after the other, ignoring its input.

    `seen` records the messages received by each call, so tests can assert on
    what the agent sent to the model (e.g. the tool results).
    """

    responses: list[AIMessage]
    seen: list[list[BaseMessage]] = []
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence, **kwargs) -> "ScriptedChatModel":
        return self  # the script already contains the tool calls we want

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.position >= len(self.responses):
            raise AssertionError("ScriptedChatModel ran out of responses")
        self.seen.append(list(messages))
        message = self.responses[self.position]
        self.position += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Bag-of-words vectors via feature hashing: deterministic, fast, offline.

    Texts that share words get close vectors, which is enough to test that the
    vector store returns the right chunk.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vector = [0.0] * self.dimensions
            for word in re.findall(r"[a-z]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
                vector[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors

    @staticmethod
    def name() -> str:
        return "test-hashing"

    def get_config(self) -> dict:
        return {"dimensions": self.dimensions}

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(config["dimensions"])
