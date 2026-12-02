from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from vi_text import normalize_text


_RECALL_CUES = re.compile(r"\?|\b(?:gì|đâu|thế nào|là ai|nhắc lại|tóm tắt)\b")
_FIELD_CUES = {
    "name": r"\b(?:tên|là ai)\b",
    "location": r"\b(?:nơi (?:ở|sống|mình (?:đang )?sống)|chỗ ở|ở đâu|cư trú|sống (?:ở|tại|đâu)|(?:còn|đang) (?:ở|sống))\b",
    "profession": r"\b(?:nghề(?: nghiệp)?|công việc|làm gì)\b",
    "response_style": r"\b(?:style|(?:cách|kiểu|phong cách) trả lời|thích (?:được )?trả lời)\b",
    "interests": r"\b(?:mối quan tâm|quan tâm(?: đến| tới)? gì|sở thích|thích gì)\b",
    "favorite_drink": r"\b(?:đồ uống|thức uống|uống gì)\b",
    "favorite_food": r"\b(?:món ăn|món gì|ăn gì)\b",
    "pet": r"\b(?:thú cưng|vật nuôi|nuôi (?:con |thú )?gì)\b",
}


def requested_profile_fields(message: str) -> list[str]:
    question = normalize_text(message).casefold()
    if not _RECALL_CUES.search(question):
        return []
    return [field for field, pattern in _FIELD_CUES.items() if re.search(pattern, question)]


def format_recall(fields: list[str], facts: dict[str, str]) -> str:
    answers = [f"{PROFILE_FIELDS[field]} là {facts[field]}" for field in fields if field in facts]
    return ". ".join(answers) + "." if answers else "Mình chưa có thông tin về mục bạn hỏi."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Recall facts from the current thread's in-memory conversation."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)

        fields = requested_profile_fields(message)
        response = "Mình đã đọc tin nhắn của bạn."
        if fields:
            facts: dict[str, str] = {}
            for item in session.messages:
                if item["role"] == "user":
                    facts.update(extract_profile_updates(item["content"]))
            response = format_recall(fields, facts)

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
