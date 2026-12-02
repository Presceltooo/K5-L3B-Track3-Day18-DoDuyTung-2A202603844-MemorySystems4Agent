from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from agent_baseline import format_recall, requested_profile_fields
from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Recall facts from per-user profiles and compact conversation history."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        max_age_turns: int | None = None,
    ) -> None:
        if max_age_turns is not None and max_age_turns < 0:
            raise ValueError("max_age_turns must be non-negative")
        self.config = config or load_config()
        self.force_offline = force_offline
        self.max_age_turns = max_age_turns
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            # Keep the current user message verbatim in the prompt.
            keep_messages=max(1, self.config.compact_keep_messages),
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_users: dict[str, set[str]] = {}
        self._user_turns: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(self._memory_key(user_id, thread_id))
            for user_id in self._thread_users.get(thread_id, ())
        )

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        return repr((user_id, thread_id))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates_with_confidence(message)
        previous_turn = self._user_turns.get(user_id)
        if previous_turn is None:
            profile = self.profile_store.parse_profile(user_id)
            previous_turn = max((fact.last_seen or 0 for fact in profile.values()), default=0)
        turn_index = previous_turn + 1
        self.profile_store.upsert_profile_fields(
            user_id, updates, turn_index=turn_index, min_confidence=self.config.confidence_threshold
        )
        if self.max_age_turns is not None:
            self.profile_store.apply_decay(
                user_id, turn_index=turn_index, max_age_turns=self.max_age_turns
            )
        self._user_turns[user_id] = turn_index

        key = self._memory_key(user_id, thread_id)
        self._thread_users.setdefault(thread_id, set()).add(user_id)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(self._memory_key(user_id, thread_id))
        summary = cast(str, context["summary"])
        messages = cast(list[dict[str, str]], context["messages"])
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(summary)
            + sum(estimate_tokens(item["content"]) for item in messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        fields = requested_profile_fields(message)
        if not fields:
            return "Mình đã đọc tin nhắn của bạn."

        profile = self.profile_store.parse_profile(user_id)
        # Profile facts reflect corrections, confidence filtering, and expiry.
        facts = {field: fact.value for field, fact in profile.items()}
        return format_recall(fields, facts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
