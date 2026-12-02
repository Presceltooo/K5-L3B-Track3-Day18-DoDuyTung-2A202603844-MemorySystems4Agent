from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import uuid4

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read the conversation list in dataset order."""
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _count_matches(normalized_answer: str, expected: list[str]) -> int:
    return sum(_normalize(fact) in normalized_answer for fact in expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """Score full, partial, and missing recall by normalized substring matches."""
    matches = _count_matches(_normalize(answer), expected)
    if matches == 0:
        return 0.0
    return 1.0 if matches == len(expected) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Give up to 3.5 for fact coverage, 1 for a nonblank reply, and 0.5 for clarity."""
    normalized = _normalize(answer).strip()
    if not normalized:
        return 0.0

    coverage = _count_matches(normalized, expected) / len(expected) if expected else 0.0
    vague_phrases = (
        "không biết", "chưa biết", "không nhớ", "chưa nhớ",
        "chưa có thông tin", "không có thông tin", "không rõ", "không chắc",
    )
    clear = bool(expected) and not any(phrase in normalized for phrase in vague_phrases)
    return 3.5 * coverage + 1.0 + 0.5 * clear


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate recall after each conversation and account for every thread."""
    user_ids = dict.fromkeys(conversation["user_id"] for conversation in conversations)
    memory_before = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    run_id = uuid4().hex
    thread_ids = []
    recall_scores = []
    quality_scores = []

    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"{run_id}-training-{index}"
        thread_ids.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for question_index, item in enumerate(conversation["recall_questions"]):
            recall_thread = f"{run_id}-recall-{index}-{question_index}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    memory_after = sum(agent.memory_file_size(user_id) for user_id in user_ids)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=mean(recall_scores) if recall_scores else 0.0,
        response_quality=mean(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=memory_after - memory_before,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Render the standard benchmark table as Markdown."""
    lines = [
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.2f} | {row.response_quality:.2f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Compare both offline agents on the Standard and Stress datasets."""
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    )
    agents = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))

    for suite_name, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        rows = []
        for agent_name, agent_type in agents:
            with tempfile.TemporaryDirectory() as state_dir:
                isolated_config = replace(config, state_dir=Path(state_dir), live_mode=False)
                agent = agent_type(isolated_config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, isolated_config))
        print(f"## {suite_name}\n\n{format_rows(rows)}\n")


if __name__ == "__main__":
    main()
