from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


def make_config(tmp_path: Path) -> LabConfig:
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
        confidence_threshold=0.7,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    store = agent.profile_store
    path = tmp_path / "profiles" / "reader" / "User.md"
    content = "# Hồ sơ\n\nHuế và Huế\n"

    assert store.read_text("reader") == ""
    assert store.write_text("reader", content) == path
    assert path.read_text(encoding="utf-8") == store.read_text("reader") == content

    edited = "# Hồ sơ\n\nĐà Lạt và Huế\n"
    assert store.edit_text("reader", "Huế", "Đà Lạt") is True
    assert store.edit_text("reader", "Nha Trang", "Hà Nội") is False
    assert path.read_text(encoding="utf-8") == store.read_text("reader") == edited
    assert store.file_size("reader") == len(edited.encode("utf-8"))
    assert store.read_text("other-reader") == ""


def test_compact_trigger(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    user_id, thread_id = "reader", "long"
    agent.reply(user_id, thread_id, "Mình tên là Ngọc An.")
    assert agent.compaction_count(thread_id) == 0

    for index in range(5):
        final_message = "Bối cảnh kỹ thuật để kiểm tra hội thoại dài. " * 12 + str(index)
        result = agent.reply(user_id, thread_id, final_message)

    context = agent.compact_memory.context(agent._memory_key(user_id, thread_id))
    assert context["compactions"] == agent.compaction_count(thread_id) >= 2
    assert context["messages"] == [
        {"role": "user", "content": final_message},
        {"role": "assistant", "content": result["response"]},
    ]
    assert "Ngọc An" in context["summary"]
    agent.reply(user_id, "short", "Xin chào.")
    assert agent.compaction_count("short") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    user_id = "reader"
    fact = "Mình tên là Ngọc An."
    question = "Mình tên gì?"

    baseline.reply(user_id, "learn", fact)
    assert "Ngọc An" in baseline.reply(user_id, "learn", question)["response"]
    assert "Ngọc An" not in baseline.reply(user_id, "baseline-fresh", question)["response"]

    advanced.reply(user_id, "learn", fact)
    assert "Ngọc An" in advanced.reply(user_id, "advanced-fresh", question)["response"]

    restarted = AdvancedAgent(config, force_offline=True)
    assert "Ngọc An" in restarted.reply(user_id, "after-restart", question)["response"]
    assert "Ngọc An" not in restarted.reply("other-reader", "other-session", question)["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    thread_id = "long"

    for agent in (baseline, advanced):
        agent.reply("reader", thread_id, "Mình tên là Ngọc An.")

    for index in range(20):
        message = "Bản ghi dài về quá trình vận hành hệ thống phần mềm. " * 12 + str(index)
        baseline.reply("reader", thread_id, message)
        advanced.reply("reader", thread_id, message)

    for agent in (baseline, advanced):
        answer = agent.reply("reader", thread_id, "Mình tên gì?")["response"]
        assert "Ngọc An" in answer

    assert advanced.compaction_count(thread_id) > 0
    assert 0 < advanced.prompt_token_usage(thread_id) < baseline.prompt_token_usage(thread_id)


def test_bonus_confidence_threshold_filters_low_confidence_facts(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    permissive = AdvancedAgent(
        replace(config, state_dir=tmp_path / "permissive", confidence_threshold=0.0),
        force_offline=True,
    )
    filtered = AdvancedAgent(
        replace(config, state_dir=tmp_path / "filtered", confidence_threshold=0.7),
        force_offline=True,
    )
    statement = "Hình như mình đang sống ở Huế. Mình tên là Ngọc An."
    question = "Mình tên gì và sống ở đâu?"

    for agent in (permissive, filtered):
        agent.reply("reader", "learn", statement)

    assert "Huế" in permissive.profile_store.read_text("reader")
    assert "Huế" in permissive.reply("reader", "recall", question)["response"]
    assert "Huế" not in filtered.profile_store.read_text("reader")
    answer = filtered.reply("reader", "recall", question)["response"]
    assert "Huế" not in answer
    assert "Ngọc An" in answer


def test_bonus_memory_decay_expires_stale_facts(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    control = AdvancedAgent(
        replace(config, state_dir=tmp_path / "control"),
        force_offline=True,
    )
    decaying = AdvancedAgent(
        replace(config, state_dir=tmp_path / "decaying"),
        force_offline=True,
        max_age_turns=3,
    )
    question = "Mình sống ở đâu và đồ uống yêu thích là gì?"

    for agent in (control, decaying):
        agent.reply("reader", "learn", "Mình đang sống ở Huế. Đồ uống yêu thích là trà sen.")
        agent.reply("reader", "refresh", "Đồ uống yêu thích là trà sen.")
        before = agent.reply("reader", "before-expiry", question)["response"]
        assert "Huế" in before and "trà sen" in before

    control_answer = control.reply("reader", "after-expiry", question)["response"]
    decayed_answer = decaying.reply("reader", "after-expiry", question)["response"]
    assert "Huế" in control_answer and "trà sen" in control_answer
    assert "Huế" not in decayed_answer
    assert "trà sen" in decayed_answer
    assert "Huế" not in decaying.profile_store.read_text("reader")
