from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

from vi_text import find_known_locations, normalize_text, split_sentences


PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Estimate one token per four NFC characters, rounding up."""
    return (len(unicodedata.normalize("NFC", text).strip()) + 3) // 4


@dataclass(frozen=True)
class ProfileFact:
    value: str
    confidence: float = 1.0
    last_seen: int | None = None


_FIELDS_BY_LABEL = {label: key for key, label in PROFILE_FIELDS.items()}
_METADATA = re.compile(r"<!-- confidence=([\d.]+(?:e-\d+)?)(?: last_seen=(\d+))? -->")


def parse_profile(text: str) -> dict[str, ProfileFact]:
    """Read labeled Markdown sections with optional confidence and turn metadata."""
    facts: dict[str, ProfileFact] = {}
    current_field = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            current_field = _FIELDS_BY_LABEL.get(line.removeprefix("## "))
            if current_field is not None:
                facts.pop(current_field, None)
        elif current_field is not None and line:
            metadata = _METADATA.fullmatch(line)
            if metadata and current_field in facts:
                confidence, last_seen = metadata.groups()
                try:
                    score = float(confidence)
                except ValueError:
                    continue
                if 0 <= score <= 1:
                    facts[current_field] = ProfileFact(
                        facts[current_field].value,
                        score,
                        int(last_seen) if last_seen is not None else None,
                    )
            elif line.startswith("- ") and current_field not in facts:
                facts[current_field] = ProfileFact(line[2:])
    return facts


def render_profile(facts: Mapping[str, ProfileFact]) -> str:
    """Write a canonical Markdown profile in schema order."""
    sections = ["# Hồ sơ người dùng"]
    for key, label in PROFILE_FIELDS.items():
        if key in facts:
            fact = facts[key]
            last_seen = "" if fact.last_seen is None else f" last_seen={fact.last_seen}"
            sections.append(
                f"## {label}\n- {normalize_text(fact.value)}\n"
                f"<!-- confidence={fact.confidence}{last_seen} -->"
            )
    return "\n\n".join(sections) + "\n"


def upsert_profile_fields(
    facts: Mapping[str, ProfileFact],
    updates: Mapping[str, str | tuple[str, float]],
    *,
    turn_index: int | None = None,
    min_confidence: float = 0.0,
) -> dict[str, ProfileFact]:
    """Replace accepted fields and refresh last_seen when given a turn index."""
    if turn_index is not None and turn_index < 0:
        raise ValueError("turn_index must be non-negative")
    result = dict(facts)
    for key, update in updates.items():
        if key not in PROFILE_FIELDS:
            continue
        value, confidence = (update, 1.0) if isinstance(update, str) else update
        value = normalize_text(value)
        if value and 0 <= confidence <= 1 and confidence >= min_confidence:
            previous = result.get(key)
            last_seen = turn_index
            if last_seen is None and previous is not None and previous.value == value:
                last_seen = previous.last_seen
            result[key] = ProfileFact(value, confidence, last_seen)
    return result


def apply_decay(
    facts: Mapping[str, ProfileFact], *, turn_index: int, max_age_turns: int | None = None
) -> dict[str, ProfileFact]:
    """Expire timestamped facts at the age limit. None disables expiration."""
    if max_age_turns is None:
        return dict(facts)
    if turn_index < 0 or max_age_turns < 0:
        raise ValueError("turn_index and max_age_turns must be non-negative")
    return {
        key: fact for key, fact in facts.items()
        if fact.last_seen is None or turn_index - fact.last_seen < max_age_turns
    }


@dataclass
class UserProfileStore:
    """Persist each user's profile in a dedicated UTF-8 User.md file."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if user_id == "." or not user_id.strip() or any(
            part in user_id for part in ("..", "/", "\\", ":", "\x00")
        ):
            raise ValueError("Unsafe user ID")
        path = self.root_dir / user_id / "User.md"
        root = self.root_dir.resolve()
        # Reject aliases as well as paths that resolve outside the root.
        if path.resolve() != root / user_id / "User.md":
            raise ValueError("Unsafe profile path")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        try:
            return path.read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        pending = NamedTemporaryFile(dir=path.parent, delete=False)
        temporary_path = Path(pending.name)
        try:
            with pending:
                pending.write(data)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    def parse_profile(self, user_id: str) -> dict[str, ProfileFact]:
        return parse_profile(self.read_text(user_id))

    render_profile = staticmethod(render_profile)

    def upsert_profile_fields(
        self,
        user_id: str,
        updates: Mapping[str, str | tuple[str, float]],
        *,
        turn_index: int | None = None,
        min_confidence: float = 0.0,
    ) -> dict[str, ProfileFact]:
        facts = self.parse_profile(user_id)
        updated = upsert_profile_fields(
            facts, updates, turn_index=turn_index, min_confidence=min_confidence
        )
        if updated != facts:
            self.write_text(user_id, render_profile(updated))
        return updated

    def apply_decay(
        self, user_id: str, *, turn_index: int, max_age_turns: int | None = None
    ) -> dict[str, ProfileFact]:
        facts = self.parse_profile(user_id)
        remaining = apply_decay(facts, turn_index=turn_index, max_age_turns=max_age_turns)
        if remaining != facts:
            self.write_text(user_id, render_profile(remaining))
        return remaining

    decay_profile = apply_decay


_SELF = r"(?:mình|tôi|tớ|em)"
_QUESTION = re.compile(
    r"\b(?:phải không|đúng không|ở đâu|thế nào|là ai|gì|bao nhiêu|bạn có biết|"
    r"nhắc lại|có\b[^.!?]*\bkhông\s*[.!?]?$)\b",
    re.IGNORECASE,
)
_NOISE = re.compile(
    r"\b(?:câu đùa|đùa với|đùa rằng|đùa thôi|nói đùa|ví dụ cũ|"
    r"đi họp|đi công tác|tạm thời)\b",
    re.IGNORECASE,
)
_RETROSPECTIVE_NOISE = re.compile(r"\b(?:chỉ|vừa) (?:là |nói )?(?:câu đùa|đùa thôi)\b", re.I)
_CLAUSE_BREAK = re.compile(
    rf"\s*;\s*|,\s*(?=(?:{_SELF}|(?:bây )?giờ|hiện tại|hiện ở|chuyển sang|"
    rf"đổi sang|đang (?:ở|sống|làm|nuôi)|hãy trả lời|"
    rf"đồ uống yêu thích|món ăn yêu thích|nghề nghiệp|style trả lời)\b)"
    rf"|,\s*(?=[^,]+\b(?:chỉ )?là nơi\b)"
    rf"|\s+(?=(?:chứ không|thay vì|hơn là|nhưng (?:{_SELF}|thực ra|(?:bây )?giờ)|"
    rf"mà (?:giờ|là|sống|ở|làm|nuôi)|(?:bây )?giờ (?:{_SELF}|chuyển|đổi|đang)|"
    rf"và (?:{_SELF}|(?:đang )?(?:làm|ở|sống|nuôi)))\b)",
    re.IGNORECASE,
)
_LEAD = re.compile(
    rf"^(?:(?:và|nhưng|mà(?! là\b)|thực ra|từ tuần này|(?:bây )?giờ|hiện tại|"
    rf"{_SELF}|vẫn|đang|còn|cũng|có lẽ|hình như|có thể)\s+)+",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"^(?:chứ không|không(?: còn| phải)?|thay vì)\s+", re.IGNORECASE)
_CORRECTION = re.compile(
    r"^(?:chuyển sang|đổi sang|đổi thành|đổi qua|mà là)\s+", re.IGNORECASE
)
_CURRENT = re.compile(r"^(?:(?:mình|tôi|tớ|em)\s+)?(?:(?:bây )?giờ|hiện tại)\s+", re.IGNORECASE)
_INTRO = re.compile(
    r"^(?:(?:chào bạn|thứ (?:nhất|hai|ba|tư))\s*,\s*|"
    r"(?:dài hạn|[^:]*\bđính chính[^:]*)\s*:\s*|bạn nhớ là\s+)+",
    re.IGNORECASE,
)
_TAIL = re.compile(
    r"\s+(?:chứ không|dù trước đó|như cũ|trong giai đoạn này|nữa|nhé)\b.*", re.IGNORECASE
)
_STYLE_CUES = re.compile(
    r"\b(?:ngắn|gọn|dài|chi tiết|súc tích|rõ|đủ ý|tự nhiên|trang trọng|thân mật|"
    r"bullet|markdown|bảng|cấu trúc|ví dụ|trade-off|theo từng bước)\b",
    re.I,
)
_VALUE_PATTERNS = {
    "name": r"(?:tên(?: (?:của )?(?:mình|tôi|tớ|em))? (?:là )?|gọi mình là )(.+)",
    "location": r"(?:(?:hiện )?(?:sống |sinh sống |cư trú )?ở |"
                r"chuyển (?:đến|về) |(?:nơi ở|chỗ ở)(?: hiện tại)? (?:là |đã cập nhật từ ))(.+)",
    "profession": r"(?:làm (?:nghề )?|(?:nghề(?: nghiệp)?|công việc)(?: (?:của )?mình)?"
                  r"(?: hiện tại)?(?: thì)? (?:vẫn )?là )(.+)",
    "response_style": r"(?:(?:muốn |thích |ưu tiên |hãy )?(?:bạn )?(?:cách |style )?(?:câu )?"
                      r"(?:trả lời|giải thích|trình bày)\s+(?:(?:theo dạng|cũng vẫn giữ nguyên:)\s*)?)(.+)",
    "favorite_drink": r"(?:(?:đồ uống|thức uống) yêu thích(?: của mình)? (?:vẫn )?là |"
                      r"thích uống |yêu thích uống |uống )(.+)",
    "favorite_food": r"(?:(?:món ăn|món) yêu thích(?: của mình)? (?:vẫn )?là |"
                     r"thích ăn |yêu thích ăn )(.+)",
    "pet": r"(?:nuôi |(?:thú cưng|vật nuôi)(?: của mình)? (?:vẫn )?là )(.+)",
    "interests": r"(?:quan tâm(?: nhiều)? (?:(?:đến|tới) )?|thích )(.+)",
}
_VALUE_PATTERNS = {key: re.compile(pattern, re.IGNORECASE) for key, pattern in _VALUE_PATTERNS.items()}


def _match_field(clause: str) -> tuple[str | None, str]:
    clause = _LEAD.sub("", clause)
    for key, pattern in _VALUE_PATTERNS.items():
        match = pattern.fullmatch(clause)
        if match:
            return key, match[1]
    return None, clause


def _clean_value(key: str, value: str) -> str:
    value = _TAIL.sub("", value).strip(" ,.!?;:\"“”")
    if key == "location":
        value = re.split(r"\s+sang\s+", value, maxsplit=1, flags=re.I)[-1]
        locations = find_known_locations(value)
        if locations and locations[0][1] == 0:
            return locations[0][0]
        candidate = re.split(r",|\s+(?:để|từ|trong|vài|mỗi|cùng|với|vì)\s+", value, maxsplit=1)[0]
        return candidate if candidate[:1].isupper() else ""
    if key == "profession":
        if re.match(r"(?:việc|từ xa|với|tại|ở)\b", value, re.IGNORECASE):
            return ""
        value = re.split(r",|\s+(?:cho|tại|ở|với)\s+", value, maxsplit=1, flags=re.IGNORECASE)[0]
    if key in {"favorite_drink", "favorite_food"}:
        value = re.split(r"\s+(?:nhưng|vì|mỗi ngày|thay cho)\b", value, maxsplit=1, flags=re.IGNORECASE)[0]
    if key == "response_style":
        if not _STYLE_CUES.search(value):
            return ""
        value = re.sub(r"\bngắn(?!\s+gọn\b)\b", "ngắn gọn", value, flags=re.IGNORECASE)
    if key == "interests":
        value = re.split(
            r",?\s+và (?:cách (?:giải thích|trình bày)|(?:style |câu )?trả lời)\s+",
            value, maxsplit=1, flags=re.IGNORECASE,
        )[0]
    if key == "name":
        value = value.split(",", 1)[0]
    return value.strip(" ,.!?;:\"“”")


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract current Vietnamese profile facts and score tentative assertions lower."""
    updates: dict[str, tuple[str, float]] = {}
    pending_field = None
    for sentence in split_sentences(message):
        previous_field, pending_field = pending_field, None
        sentence = normalize_text(sentence)
        if sentence.endswith("?") or _QUESTION.search(sentence):
            continue
        if re.match(r"^(?:nếu\b(?![^,]*\bgiải thích,)|ví dụ\b|lúc đầu\b(?!.*\bnhưng thực ra\b))", sentence, re.I):
            continue
        if re.match(r"^lúc đầu\b", sentence, re.I):
            sentence = re.split(r"\bnhưng thực ra\b", sentence, maxsplit=1, flags=re.I)[-1].strip()
        if re.search(r"\b(?:ví dụ cũ|tạm thời)\b", sentence, re.I) or _RETROSPECTIVE_NOISE.search(sentence):
            continue
        for clause in _CLAUSE_BREAK.split(_INTRO.sub("", sentence)):
            clause = clause.strip(" ,.!?;:\"“”")
            if _NOISE.search(clause) or re.search(r"\bchỉ là nơi\b", clause, re.I):
                continue
            stripped = _LEAD.sub("", clause)
            negative = _NEGATION.match(stripped)
            if negative:
                previous_field, _ = _match_field(stripped[negative.end():])
                pending_field = previous_field
                continue
            correction = _CORRECTION.match(stripped)
            key, value = _match_field(stripped[correction.end():] if correction else stripped)
            if key is None and (correction or _CURRENT.match(clause)):
                key = previous_field
                value = re.sub(r"^là\s+", "", value, flags=re.I)
            if key is None:
                continue
            if _NEGATION.match(value):
                previous_field = pending_field = key
                continue
            value = _clean_value(key, value)
            if not value:
                continue
            confidence = 0.95
            if re.search(r"\b(?:có lẽ|hình như|có thể|chắc là)\b", clause, re.I):
                confidence = 0.5
            elif key in {"interests", "favorite_drink"} and re.search(
                r"\bvì\b|^(?:mình )?(?:vẫn )?uống\b", clause, re.I
            ):
                confidence = 0.55
            elif key == "response_style" and re.match(r"còn\b.*\bhơn$", value, re.I):
                confidence = 0.55
            if key not in updates or confidence >= updates[key][1]:
                updates[key] = value, confidence
            previous_field = key
            pending_field = None
    return updates


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Return the extracted values that meet the requested confidence threshold."""
    return {
        key: value for key, (value, confidence) in extract_profile_updates_with_confidence(message).items()
        if confidence >= min_confidence
    }


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Keep current profile facts and a bounded set of distinct context excerpts."""
    if max_items <= 0:
        return ""
    facts: dict[str, str] = {}
    notes: dict[str, str] = {}
    for message in messages:
        content = message["content"]
        if message["role"] == "summary":
            for line in content.splitlines():
                if line.startswith("- "):
                    label, _, value = line[2:].partition(": ")
                    if label in _FIELDS_BY_LABEL and value:
                        facts[_FIELDS_BY_LABEL[label]] = value
                    else:
                        note = line[2:].removeprefix("Ghi chú: ")
                        notes[note.casefold()] = note
            continue
        updates = {}
        replaced_values = []
        if message["role"] == "user":
            updates = extract_profile_updates(content, min_confidence=0.7)
            replaced_values = [
                facts[key] for key in updates if key in facts and facts[key] != updates[key]
            ]
            facts.update(updates)
        elif message["role"] == "assistant":
            replaced_values = list(facts.values())
        excerpts = 0
        for sentence in split_sentences(content):
            if updates and extract_profile_updates(sentence, min_confidence=0.7):
                continue
            if any(re.search(rf"(?<!\w){re.escape(value)}(?!\w)", sentence, re.I) for value in replaced_values):
                continue
            excerpt = sentence[:120].rsplit(" ", 1)[0] + "…" if len(sentence) > 120 else sentence
            notes.pop(excerpt.casefold(), None)
            notes[excerpt.casefold()] = excerpt
            if len(notes) > max_items:
                del notes[next(iter(notes))]
            excerpts += 1
            if excerpts >= max_items:
                break
    items = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in PROFILE_FIELDS if key in facts]
    available = max_items - len(items)
    if available > 0:
        items.extend(f"Ghi chú: {note}" for note in list(notes.values())[-available:])
    return "\n".join(f"- {item}" for item in items[:max_items])


class _ThreadMemory(TypedDict):
    messages: list[dict[str, str]]
    summary: str
    compactions: int


@dataclass
class CompactMemoryManager:
    """Keep recent turns verbatim and compact older turns per thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, _ThreadMemory] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        older_count = len(messages) - max(0, self.keep_messages)
        if older_count <= 0:
            return
        tokens = estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if tokens <= self.threshold_tokens:
            return
        previous = [{"role": "summary", "content": thread["summary"]}]
        thread["summary"] = summarize_messages(previous + messages[:older_count], max_items=len(PROFILE_FIELDS) + 3)
        thread["messages"] = messages[older_count:]
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [message.copy() for message in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return thread["compactions"] if thread is not None else 0
