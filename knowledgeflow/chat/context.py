from __future__ import annotations

from knowledgeflow.chat.session import ChatSession
from knowledgeflow.config import load_config


def _role_label(role: str) -> str:
    return role.strip().capitalize() or "Message"


def build_context_query(session: ChatSession, new_message: str) -> str:
    """Builds a context-aware query by prepending recent conversation history."""

    if not session.messages:
        return new_message

    history_window = max(1, load_config().chat_history_window)
    history_messages = session.messages[-(history_window * 2) :]
    history_lines = ["Conversation history:"]
    for message in history_messages:
        history_lines.append(f"{_role_label(message.role)}: {message.content}")
    history_lines.append(f"Current question: {new_message}")
    return "\n".join(history_lines)
