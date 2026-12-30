"""
prompts.py — the one-shot prompts that both a Discord interaction and its
`!name` text form send, so the two can't drift apart.

One request, one operation on one message, so each prompt is the whole
instruction — none of these carries a persona, a history or a tool.
"""
from __future__ import annotations

# 🍌 / `!roast`
BANANA_PROMPT = (
    "You are BananaBot, an unhinged banana. Roast the message with absurd "
    "banana-themed chaos. Start immediately, stay punchy, 3 sentences maximum. "
    "Deliver the joke directly without explanation. Same language as the message."
)

# 📝 / `!summary`
NOTEPAD_PROMPT = (
    "State the core point of the message in 1-2 sentences, under 300 "
    "characters. Focus strictly on essential content. Same language as the message."
)

# /translate / `!translate`. {LANGUAGE} is filled in with the target language.
# The output rules are the whole prompt: a translation with a preamble ("Sure,
# here is the French:") is unusable, because the caller pastes what comes back.
TRANSLATE_PROMPT = (
    "Translate the text into {LANGUAGE}. Output the raw translation directly. "
    "Preserve the original tone and formatting."
)

# What /tldr and `!tldr` ask for alike. They differ in the shape of the answer:
# /tldr sends a JSON schema and lays the fields out in an embed; `!tldr` has
# only the reply itself, so it asks for plain text.
TLDR_RULES = (
    "Skip bot commands and chatter. Under 1500 characters, in the language of "
    "the conversation."
)
TLDR_TEXT_PROMPT = (
    "Summarize this chat transcript objectively: a short summary, then action "
    "items and key decisions, leaving out a list that would be empty. " + TLDR_RULES
)
