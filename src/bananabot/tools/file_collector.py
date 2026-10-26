"""
tools/file_collector.py — Centralized draining of pending tool-generated files.
"""
from __future__ import annotations


def drain_all_pending_files() -> list[tuple[str, bytes]]:
    """Drain all pending file attachments produced by tools in the current context."""
    files: list[tuple[str, bytes]] = []

    try:
        from bananabot.tools.image_tools import take_pending as take_images

        for img in take_images():
            files.append((img.filename, img.data))
    except Exception:
        pass

    try:
        from bananabot.tools.sandbox_tools import take_pending as take_sandbox

        for sfile in take_sandbox():
            files.append((sfile.filename, sfile.data))
    except Exception:
        pass

    try:
        from bananabot.tools.knowledge_tools import take_pending as take_media

        for med in take_media():
            files.append((med.filename, med.data))
    except Exception:
        pass

    try:
        from bananabot.tools.music_tools import take_pending as take_music

        for trk in take_music():
            files.append((trk.filename, trk.data))
    except Exception:
        pass

    try:
        from bananabot.tools.speech_tools import take_pending as take_speech

        for sp in take_speech():
            files.append((sp.filename, sp.data))
    except Exception:
        pass

    return files
