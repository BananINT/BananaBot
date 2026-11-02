"""
server.py — PaddleOCR worker for BananaBot.

Runs inside the ocr container, so the bot's own image carries none of
Paddle's weight and updating one never means rebuilding the other.
Provides:
  - POST /ocr: the image's raw bytes as the body; returns {"text": "..."}.
    An image with no text in it is a 200 with "", unreadable bytes a 400.
  - POST /ocr/pdf[?max_chars=N]: the PDF's raw bytes as the body; streams
    one NDJSON line per page, {"page": 1, "text": "..."}, so a long scan
    shows progress instead of one silent wait. With max_chars it stops once
    that much text is out, since every page costs seconds of CPU.
  - GET /health: {"status": "ok", "ready": <models loaded>}.

No size limit of its own: the bot already enforces its configured
attachment limit before anything reaches here.
"""
from __future__ import annotations

import asyncio
import json
import logging

from aiohttp import web

import engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ocr_server")

PORT = 8000


async def handle_ocr(request: web.Request) -> web.Response:
    data = await request.read()
    if not data:
        return web.json_response({"error": "Empty body: send the image bytes."}, status=400)
    try:
        img_arr = await asyncio.to_thread(engine.decode, data)
    except Exception as exc:
        return web.json_response({"error": f"Unreadable image: {exc}"}, status=400)
    try:
        text = await asyncio.to_thread(engine.transcribe, img_arr)
    except Exception as exc:
        logger.exception("OCR failed")
        return web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)
    return web.json_response({"text": text})


async def handle_ocr_pdf(request: web.Request) -> web.StreamResponse:
    try:
        max_chars = int(request.query.get("max_chars", "0"))
    except ValueError:
        return web.json_response({"error": "max_chars must be an integer."}, status=400)
    data = await request.read()
    try:
        doc, page_count = await asyncio.to_thread(engine.open_pdf, data)
    except Exception as exc:
        return web.json_response({"error": f"Unreadable PDF: {exc}"}, status=400)

    resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
    total = 0
    try:
        await resp.prepare(request)
        for index in range(page_count):
            img_arr = await asyncio.to_thread(engine.render_page, doc, index)
            text = await asyncio.to_thread(engine.transcribe, img_arr)
            await resp.write((json.dumps({"page": index + 1, "text": text}) + "\n").encode())
            total += len(text)
            if max_chars > 0 and total >= max_chars:
                break
    except ConnectionResetError:
        return resp  # the client stopped listening; stop working for it
    except Exception:
        # Too late for an error status: the client keeps the pages it has.
        logger.exception("PDF OCR failed")
    finally:
        await asyncio.to_thread(engine.close_pdf, doc)
    await resp.write_eof()
    return resp


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "ready": engine.is_loaded()})


async def _warm_up(app: web.Application) -> None:
    """Load the models in the background so the first request doesn't pay for it."""

    async def load() -> None:
        try:
            await asyncio.to_thread(engine.get_engine)
            logger.info("PaddleOCR models loaded.")
        except Exception:
            logger.exception("Could not load PaddleOCR; requests will retry.")

    app["warm_up"] = asyncio.create_task(load())


def create_app() -> web.Application:
    # client_max_size=0: no body limit (see the module docstring).
    app = web.Application(client_max_size=0)
    app.router.add_post("/ocr", handle_ocr)
    app.router.add_post("/ocr/pdf", handle_ocr_pdf)
    app.router.add_get("/health", handle_health)
    return app


if __name__ == "__main__":
    app = create_app()
    app.on_startup.append(_warm_up)
    web.run_app(app, host="0.0.0.0", port=PORT, access_log=None)
