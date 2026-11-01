"""
voice_receive.py — hearing a Discord voice channel.

discord.py sends voice but has no receive path, and the extension that used
to provide one predates DAVE: since March 2026 every voice channel is
end-to-end encrypted, and without DAVE decryption what comes off the socket
decodes to noise. Everything needed is already inside discord.py 2.7, so
this is the missing ~150 lines rather than another dependency:

  socket   discord.py's own SocketReader hands every UDP packet to listeners
           (VoiceConnectionState.add_socket_listener), on its reader thread.
  RTP      12-byte header, CSRCs, and a header extension whose 4-byte
           preamble is in the clear while its body is encrypted with the
           payload (the "rtpsize" modes).
  transport  aead_xchacha20_poly1305_rtpsize: the header is the AAD and the
           packet's last 4 bytes are the nonce counter — the exact inverse
           of VoiceClient._encrypt_aead_xchacha20_poly1305_rtpsize.
  DAVE     the connection's own davey.DaveSession, which discord.py keeps
           current through every MLS epoch, decrypts per sender.
  who      the voice websocket's SPEAKING (op 5) maps each SSRC to a user;
           ReceivingVoiceClient installs the websocket hook that reads it.
  Opus     decoded with PyAV's bundled libopus, one decoder per speaker,
           since Opus decoders are stateful.

The decoded audio (48 kHz mono float32, one 20 ms frame per packet) is
handed to a callback on the event loop.
"""
from __future__ import annotations

import asyncio
import struct
import threading
from typing import Any, Callable, NamedTuple

import discord
import numpy as np

from bananabot.log import get_logger

log = get_logger(__name__)

RATE = 48_000

# Voice websocket opcodes (discord.gateway.DiscordVoiceWebSocket).
_OP_SPEAKING = 5
_OP_CLIENT_DISCONNECT = 13

# Discord's three-byte Opus silence frame, sent when a speaker stops.
_OPUS_SILENCE = b"\xf8\xff\xfe"

AudioCallback = Callable[[int, np.ndarray], None]


class RtpPacket(NamedTuple):
    ssrc: int
    sequence: int
    header: bytes  # everything authenticated but not encrypted
    body: bytes  # ciphertext + 4-byte nonce counter
    extension_words: int  # encrypted header-extension length, in 32-bit words


def parse_rtp(packet: bytes) -> RtpPacket | None:
    """An RTP voice packet's parts, or None for RTCP, keepalives and junk."""
    if len(packet) < 12 or packet[0] >> 6 != 2:
        return None
    if 200 <= packet[1] <= 204:  # RTCP sender/receiver reports
        return None
    csrc_count = packet[0] & 0x0F
    has_extension = bool(packet[0] & 0x10)
    sequence, _timestamp, ssrc = struct.unpack_from(">HII", packet, 2)
    header_len = 12 + 4 * csrc_count
    extension_words = 0
    if has_extension:
        if len(packet) < header_len + 4:
            return None
        _profile, extension_words = struct.unpack_from(">HH", packet, header_len)
        header_len += 4
    if len(packet) < header_len + 4 + 16:  # nonce + Poly1305 tag at least
        return None
    return RtpPacket(ssrc, sequence, packet[:header_len], packet[header_len:], extension_words)


def decrypt_xchacha20_rtpsize(secret_key: bytes, rtp: RtpPacket) -> bytes:
    """The packet's payload (DAVE frame), with the encrypted extension body cut off."""
    import nacl.secret

    nonce = rtp.body[-4:] + bytes(20)
    plaintext = nacl.secret.Aead(secret_key).decrypt(rtp.body[:-4], rtp.header, nonce)
    return plaintext[rtp.extension_words * 4:]


class _Speaker:
    def __init__(self, user_id: int) -> None:
        import av

        self.user_id = user_id
        self.decoder = av.CodecContext.create("libopus", "r")
        self.decoder.sample_rate = RATE
        self.decoder.layout = "stereo"
        # libopus hands back packed stereo; downmixing through a resampler
        # rather than by hand is what keeps that from reading as twice as
        # many mono samples.
        self.mono = av.AudioResampler(format="fltp", layout="mono", rate=RATE)

    def decode(self, frame: bytes) -> np.ndarray | None:
        import av

        out = [
            mono.to_ndarray()[0]
            for decoded in self.decoder.decode(av.Packet(frame))
            for mono in self.mono.resample(decoded)
        ]
        return np.concatenate(out).astype(np.float32) if out else None


class ReceivingVoiceClient(discord.VoiceClient):
    """A VoiceClient that can also listen.

    Listening is opt-in (`start_listening`): until then this is an ordinary
    VoiceClient, and discord.py's socket reader stays paused because it has
    no listeners.
    """

    def __init__(self, client: discord.Client, channel: discord.abc.Connectable) -> None:
        self.ssrc_users: dict[int, int] = {}
        self._speakers: dict[int, _Speaker] = {}
        self._speakers_lock = threading.Lock()
        self._on_audio: AudioCallback | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._warned_mode = False
        # What happened to every packet since the last report: the first
        # thing to read when a live session hears nothing.
        self.stats: dict[str, int] = {}
        super().__init__(client, channel)

    def _count(self, what: str) -> None:
        self.stats[what] = self.stats.get(what, 0) + 1

    def take_stats(self) -> dict[str, int]:
        stats, self.stats = self.stats, {}
        return stats

    def create_connection_state(self) -> Any:
        from discord.voice_state import VoiceConnectionState

        return VoiceConnectionState(self, hook=self._ws_hook)

    async def _ws_hook(self, ws: Any, msg: dict) -> None:
        op, data = msg.get("op"), msg.get("d") or {}
        if op == _OP_SPEAKING and "ssrc" in data and "user_id" in data:
            self.ssrc_users[int(data["ssrc"])] = int(data["user_id"])
        elif op == _OP_CLIENT_DISCONNECT and "user_id" in data:
            gone = int(data["user_id"])
            for ssrc, user in list(self.ssrc_users.items()):
                if user == gone:
                    self.ssrc_users.pop(ssrc, None)
                    with self._speakers_lock:
                        self._speakers.pop(ssrc, None)

    # ── Listening ─────────────────────────────────────────────────────────

    @property
    def is_listening(self) -> bool:
        return self._on_audio is not None

    def start_listening(self, on_audio: AudioCallback) -> None:
        """Call `on_audio(user_id, pcm)` on the event loop for every frame heard."""
        self._loop = asyncio.get_running_loop()
        self._on_audio = on_audio
        self._connection.add_socket_listener(self._on_packet)

    def stop_listening(self) -> None:
        if self._on_audio is None:
            return
        self._on_audio = None
        try:
            self._connection.remove_socket_listener(self._on_packet)
        except Exception:
            pass
        with self._speakers_lock:
            self._speakers.clear()

    def _on_packet(self, packet: bytes) -> None:
        # discord.py's reader thread: never block, never raise.
        callback, loop = self._on_audio, self._loop
        if callback is None or loop is None:
            return
        rtp = parse_rtp(packet)
        if rtp is None:
            return
        self._count("packets")
        user_id = self.ssrc_users.get(rtp.ssrc)
        if user_id is None:
            self._count("unknown_speaker")
            return  # SPEAKING hasn't told us whose this is yet
        if self.mode != "aead_xchacha20_poly1305_rtpsize":
            if not self._warned_mode:
                self._warned_mode = True
                log.warning(f"Voice receive doesn't support encryption mode '{self.mode}'.")
            return
        try:
            frame = decrypt_xchacha20_rtpsize(bytes(self.secret_key), rtp)
        except Exception:
            self._count("transport_failed")
            return  # a stale key during a reconnect, or a packet not meant for us
        frame = self._dave_decrypt(user_id, frame)
        if not frame:
            self._count("dave_failed")
            return
        if frame == _OPUS_SILENCE:
            return
        with self._speakers_lock:
            speaker = self._speakers.get(rtp.ssrc)
            if speaker is None or speaker.user_id != user_id:
                speaker = self._speakers[rtp.ssrc] = _Speaker(user_id)
        try:
            pcm = speaker.decode(frame)
        except Exception:
            self._count("opus_failed")
            return
        if pcm is not None:
            self._count("decoded")
            loop.call_soon_threadsafe(callback, user_id, pcm)

    def _dave_decrypt(self, user_id: int, frame: bytes) -> bytes | None:
        state = self._connection
        session = getattr(state, "dave_session", None)
        if session is None or not getattr(state, "dave_protocol_version", 0):
            return frame
        import davey

        try:
            return bytes(session.decrypt(user_id, davey.MediaType.audio, frame))
        except Exception:
            # Mid-transition a sender may still be in the clear.
            try:
                if session.can_passthrough(user_id):
                    self._count("dave_passthrough")
                    return frame
            except Exception:
                pass
            return None

    async def disconnect(self, *, force: bool = False) -> None:
        self.stop_listening()
        await super().disconnect(force=force)
