"""In-memory coordinator for bounded, single-flight media scan sessions."""
import asyncio
import time
from uuid import uuid4


class ScanSessionError(Exception):
    def __init__(self, message: str, status_code: int = 409):
        super().__init__(message)
        self.status_code = status_code


_sessions: dict[str, dict] = {}
_active_session_id: str | None = None
_lock = asyncio.Lock()
_SESSION_TTL_SECONDS = 30 * 60


async def start_session(mode: str) -> str:
    global _active_session_id
    async with _lock:
        now = time.monotonic()
        for session_id, session in list(_sessions.items()):
            if not session["in_flight"] and now - session["last_seen"] > _SESSION_TTL_SECONDS:
                session["closed"] = True
                if _active_session_id == session_id:
                    _active_session_id = None
                del _sessions[session_id]
        if _active_session_id:
            active = _sessions.get(_active_session_id)
            if active and not active["closed"]:
                raise ScanSessionError("Một phiên Media Scanner khác đang chạy trên backend. Hãy chờ hoặc hủy phiên đó.")
        session_id = uuid4().hex
        _sessions[session_id] = {
            "mode": mode,
            "media_ids": set(),
            "in_flight": False,
            "closed": False,
            "close_requested": False,
            "last_seen": now,
        }
        _active_session_id = session_id
        return session_id


async def claim_request(session_id: str, mode: str, media_ids: list[str], max_items: int) -> None:
    global _active_session_id
    async with _lock:
        session = _sessions.get(session_id)
        if not session or session["closed"] or _active_session_id != session_id:
            raise ScanSessionError("Phiên quét không tồn tại hoặc đã kết thúc.", 409)
        if time.monotonic() - session["last_seen"] > _SESSION_TTL_SECONDS:
            session["closed"] = True
            if _active_session_id == session_id:
                _active_session_id = None
            del _sessions[session_id]
            raise ScanSessionError("Phiên quét đã hết hạn.", 409)
        if session["mode"] != mode:
            raise ScanSessionError("Không được trộn phiên quét ảnh và video.", 422)
        if session["in_flight"]:
            raise ScanSessionError("Phiên quét đang xử lý một media khác.", 409)
        unique_ids = set(media_ids)
        if len(unique_ids) != len(media_ids):
            raise ScanSessionError("Request chứa media ID trùng lặp.", 422)
        if mode == "video" and len(unique_ids) != 1:
            raise ScanSessionError("Mỗi phiên video chỉ được xử lý một video.", 422)
        if mode == "video" and len(session["media_ids"] | unique_ids) > 1:
            raise ScanSessionError("Mỗi phiên video chỉ được xử lý một video.", 422)
        if len(session["media_ids"] | unique_ids) > max_items:
            raise ScanSessionError(f"Phiên này vượt giới hạn {max_items} media.", 422)
        session["media_ids"].update(unique_ids)
        session["in_flight"] = True
        session["last_seen"] = time.monotonic()


async def release_request(session_id: str) -> None:
    global _active_session_id
    async with _lock:
        session = _sessions.get(session_id)
        if not session:
            return
        session["in_flight"] = False
        session["last_seen"] = time.monotonic()
        if session["close_requested"]:
            session["closed"] = True
            if _active_session_id == session_id:
                _active_session_id = None


async def finish_session(session_id: str) -> None:
    global _active_session_id
    async with _lock:
        session = _sessions.get(session_id)
        if not session:
            return
        session["last_seen"] = time.monotonic()
        if session["in_flight"]:
            session["close_requested"] = True
        else:
            session["closed"] = True
            if _active_session_id == session_id:
                _active_session_id = None
