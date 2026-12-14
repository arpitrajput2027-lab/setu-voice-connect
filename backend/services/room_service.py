import asyncio
from dataclasses import dataclass, field
from uuid import uuid4
from backend.services.vad_service import VADService
from fastapi import WebSocket


@dataclass
class Participant:

    websocket: WebSocket
    language: str

    vad: VADService = field(
    default_factory=VADService
    )

    speech_queue: asyncio.Queue = field(
    default_factory=lambda: asyncio.Queue(maxsize=3)
    )

    id: str = field(
        default_factory=lambda: str(uuid4())
    )

    send_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock
    )
    name: str = "Guest"
    gender: str = "male"
    presence: bool = False

    async def update_peer(self, peer):
        if self.presence:
            async with self.send_lock:
                await self.websocket.send_json({
                    "type": "peer",
                    "peer": {"name": peer.name, "language": peer.language} if peer else None,
                })

    async def send_audio(self, audio: bytes):

        async with self.send_lock:
            await self.websocket.send_bytes(audio)


class RoomManager:

    def __init__(self):
        self.rooms = {}

    def join(self, room_id, participant):

        participants = self.rooms.setdefault(
            room_id, []
        )

        if len(participants) >= 2:
            return False

        participants.append(participant)

        return True

    def get_peer(self, room_id, participant):

        for peer in self.rooms.get(room_id, []):

            if peer.id != participant.id:
                return peer

        return None

    def leave(self, room_id, participant):

        participants = self.rooms.get(room_id, [])

        if participant in participants:
            participants.remove(participant)

        if not participants:
            self.rooms.pop(room_id, None)


room_manager = RoomManager()
