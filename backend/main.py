from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import numpy as np
import asyncio
from time import perf_counter
from backend.services.speech_worker import speech_worker

from backend.services.room_service import (
    Participant,
    room_manager
)

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent.parent


@app.websocket("/ws/{room_id}")
async def voice_call(
    ws: WebSocket,
    room_id: str,
    language: str = "hi"
):

    await ws.accept()

    if language not in {"hi", "en"}:
        await ws.close(code=1008)
        return

    participant = Participant(
        websocket=ws,
        language=language
    )

    if not room_manager.join(room_id, participant):
        await ws.close(code=1008)
        return

    print(
        f"Participant joined: {participant.id} | "
        f"Room: {room_id} | Language: {language}"
    )
    worker_task = asyncio.create_task(
    speech_worker(participant, room_id)
)

    try:

        while True:

            audio = await ws.receive_bytes()
            # Validate Float32 audio bytes
            if not audio or len(audio) % 4 != 0:
                continue

            # Convert incoming bytes into Float32 samples
            samples = np.frombuffer(audio, dtype="<f4")

            # Reject invalid audio values
            if not np.isfinite(samples).all():
                continue

            # Find the receiving participant
            peer = room_manager.get_peer(
                room_id,
                participant
            )

            # Detect completed speech segments
            segments = participant.vad.process(samples)

            for segment in segments:

                if peer is None:
                    continue

                duration = len(segment) / 16000

                print(
                    f"[VAD] Language: {participant.language} | "
                    f"Duration: {duration:.2f}s"
                )

                try:

                    participant.speech_queue.put_nowait(
                        (segment, perf_counter(), peer.id)
                    )

                    print(
                        f"[Queue] Pending segments: "
                        f"{participant.speech_queue.qsize()}"
                    )

                except asyncio.QueueFull:

                    print("[Queue] Full - segment dropped")

    except WebSocketDisconnect:
        pass

    except WebSocketDisconnect:
        pass

    finally:
        worker_task.cancel()

        try:
            await worker_task
        except asyncio.CancelledError:
            pass

        room_manager.leave(
            room_id,
            participant
        )

        print(
            f"Participant disconnected: "
            f"{participant.id}"
        )


app.mount(
    "/",
    StaticFiles(
        directory=BASE_DIR / "frontend",
        html=True
    ),
    name="frontend"
)