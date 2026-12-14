
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pathlib import Path

app = FastAPI()
rooms = {}

BASE_DIR = Path(__file__).resolve().parent.parent


@app.websocket("/ws/{room_id}")
async def voice_call(ws: WebSocket, room_id: str):
    await ws.accept()

    participants = rooms.setdefault(room_id, [])

    if len(participants) >= 2:
        await ws.close(code=1008)
        return

    participants.append(ws)

    try:
        while True:
            audio = await ws.receive_bytes()

            for peer in participants.copy():
                if peer != ws:
                    try:
                        await peer.send_bytes(audio)
                    except Exception:
                        pass

    except WebSocketDisconnect:
        pass

    finally:
        if ws in participants:
            participants.remove(ws)

        if not participants:
            rooms.pop(room_id, None)


app.mount(
    "/",
    StaticFiles(directory=BASE_DIR / "frontend", html=True),
    name="frontend"
)
