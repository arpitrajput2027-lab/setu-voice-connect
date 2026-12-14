import asyncio
import logging
from time import perf_counter

from backend.services.pipeline_service import process_speech
from backend.services.room_service import room_manager

logger = logging.getLogger(__name__)


async def speech_worker(participant, room_id):

    print(f"[Worker] Started: {participant.id[:8]}")

    try:
        while True:

            segment, queued_at, peer_id = (
                await participant.speech_queue.get()
            )

            try:

                peer = room_manager.get_peer(
                    room_id,
                    participant
                )

                # Ensure original recipient is still connected
                if not peer or peer.id != peer_id:
                    continue

                queue_delay = perf_counter() - queued_at

                print(
                    f"[Worker] {participant.language} "
                    f"-> {peer.language} | "
                    f"Queue delay: {queue_delay:.3f}s"
                )

                start = perf_counter()
                first_chunk = True

                # Execute actual AI pipeline
                async for chunk in process_speech(
                    segment,
                    participant.language,
                    peer.language,
                    speaker_gender=participant.gender,
                ):

                    # Check whether recipient is still connected
                    current_peer = room_manager.get_peer(
                        room_id,
                        participant
                    )

                    if not current_peer or current_peer.id != peer.id:
                        break

                    await peer.send_audio(chunk)

                    if first_chunk:

                        print(
                            f"[Worker] First audio sent: "
                            f"{perf_counter() - start:.3f}s"
                        )

                        first_chunk = False

            except Exception:
                logger.exception("[Worker] Processing failed")

            finally:
                participant.speech_queue.task_done()

    except asyncio.CancelledError:

        print(f"[Worker] Stopped: {participant.id[:8]}")
        raise
