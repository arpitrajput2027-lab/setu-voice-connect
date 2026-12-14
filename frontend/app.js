
let socket;
let context;
let stream;
let source;
let recorder;
let silentOutput;
let nextPlaybackTime = 0;
let muted = false;

const status = document.getElementById("status");

document.getElementById("join").onclick = async () => {
    if (socket || context) return;

    try {
        const room = encodeURIComponent(
            document.getElementById("room").value
        );

        context = new AudioContext({
            sampleRate: 16000
        });

        await context.resume();

        stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
                channelCount: 1
            }
        });

        await context.audioWorklet.addModule("audio-worker.js");

        const protocol =
            location.protocol === "https:" ? "wss:" : "ws:";

        // Get participant's selected language
        const language = document.getElementById("language").value;

// Establish WebSocket with language information
        socket = new WebSocket(
    `${protocol}//${location.host}/ws/${room}?language=${encodeURIComponent(language)}`
);

        socket.binaryType = "arraybuffer";

        socket.onopen = () => {
            status.textContent = "Connected";
        };

       socket.onmessage = (event) => {

    if (!context) return;

    if (!(event.data instanceof ArrayBuffer)) return;

    if (event.data.byteLength % 2 !== 0) return;

    // Decode little-endian Int16 PCM
    const view = new DataView(event.data);

    const samples = new Float32Array(
        event.data.byteLength / 2
    );

    // Convert Int16 PCM to normalized Float32
    for (let i = 0; i < samples.length; i++) {

        samples[i] = view.getInt16(i * 2, true) / 32768;
    }

    // TTS output sample rate is 24000 Hz
    const buffer = context.createBuffer(
        1,
        samples.length,
        24000
    );

    buffer.copyToChannel(samples, 0);

    const player = context.createBufferSource();

    player.buffer = buffer;

    player.connect(context.destination);

    nextPlaybackTime = Math.max(
        nextPlaybackTime,
        context.currentTime + 0.06
    );

    player.start(nextPlaybackTime);

    nextPlaybackTime += buffer.duration;
};

        source = context.createMediaStreamSource(stream);

        recorder = new AudioWorkletNode(
            context, "audio-capture"
        );

        recorder.port.onmessage = (event) => {

    if (
        socket?.readyState === WebSocket.OPEN &&
        socket.bufferedAmount < 65536
    ) {

        if (muted) {

            // Send silence so VAD can complete speech
            const silence = new Float32Array(
                event.data.length
            );

            socket.send(silence.buffer);

        } else {

            socket.send(event.data.buffer);
        }
    }
};

        silentOutput = context.createGain();
        silentOutput.gain.value = 0;

        source.connect(recorder);
        recorder.connect(silentOutput);
        silentOutput.connect(context.destination);

        socket.onclose = () => {
            endCall();
        };

    } catch (error) {
        endCall();
        status.textContent = error.message;
    }
};

document.getElementById("mute").onclick = () => {
    muted = !muted;

    stream?.getAudioTracks().forEach(track => {
        track.enabled = !muted;
    });

    document.getElementById("mute").textContent =
        muted ? "Unmute" : "Mute";
};

function endCall() {
    if (socket) {
        socket.onclose = null;
        socket.close();
        socket = null;
    }

    stream?.getTracks().forEach(track => track.stop());

    recorder?.disconnect();
    source?.disconnect();
    silentOutput?.disconnect();

    if (context) {
        context.close();
        context = null;
    }

    stream = null;
    nextPlaybackTime = 0;
    muted = false;

    document.getElementById("mute").textContent = "Mute";
    status.textContent = "Disconnected";
}

document.getElementById("end").onclick = endCall;
