
let socket;
let context;
let stream;
let source;
let recorder;
let silentOutput;
let nextPlaybackTime = 0;
let muted = false;

const el = id => document.getElementById(id);
const status = el("status");
let timer;

function showPeer(peer) {
    const languageName = code => code === "hi" ? "Hindi" : "English";
    const name = el("name").value.trim();
    el("peer").textContent = peer ? peer.name : "Waiting for a participant";
    el("avatar").textContent = Array.from(peer?.name || name)[0]?.toUpperCase() || "•";
    el("avatar").classList.toggle("live", Boolean(peer));
    const lines = [`Room ${el("room").value.trim()}`, `${name} (you) · ${languageName(el("language").value)}`];
    if (peer) lines.push(`${peer.name} · ${languageName(peer.language)}`);
    el("details").textContent = lines.join("\n");
    clearInterval(timer);
    el("timer").hidden = !peer;
    el("timer").textContent = "00:00";
    if (peer) {
        const start = Date.now();
        timer = setInterval(() => {
            const seconds = Math.floor((Date.now() - start) / 1000);
            el("timer").textContent = [Math.floor(seconds / 60), seconds % 60]
                .map(value => String(value).padStart(2, "0")).join(":");
        }, 1000);
    }
}

el("setup").onsubmit = async event => {
    event.preventDefault();
    if (socket || context) return;

    try {
        for (const field of el("setup").elements) field.disabled = true;
        status.textContent = "Connecting…";
        const room = encodeURIComponent(
            el("room").value.trim()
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

        const query = new URLSearchParams({language, name: el("name").value.trim(),
            gender: el("gender").value, presence: "true"});
        socket = new WebSocket(
            `${protocol}//${location.host}/ws/${room}?${query}`
);

        socket.binaryType = "arraybuffer";

        socket.onopen = () => {
            status.textContent = "Connected";
            el("setup").hidden = true;
            el("call").hidden = false;
            showPeer(null);
        };

       socket.onmessage = (event) => {

    if (!context) return;
    if (typeof event.data === "string") {
        const message = JSON.parse(event.data);
        if (message.type === "peer") showPeer(message.peer);
        return;
    }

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

        socket.onclose = event => {
            endCall();
            if (event.reason || event.code === 1006)
                status.textContent = event.reason || "Connection lost. Check your network and rejoin.";
        };

    } catch (error) {
        endCall();
        status.textContent = error.message;
    }
};

document.getElementById("mute").onclick = () => {
    muted = !muted;
    el("mute").setAttribute("aria-pressed", String(muted));

    stream?.getAudioTracks().forEach(track => {
        track.enabled = !muted;
    });

    document.getElementById("mute").textContent =
        muted ? "Unmute" : "Mute";
};

function endCall() {
    clearInterval(timer);
    el("timer").hidden = true;
    el("call").hidden = true;
    el("setup").hidden = false;
    for (const field of el("setup").elements) field.disabled = false;
    el("mute").setAttribute("aria-pressed", "false");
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
