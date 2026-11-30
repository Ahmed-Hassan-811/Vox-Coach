"""Live microphone component for VoxCoach.

WHY THIS EXISTS INSTEAD OF streamlit-webrtc
-------------------------------------------
The obvious route to a hands-free call on Streamlit is WebRTC, which streams
microphone audio to the server. Streamlit Community Cloud sits behind NAT, so
that stream only connects through a TURN relay — and every TURN provider,
Cloudflare's free allowance included, wants a payment card on file.

Nothing about the feature actually needs server-side audio streaming. The
only thing the server needs is a finished sentence. So the voice-activity
detection runs in the browser and this component posts one completed clip per
turn. No WebRTC, no STUN, no TURN, no card, and the heaviest dependencies in
the app (aiortc, PyAV, numpy) are not needed either.

This works because Streamlit grants `microphone` in the `allow` attribute of
the iframe it renders components into — without that, getUserMedia inside a
cross-origin iframe fails with NotAllowedError and no prompt is ever shown.

The frontend is plain HTML and JavaScript with no build step, so there is
nothing to compile and the files in `frontend/` are what actually runs.
"""

import os

import streamlit.components.v1 as components

_DIR = os.path.dirname(os.path.abspath(__file__))

_component = components.declare_component(
    "voxcoach_live_mic",
    path=os.path.join(_DIR, "frontend"),
)

# Shared with the Python-side tests. The browser gets these on every render,
# so turn timing is tuned in one place rather than in two languages.
DEFAULTS = {
    "silence_ms": 900,       # quiet this long after speech ends the turn
    "min_speech_ms": 350,    # shorter than this is a cough, not a sentence
    "max_ms": 25_000,        # hard cut, so a monologue still gets answered
    "calibrate_ms": 400,     # opening audio used to learn the room's noise floor
    "gate_multiple": 2.6,    # speech gate, as a multiple of the learned floor
    "min_floor": 0.005,      # never gate below this, or hiss reads as speech
}


def live_mic(turn_token=0, mute_seconds=0.0, reply_audio="",
             key="voxcoach_live_mic", **overrides):
    """Render the live microphone.

    Returns None, or a dict for one completed turn:
        {"audio": "<base64>", "mime": "audio/webm", "id": "<unique>"}

    `id` is unique per utterance, which is what lets the caller tell a new
    turn from the same value being replayed on a rerun — Streamlit hands back
    the last component value on every run, so without it one sentence would
    be transcribed and answered repeatedly.

    `turn_token` must be incremented once the caller has finished answering a
    turn. The component listens again only when it sees a new token, so one
    turn is in flight at a time.

    `reply_audio` is the coach's reply as base64, played INSIDE the component
    rather than by st.audio. Two reasons it belongs here:

      * Autoplay requires user activation, which browsers grant per document.
        In live mode the only click is "Start call", inside this iframe — it
        does not activate the parent page, so an autoplaying player out there
        can be refused outright and the user hears nothing at all.
      * The component gets the audio's real `ended` event, so it re-opens the
        mic exactly when the reply finishes instead of guessing.

    `mute_seconds` is the fallback for that second point: if playback never
    starts or never reports ending, the mic re-opens after this long anyway,
    so a failed clip cannot leave the call deaf.
    """
    args = dict(DEFAULTS)
    args.update(overrides)
    return _component(turn_token=turn_token, mute_seconds=mute_seconds,
                      reply_audio=reply_audio or "",
                      key=key, default=None, **args)