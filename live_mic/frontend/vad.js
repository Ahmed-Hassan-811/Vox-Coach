/* VoxCoach — turn detection, in the browser.
 *
 * This is the same state machine that was written in Python for the WebRTC
 * version, moved to the client. Running it here means only COMPLETED
 * utterances cross the network: no audio streaming to the server, so no
 * WebRTC, no STUN, no TURN, and nothing to pay for.
 *
 * Energy-based rather than a neural VAD: nothing to download, microseconds
 * per frame, and a failure mode anyone can reason about — too sensitive or
 * not sensitive enough, adjustable with one number.
 *
 * Kept in its own file so it can be tested under Node without a browser.
 */
(function (root) {
  "use strict";

  function TurnDetector(opts) {
    opts = opts || {};
    this.silenceMs = opts.silenceMs || 900;      // quiet this long ends a turn
    this.minSpeechMs = opts.minSpeechMs || 350;  // shorter is a cough, not a sentence
    this.maxMs = opts.maxMs || 25000;            // hard cut, so a monologue is answered
    this.calibrateMs = opts.calibrateMs || 400;  // opening audio learns the room
    this.gateMultiple = opts.gateMultiple || 2.6;
    this.minFloor = opts.minFloor || 0.005;      // never gate below this, or hiss reads as speech
    this.reset(true);
  }

  TurnDetector.prototype.reset = function (full) {
    this.speechMs = 0;
    this.silenceRunMs = 0;
    this.started = false;
    this.elapsedMs = 0;
    if (full) {
      this.noise = null;
      this._calibMs = 0;
      this._calibSum = 0;
    }
  };

  Object.defineProperty(TurnDetector.prototype, "gate", {
    get: function () {
      if (this.noise === null) return this.minFloor;
      return Math.max(this.minFloor, this.noise * this.gateMultiple);
    },
  });

  /* Feed one measurement.
   *   level — RMS of the frame, normalised 0..1
   *   ms    — how long that frame covered
   * Returns one of: "calibrating" | "idle" | "speaking" | "end"
   * "end" means the caller should close off the recording and send it.
   */
  TurnDetector.prototype.feed = function (level, ms) {
    // Learn the room before judging anything as speech. A quiet room and a
    // ceiling fan differ by more than any fixed threshold can span.
    if (this.noise === null) {
      this._calibSum += level * ms;
      this._calibMs += ms;
      if (this._calibMs >= this.calibrateMs) {
        this.noise = this._calibSum / this._calibMs;
      }
      return "calibrating";
    }

    this.elapsedMs += ms;

    if (level >= this.gate) {
      this.speechMs += ms;
      this.silenceRunMs = 0;
      this.started = true;
    } else if (this.started) {
      this.silenceRunMs += ms;
    }

    var ended = this.started && this.silenceRunMs >= this.silenceMs;
    var tooLong = this.started && this.elapsedMs >= this.maxMs;

    if (ended || tooLong) {
      var longEnough = this.speechMs >= this.minSpeechMs;
      this.reset(false);
      // A cough resets without emitting, so nothing is sent for transcription.
      return longEnough ? "end" : "idle";
    }
    return this.started ? "speaking" : "idle";
  };

  /* RMS of a Web Audio time-domain byte buffer (0..255, centred on 128),
   * normalised to 0..1. Separate from feed() so it can be tested directly. */
  TurnDetector.rmsFromBytes = function (buf) {
    if (!buf || !buf.length) return 0;
    var acc = 0;
    for (var i = 0; i < buf.length; i++) {
      var v = (buf[i] - 128) / 128;
      acc += v * v;
    }
    return Math.sqrt(acc / buf.length);
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = TurnDetector;        // Node, for the tests
  } else {
    root.TurnDetector = TurnDetector;     // browser
  }
})(typeof self !== "undefined" ? self : this);