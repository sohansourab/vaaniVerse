import React, { useEffect, useRef, useState } from "react";
import { request, transcribeAudio } from "./api.js";
import "./local-features.css";

const MAX_SECONDS = 120;

async function toWav(blob) {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  const OfflineContext = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!AudioContext || !OfflineContext) return blob;
  const context = new AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const length = Math.max(1, Math.ceil(Math.min(decoded.duration, MAX_SECONDS) * 16000));
    const offline = new OfflineContext(1, length, 16000);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const rendered = await offline.startRendering();
    const samples = rendered.getChannelData(0);
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const write = (offset, text) => {
      for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
    };
    write(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    write(8, "WAVE");
    write(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    write(36, "data");
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i += 1) {
      const sample = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  } finally {
    await context.close().catch(() => {});
  }
}

export default function VoiceInput({ disabled, authVersion, onTranscript, onActivity, onAuthError }) {
  const [status, setStatus] = useState(null);
  const [language, setLanguage] = useState("te");
  const [state, setState] = useState("idle");
  const [message, setMessage] = useState("");
  const mounted = useRef(false);
  const recorder = useRef(null);
  const stream = useRef(null);
  const timer = useRef(null);
  const controller = useRef(null);
  const callbacks = useRef({});
  callbacks.current = { onTranscript, onActivity, onAuthError };

  useEffect(() => {
    let cancelled = false;
    request("/asr/status")
      .then((data) => {
        if (cancelled) return;
        setStatus(data);
        if (data.available && data.default_language) {
          setLanguage((current) => data.languages?.includes(current) ? current : data.default_language);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setStatus({ available: false, reason: "Offline voice input is unavailable." });
        if (err.status === 401) callbacks.current.onAuthError?.(err);
      });
    return () => { cancelled = true; };
  }, [authVersion]);

  function release() {
    clearTimeout(timer.current);
    timer.current = null;
    stream.current?.getTracks().forEach((track) => track.stop());
    stream.current = null;
  }

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      controller.current?.abort();
      if (recorder.current && recorder.current.state !== "inactive") {
        recorder.current.onstop = null;
        recorder.current.stop();
      }
      recorder.current = null;
      release();
      callbacks.current.onActivity?.(false);
    };
  }, []);

  function update(next) {
    if (!mounted.current) return;
    setState(next);
    callbacks.current.onActivity?.(next !== "idle");
  }

  async function start() {
    setMessage("");
    update("requesting");
    try {
      const media = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!mounted.current) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.current = media;
      const types = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
      const mimeType = types.find((type) => window.MediaRecorder.isTypeSupported?.(type));
      const recording = new MediaRecorder(media, mimeType ? { mimeType } : undefined);
      const chunks = [];
      const selectedLanguage = language;
      recorder.current = recording;
      recording.ondataavailable = (event) => {
        if (event.data?.size) chunks.push(event.data);
      };
      recording.onerror = () => {
        recording.onstop = null;
        release();
        recorder.current = null;
        if (mounted.current) setMessage("Recording failed. Please try again.");
        update("idle");
      };
      recording.onstop = async () => {
        release();
        recorder.current = null;
        if (!mounted.current) return;
        update("transcribing");
        const abort = new AbortController();
        controller.current = abort;
        try {
          const blob = new Blob(chunks, { type: recording.mimeType || mimeType || "audio/webm" });
          if (!blob.size) throw new Error("No audio was recorded. Please try again.");
          let audio;
          try {
            audio = await toWav(blob);
          } catch {
            audio = blob;
          }
          if (!mounted.current || abort.signal.aborted) return;
          const result = await transcribeAudio(audio, selectedLanguage, abort.signal);
          if (!mounted.current) return;
          if (result.text?.trim()) callbacks.current.onTranscript?.(result.text.trim());
          else setMessage("No speech was detected. Please try again.");
        } catch (err) {
          if (mounted.current && err.name !== "AbortError") {
            setMessage(err.message || String(err));
            if (err.status === 401) callbacks.current.onAuthError?.(err);
            if (err.status === 503) {
              request("/asr/status").then((data) => { if (mounted.current) setStatus(data); }).catch(() => {});
            }
          }
        } finally {
          controller.current = null;
          update("idle");
        }
      };
      recording.start();
      update("recording");
      timer.current = setTimeout(stop, MAX_SECONDS * 1000);
    } catch (err) {
      release();
      if (mounted.current) {
        setMessage(
          err.name === "NotAllowedError"
            ? "Microphone access was denied. Allow access in your browser to record a question."
            : `Could not start recording: ${err.message || err}`
        );
      }
      update("idle");
    }
  }

  function stop() {
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
  }

  const supported = Boolean(
    typeof window !== "undefined" &&
    navigator.mediaDevices?.getUserMedia &&
    window.MediaRecorder
  );
  const languageAvailable = Boolean(status?.available && status.languages?.includes(language));
  let tooltip = "Record a question";
  if (!status) tooltip = "Checking offline voice input…";
  else if (!status.available) tooltip = status.reason || "Offline voice input is unavailable.";
  else if (!supported) tooltip = "This browser does not support microphone recording.";
  else if (!languageAvailable) tooltip = `The offline speech model for ${language} is not installed.`;
  else if (state === "recording") tooltip = "Stop recording and transcribe";
  else if (state === "transcribing") tooltip = "Transcribing locally…";

  return (
    <div className="voice-input">
      <select className="voice-language" aria-label="Speech language" value={language}
        disabled={disabled || state !== "idle"}
        onChange={(e) => { setLanguage(e.target.value); setMessage(""); }}>
        <option value="te">te</option>
        <option value="en">en</option>
      </select>
      <span className="voice-button-wrap" title={tooltip}>
        <button type="button" className={`icon-button voice-button ${state === "recording" ? "recording" : ""}`}
          aria-label={state === "recording" ? "Stop recording" : "Record question"}
          aria-pressed={state === "recording"} aria-description={tooltip}
          disabled={state !== "recording" && (disabled || !languageAvailable || !supported || state !== "idle")}
          onClick={state === "recording" ? stop : start}>
          {state === "recording" ? (
            <svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" /></svg>
          ) : (
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
              strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <rect x="9" y="2" width="6" height="12" rx="3" /><path d="M5 10a7 7 0 0 0 14 0M12 17v5" />
            </svg>
          )}
        </button>
      </span>
      {(state !== "idle" || message) && (
        <div className={`voice-message ${message ? "failed" : ""}`} role={message ? "alert" : "status"}>
          <span>{message || (state === "recording" ? "Recording… select stop when finished." :
            state === "requesting" ? "Waiting for microphone access…" : "Transcribing locally…")}</span>
          {message && <button type="button" className="text-button" onClick={() => setMessage("")}>Dismiss</button>}
        </div>
      )}
    </div>
  );
}
