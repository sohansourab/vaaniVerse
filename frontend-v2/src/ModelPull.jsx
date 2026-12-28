import React, { useEffect, useRef, useState } from "react";
import { pullModel } from "./api.js";
import "./local-features.css";

export default function ModelPull({ available, onComplete, onError }) {
  const [name, setName] = useState("qwen3.5:4b");
  const [pulling, setPulling] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState("");
  const controller = useRef(null);

  useEffect(() => () => controller.current?.abort(), []);

  async function start(event) {
    event.preventDefault();
    const model = name.trim();
    if (!model || controller.current || !available) return;
    const abort = new AbortController();
    controller.current = abort;
    setPulling(true);
    setError("");
    setProgress({ status: "Starting download…", percent: null });
    const layers = new Map();
    try {
      await pullModel(model, (event) => {
        if (event.digest && event.total > 0) {
          layers.set(event.digest, {
            total: event.total,
            completed: Math.min(event.completed || 0, event.total),
          });
        }
        let total = 0;
        let completed = 0;
        for (const layer of layers.values()) {
          total += layer.total;
          completed += layer.completed;
        }
        setProgress({
          status: event.done ? `${model} is ready.` : event.status || "Downloading…",
          percent: event.done ? 100 : total ? Math.floor((completed / total) * 100) : null,
          done: Boolean(event.done),
        });
      }, abort.signal);
      await onComplete(model);
    } catch (err) {
      setProgress(null);
      if (err.name === "AbortError") {
        setProgress({ status: "Download cancelled." });
      } else {
        setError(err.message || String(err));
        if (err.status === 401) onError(err);
      }
    } finally {
      controller.current = null;
      setPulling(false);
    }
  }

  return (
    <form className="model-pull" onSubmit={start}>
      <label htmlFor="pull-model">Download a model</label>
      <div className="model-pull-row">
        <input id="pull-model" list="suggested-ollama-models" value={name}
          onChange={(e) => setName(e.target.value)} maxLength={200}
          placeholder="qwen3.5:4b" disabled={pulling} autoComplete="off" />
        <datalist id="suggested-ollama-models">
          <option value="qwen3.5:4b" />
          <option value="qwen2.5:7b" />
          <option value="gemma2:9b" />
        </datalist>
        {pulling ? (
          <button type="button" className="secondary small" onClick={() => controller.current?.abort()}>Cancel</button>
        ) : (
          <button type="submit" className="secondary small" disabled={!available || !name.trim()}>Pull model</button>
        )}
      </div>
      {progress && (
        <div className="pull-progress" role="status" aria-live="polite">
          <div className="progress-label">
            <span>{progress.status}</span>
            {progress.percent != null && <span>{progress.percent}%</span>}
          </div>
          {pulling && (
            progress.percent != null
              ? <progress max="100" value={progress.percent} aria-label="Model download progress" />
              : <progress aria-label="Model download progress" />
          )}
        </div>
      )}
      {error && <p className="local-feature-error" role="alert">{error}</p>}
    </form>
  );
}
