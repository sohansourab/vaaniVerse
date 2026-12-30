let serverKey = "";

export function setServerKey(value) {
  serverKey = value;
}

function headers(extra = {}) {
  return serverKey ? { ...extra, "X-API-Key": serverKey } : extra;
}

function errorFrom(data, status) {
  let message = `Request failed (${status}).`;
  if (!data && status >= 500) {
    message = status === 502 || status === 504
      ? "Answer generation failed or timed out. Try again."
      : "Cannot reach the local VāṇiVerse backend. Check that it is running.";
  } else if (typeof data?.detail === "string") {
    message = data.detail;
  } else if (Array.isArray(data?.detail)) {
    message = data.detail
      .map((item) => `${item.loc?.slice(-1)[0] || "request"}: ${item.msg}`)
      .join("; ");
  }
  const error = new Error(message);
  error.status = status;
  return error;
}

async function fetchApi(path, { method = "GET", body, signal, timeoutMs } = {}) {
  const budget = timeoutMs ?? (String(path).includes("/ask") ? 105000 : 20000);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), budget);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }
  try {
    return await fetch(`/api${path}`, {
      method,
      credentials: "include",
      headers: headers(body === undefined ? {} : { "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      if (signal?.aborted) throw err;
      throw new Error("Answer generation failed or timed out. Try again.");
    }
    throw new Error("Cannot reach the local VāṇiVerse backend. Check that it is running.");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

export async function request(path, { method = "GET", body, signal, timeoutMs } = {}) {
  const response = await fetchApi(path, { method, body, signal, timeoutMs });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw errorFrom(data, response.status);
  return data;
}

export async function requestBlob(path, { signal, timeoutMs } = {}) {
  const response = await fetchApi(path, { signal, timeoutMs });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw errorFrom(data, response.status);
  }
  return response.blob();
}

export async function fetchPagePngUrl(wid, docId, pageNum, signal) {
  const blob = await requestBlob(
    `/workspaces/${encodeURIComponent(wid)}/documents/${encodeURIComponent(docId)}/pages/${pageNum}?format=png`,
    { signal },
  );
  return URL.createObjectURL(blob);
}

export function uploadFiles(wid, files, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/workspaces/${wid}/documents?background=true`);
    xhr.withCredentials = true;
    for (const [key, value] of Object.entries(headers())) {
      xhr.setRequestHeader(key, value);
    }
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.round((event.loaded / event.total) * 100));
    };
    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        // Handled below as a request error.
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(errorFrom(data, xhr.status));
    };
    xhr.onerror = () => reject(new Error("Upload failed. Check that the local backend is running."));
    const form = new FormData();
    for (const file of files) form.append("files", file);
    xhr.send(form);
  });
}

export async function pullModel(model, onProgress, signal) {
  let response;
  try {
    response = await fetch("/api/ollama/pull", {
      method: "POST",
      credentials: "include",
      headers: headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ model }),
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error("Cannot reach the local VāṇiVerse backend. Check that it is running.");
  }
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw errorFrom(data, response.status);
  }
  if (!response.body) throw new Error("The server did not return download progress.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = false;

  function consume(line) {
    if (!line.trim()) return;
    let event;
    try {
      event = JSON.parse(line);
    } catch {
      throw new Error("The server returned invalid download progress.");
    }
    if (event.error) throw new Error(event.error);
    if (event.done || event.status === "success") done = true;
    onProgress(event);
  }

  try {
    while (true) {
      const { value, done: finished } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !finished });
      let index;
      while ((index = buffer.indexOf("\n")) !== -1) {
        consume(buffer.slice(0, index));
        buffer = buffer.slice(index + 1);
      }
      if (finished) break;
    }
    consume(buffer);
    if (!done) throw new Error("The download ended before completion.");
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export async function transcribeAudio(blob, language, signal) {
  const form = new FormData();
  const extension = blob.type.includes("wav") ? "wav" : blob.type.includes("mp4") ? "mp4" : "webm";
  form.append("file", blob, `recording.${extension}`);
  form.append("language", language);
  let response;
  try {
    response = await fetch("/api/transcribe", {
      method: "POST",
      credentials: "include",
      headers: headers(),
      body: form,
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error("Cannot reach the local VāṇiVerse backend. Check that it is running.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw errorFrom(data, response.status);
  return data;
}

export const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
