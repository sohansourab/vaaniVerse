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
    message = "Cannot reach the local VāṇiVerse backend. Check that it is running.";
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

export async function request(path, { method = "GET", body } = {}) {
  let response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: headers(body === undefined ? {} : { "Content-Type": "application/json" }),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error("Cannot reach the local VāṇiVerse backend. Check that it is running.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw errorFrom(data, response.status);
  return data;
}

export function uploadFiles(wid, files, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/workspaces/${wid}/documents?background=true`);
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

export const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
