const configured = import.meta.env.VITE_API_BASE_URL;
export const API_BASE_URL = (configured ?? 'http://localhost:8000').trim().replace(/\/+$/, '');

function errorMessage(data, status) {
  const detail = data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => item.msg || 'Invalid request').join(' ');
  }
  return `The server returned an error (${status}). Please try again.`;
}

function authHeaders(accessKey) {
  return accessKey ? { 'X-API-Key': accessKey } : {};
}

async function parse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    // A proxy or sleeping host may return a non-JSON response.
  }
  if (!response.ok) throw new Error(errorMessage(data, response.status));
  if (data === null) throw new Error('The server returned an unreadable response.');
  return data;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch {
    throw new Error('Could not reach the VāṇiVerse server. It may be waking up; please try again in a moment.');
  }
  return parse(response);
}

export function getHealth(accessKey = '') {
  return request('/api/health', { headers: authHeaders(accessKey) });
}

export function ask(payload, accessKey = '') {
  return request('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders(accessKey) },
    body: JSON.stringify(payload),
  });
}

function uploadId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

export function ingest(file, accessKey, onProgress) {
  const id = uploadId();
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let pollTimer = null;
    let stopped = false;

    const stop = () => {
      stopped = true;
      clearTimeout(pollTimer);
    };

    const poll = async () => {
      try {
        const data = await request(`/api/ingest/progress/${id}`, {
          headers: authHeaders(accessKey),
        });
        if (!stopped && data.stage !== 'done' && data.stage !== 'failed') {
          onProgress(data.stage);
        }
      } catch {
        // Progress polling is supplementary; the upload response is authoritative.
      }
      if (!stopped) pollTimer = setTimeout(poll, 700);
    };

    xhr.open('POST', `${API_BASE_URL}/api/ingest`);
    xhr.setRequestHeader('X-Upload-ID', id);
    if (accessKey) xhr.setRequestHeader('X-API-Key', accessKey);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress('uploading', Math.round((event.loaded / event.total) * 100));
      }
    };
    xhr.upload.onload = () => {
      if (!stopped) {
        onProgress('reading');
        pollTimer = setTimeout(poll, 300);
      }
    };
    xhr.onload = () => {
      stop();
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        // Handled below.
      }
      if (xhr.status >= 200 && xhr.status < 300 && data) {
        resolve(data);
      } else {
        reject(new Error(errorMessage(data, xhr.status)));
      }
    };
    xhr.onerror = () => {
      stop();
      reject(new Error('Could not reach the VāṇiVerse server. Check your connection and try again.'));
    };
    xhr.onabort = () => {
      stop();
      reject(new Error('The upload was cancelled.'));
    };

    const form = new FormData();
    form.append('file', file);
    onProgress('uploading', 0);
    xhr.send(form);
  });
}
