import React, { useCallback, useEffect, useRef, useState } from "react";
import { delay, request, setServerKey, uploadFiles } from "./api.js";
import SourceDrawer from "./SourceDrawer.jsx";
import ModelPull from "./ModelPull.jsx";
import VoiceInput from "./VoiceInput.jsx";
import logoSrc from "../public/logo.png";
import logoMotionSrc from "../public/animatedLogo.webp";

const STARTERS = [
  { label: "తెలుగు", text: "ఈ పత్రంలోని ముఖ్యమైన విషయాలు ఏమిటి?", lang: "te" },
  { label: "Tenglish", text: "Ee document lo mukhyamaina vishayalu emiti?" },
  { label: "English", text: "What are the main ideas in this document?" },
];

const STAGES = {
  uploading: "Uploading PDFs",
  queued: "Waiting to index",
  parsing: "Extracting text",
  chunking: "Splitting into passages",
  embedding: "Creating embeddings",
  saving: "Saving index",
  indexed: "Indexing",
  done: "Complete",
};

const SCRIPT_LABELS = {
  telugu: "Telugu",
  roman: "Latin script",
  mixed: "Mixed script",
  unknown: "Unknown script",
};

const LOGO_SRC = logoSrc;
const LOGO_MOTION_SRC = logoMotionSrc;

function BrandMark({ size = "brand", live = false }) {
  const className = size === "mini" ? "mini-mark" : "brand-mark";
  return (
    <span className={`${className}${live ? " is-live" : ""}`} aria-hidden="true">
      <img className="brand-logo" src={LOGO_SRC} alt="" draggable="false" />
      <span className="brand-logo-motion">
        <img src={LOGO_MOTION_SRC} alt="" draggable="false" />
      </span>
    </span>
  );
}

function Icon({ name, size = 18 }) {
  const paths = {
    book: <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5z" /><path d="M4 18.5A2.5 2.5 0 0 1 6.5 16H20" /></>,
    upload: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6M8 13h8M8 17h6" /></>,
    trash: <><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6M10 11v6M14 11v6" /></>,
    send: <><path d="M12 19V5M5 12l7-7 7 7" /></>,
    mic: <><rect x="9" y="2" width="6" height="12" rx="3" /><path d="M5 10a7 7 0 0 0 14 0M12 17v5" /></>,
    close: <path d="M18 6 6 18M6 6l12 12" />,
    menu: <path d="M4 6h16M4 12h16M4 18h16" />,
    panel: <><rect x="3" y="3" width="18" height="18" rx="2" /><path d="M15 3v18" /></>,
    plus: <path d="M12 5v14M5 12h14" />,
    refresh: <><path d="M20 11a8 8 0 1 0-2.3 5.7" /><path d="M20 4v7h-7" /></>,
  };
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {paths[name]}
    </svg>
  );
}

function AnswerText({ message, onCite }) {
  const content = message.content.replace(/\s+(\[\s*SOURCE\s+\d+\s*\])/gi, " $1");
  const parts = content.split(/(\[\s*SOURCE\s+\d+\s*\]|\*\*[^*]+\*\*)/gi);
  return (
    <div className="answer-text">
      {parts.map((part, i) => {
        const citation = part.match(/^\[\s*SOURCE\s+(\d+)\s*\]$/i);
        if (citation) {
          const source = message.sources?.find((s) => s.number === Number(citation[1]));
          if (source) {
            return (
              <button key={i} type="button" className="inline-citation"
                onClick={() => onCite(source)}
                aria-label={`Open source ${source.number}, ${source.source}, page ${source.page_number}`}>
                {source.number}
              </button>
            );
          }
        }
        if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
          return <strong key={i}>{part.slice(2, -2)}</strong>;
        }
        return <React.Fragment key={i}>{part}</React.Fragment>;
      })}
    </div>
  );
}

function readSavedWorkspace() {
  try {
    return localStorage.getItem("vaaniverse.workspace") || "";
  } catch {
    return "";
  }
}

export default function App() {
  const [workspaces, setWorkspaces] = useState([]);
  const [activeId, setActiveId] = useState("");
  const [documents, setDocuments] = useState([]);
  const [selected, setSelected] = useState([]);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [busy, setBusy] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [progress, setProgress] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [ollama, setOllama] = useState(null);
  const [model, setModel] = useState("");
  const [provider, setProvider] = useState("ollama");
  const [groqKey, setGroqKey] = useState("");
  const [source, setSource] = useState(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerVisited, setDrawerVisited] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [needsAuth, setNeedsAuth] = useState(false);
  const [authInput, setAuthInput] = useState("");
  const [authVersion, setAuthVersion] = useState(0);
  const [voiceActive, setVoiceActive] = useState(false);

  const fileInput = useRef(null);
  const composer = useRef(null);
  const endRef = useRef(null);
  const busyRef = useRef(false);

  const active = workspaces.find((w) => w.id === activeId);

  const report = useCallback((err) => {
    if (err.status === 401) setNeedsAuth(true);
    setError(err.message || String(err));
  }, []);

  function begin(kind) {
    if (busyRef.current) return false;
    busyRef.current = true;
    setBusy(kind);
    setError("");
    setNotice("");
    return true;
  }

  function finish() {
    busyRef.current = false;
    setBusy("");
  }

  const refreshOllama = useCallback(async () => {
    try {
      const status = await request("/ollama/status");
      setOllama(status);
      setModel((current) => {
        if (current && status.models.includes(current)) return current;
        if (status.models.includes(status.active_model)) return status.active_model;
        if (status.models.includes(status.default_model)) return status.default_model;
        return status.models[0] || "";
      });
    } catch (err) {
      setOllama({ reachable: false, models: [] });
      if (err.status === 401) setNeedsAuth(true);
    }
  }, []);

  const loadWorkspaces = useCallback(async () => {
    try {
      const { workspaces: list } = await request("/workspaces");
      setWorkspaces(list);
      setNeedsAuth(false);
      const saved = readSavedWorkspace();
      const initial = list.find((w) => w.id === saved) || list[0];
      if (initial) {
        const data = await request(`/workspaces/${initial.id}/documents`);
        setActiveId(initial.id);
        setDocuments(data.documents);
        setSelected(data.documents.map((d) => d.id));
      }
    } catch (err) {
      report(err);
    } finally {
      setLoaded(true);
    }
  }, [report]);

  useEffect(() => {
    loadWorkspaces();
    refreshOllama();
    const timer = setInterval(refreshOllama, 15000);
    return () => clearInterval(timer);
  }, [loadWorkspaces, refreshOllama]);

  useEffect(() => {
    try {
      if (activeId) localStorage.setItem("vaaniverse.workspace", activeId);
    } catch {
      // Storage may be unavailable; the current session still works.
    }
  }, [activeId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  async function refreshWorkspaceList() {
    const data = await request("/workspaces");
    setWorkspaces(data.workspaces);
  }

  async function switchWorkspace(wid) {
    if (wid === activeId || !begin("switching")) return;
    try {
      const data = await request(`/workspaces/${wid}/documents`);
      setActiveId(wid);
      setDocuments(data.documents);
      setSelected(data.documents.map((d) => d.id));
      setMessages([]);
      setDraft("");
      setSource(null);
      setDrawerOpen(false);
      setSidebarOpen(false);
    } catch (err) {
      report(err);
    } finally {
      finish();
    }
  }

  async function createWorkspace(event) {
    event.preventDefault();
    const name = newName.trim();
    if (!name || !begin("creating")) return;
    try {
      const workspace = await request("/workspaces", { method: "POST", body: { name } });
      setWorkspaces((list) => [...list, workspace]);
      setActiveId(workspace.id);
      setDocuments([]);
      setSelected([]);
      setMessages([]);
      setDraft("");
      setSource(null);
      setDrawerOpen(false);
      setNewName("");
      setCreating(false);
    } catch (err) {
      report(err);
    } finally {
      finish();
    }
  }

  async function handleUpload(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || !activeId || busyRef.current) return;
    if (!begin("uploading")) return;
    const wid = activeId;
    try {
      if (files.some((f) => !f.name.toLowerCase().endsWith(".pdf"))) {
        throw new Error("Only PDF files are supported.");
      }
      setProgress({ stage: "uploading", progress: 0 });
      let job = await uploadFiles(wid, files, (value) =>
        setProgress({ stage: "uploading", progress: value })
      );
      setProgress(job);
      let pollFailures = 0;
      while (job.status === "queued" || job.status === "running") {
        await delay(500);
        try {
          job = await request(`/workspaces/${wid}/jobs/${job.id}`);
          pollFailures = 0;
          setProgress(job);
        } catch (err) {
          pollFailures += 1;
          if (pollFailures >= 5 || err.status === 404) throw err;
        }
      }
      const data = await request(`/workspaces/${wid}/documents`);
      setDocuments(data.documents);
      const added = job.documents.map((d) => d.id);
      setSelected((current) => [...new Set([...current, ...added])]);
      await refreshWorkspaceList();

      if (job.errors.length) {
        setError(job.errors.map((e) => `${e.filename}: ${e.detail}`).join("\n"));
      }
      const notes = [];
      if (added.length) notes.push(`Indexed ${added.length} ${added.length === 1 ? "document" : "documents"}.`);
      if (job.duplicates.length) {
        notes.push(`${job.duplicates.length} duplicate ${job.duplicates.length === 1 ? "file was" : "files were"} already in this workspace.`);
      }
      setNotice(notes.join(" "));
    } catch (err) {
      report(err);
      try {
        const data = await request(`/workspaces/${wid}/documents`);
        setDocuments(data.documents);
        setSelected((current) => {
          const known = new Set(documents.map((d) => d.id));
          return data.documents
            .filter((d) => current.includes(d.id) || !known.has(d.id))
            .map((d) => d.id);
        });
      } catch {
        // Preserve the original error.
      }
    } finally {
      setProgress(null);
      if (fileInput.current) fileInput.current.value = "";
      finish();
    }
  }

  async function deleteDocument(doc) {
    if (!window.confirm(`Delete "${doc.filename}" from this workspace? This also clears the current conversation.`)) {
      return;
    }
    if (!begin("deleting")) return;
    try {
      await request(`/workspaces/${activeId}/documents/${doc.id}`, { method: "DELETE" });
      setDocuments((list) => list.filter((d) => d.id !== doc.id));
      setSelected((list) => list.filter((id) => id !== doc.id));
      setMessages([]);
      setSource(null);
      setDrawerOpen(false);
      await refreshWorkspaceList();
      setNotice(`Deleted ${doc.filename}.`);
    } catch (err) {
      report(err);
    } finally {
      finish();
    }
  }

  function openSource(item) {
    if (busyRef.current && busy === "saving") return;
    setSource({ ...item, openId: crypto.randomUUID() });
    setDrawerOpen(true);
    setDrawerVisited(true);
    setSidebarOpen(false);
  }

  const reportDrawerError = useCallback((err) => {
    if (err.status === 401) setNeedsAuth(true);
  }, []);

  function pageSaved(result) {
    setDocuments((list) => list.map((d) => d.id === result.doc_id ? result.document : d));
    const mark = (s) => (
      s && s.doc_id === result.doc_id && s.page_number === result.page_number
        ? { ...s, outdated: true }
        : s
    );
    setMessages((list) => list.map((m) => {
      if (m.role !== "assistant") return m;
      const affected = m.doc_ids?.includes(result.doc_id);
      return {
        ...m,
        sources: (m.sources || []).map(mark),
        outdated: m.outdated || affected,
      };
    }));
    setSource((current) => mark(current));
  }

  async function send(text = draft) {
    const question = text.trim();
    if (!question || !activeId || !selected.length || voiceActive || !begin("asking")) return;

    // Carry forward only exchanges grounded entirely in the current selection.
    const allowed = new Set(selected);
    const history = [];
    for (let i = 0; i < messages.length - 1; i += 1) {
      const user = messages[i];
      const assistant = messages[i + 1];
      if (
        user.role === "user" &&
        assistant.role === "assistant" &&
        !assistant.outdated &&
        assistant.doc_ids?.length &&
        assistant.doc_ids.every((id) => allowed.has(id))
      ) {
        history.push(
          { role: "user", content: user.content.slice(0, 8000) },
          { role: "assistant", content: assistant.content.slice(0, 8000) },
        );
      }
    }

    const userId = crypto.randomUUID();
    setMessages((list) => [...list, { id: userId, role: "user", content: question }]);
    setDraft("");
    try {
      const body = {
        question,
        doc_ids: selected,
        provider,
        history: history.slice(-8),
      };
      if (provider === "ollama" && model) body.model = model;
      if (groqKey.trim()) body.groq_api_key = groqKey.trim();
      const result = await request(`/workspaces/${activeId}/ask`, { method: "POST", body });
      setMessages((list) => [
        ...list,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: result.answer,
          sources: result.sources_used,
          script: result.query_script,
          count: result.total_chunks_retrieved,
          model: result.model,
          provider: result.provider,
          doc_ids: result.doc_ids,
        },
      ]);
    } catch (err) {
      setMessages((list) => [
        ...list,
        { id: crypto.randomUUID(), role: "error", content: err.message, question },
      ]);
      if (err.status === 401) setNeedsAuth(true);
    } finally {
      finish();
    }
  }

  function toggleDocument(id) {
    setSelected((list) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]));
  }

  function newConversation() {
    setMessages([]);
    setSource(null);
    setDrawerOpen(false);
    setError("");
    composer.current?.focus();
  }

  async function connect(event) {
    event.preventDefault();
    setServerKey(authInput);
    setAuthInput("");
    setError("");
    setAuthVersion((v) => v + 1);
    await loadWorkspaces();
    await refreshOllama();
  }

  const canAsk = Boolean(activeId && selected.length && !busy && !voiceActive);

  return (
    <div className={`app ${drawerOpen ? "with-drawer" : ""}`}>
      {sidebarOpen && <button className="scrim" aria-label="Close workspace panel" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`} aria-label="Workspace and documents">
        <div className="brand">
          <BrandMark live={busy === "asking" || voiceActive} />
          <div>
            <div className="brand-name">VāṇiVerse</div>
            <div className="brand-sub">Your private reading room</div>
          </div>
          <button className="icon-button mobile-only close-sidebar" aria-label="Close sidebar" onClick={() => setSidebarOpen(false)}>
            <Icon name="close" />
          </button>
        </div>

        <div className="sidebar-scroll">
          <section className="side-section">
            <div className="section-heading">
              <label htmlFor="workspace">Workspace</label>
              <button className="text-button" disabled={!!busy} onClick={() => setCreating((v) => !v)}>
                <Icon name="plus" size={15} /> New
              </button>
            </div>
            <select id="workspace" value={activeId} disabled={!!busy || !workspaces.length}
              onChange={(e) => switchWorkspace(e.target.value)}>
              {!workspaces.length && <option value="">No workspaces yet</option>}
              {workspaces.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
            </select>
            {creating && (
              <form className="create-form" onSubmit={createWorkspace}>
                <input autoFocus aria-label="Workspace name" placeholder="Workspace name" maxLength={120}
                  value={newName} onChange={(e) => setNewName(e.target.value)} />
                <div className="form-actions">
                  <button className="primary small" disabled={!newName.trim() || !!busy}>Create</button>
                  <button type="button" className="secondary small" onClick={() => setCreating(false)}>Cancel</button>
                </div>
              </form>
            )}
          </section>

          <section className="side-section">
            <div className="section-heading">
              <h2>Documents</h2>
              <span className="muted small-text">{selected.length}/{documents.length} selected</span>
            </div>
            <input ref={fileInput} type="file" accept=".pdf,application/pdf" multiple hidden
              aria-label="Upload PDF files"
              onChange={(e) => handleUpload(e.target.files)} />
            <button type="button" className={`upload-zone ${dragging ? "dragging" : ""}`}
              disabled={!activeId || !!busy}
              onClick={() => fileInput.current?.click()}
              onDragOver={(e) => { e.preventDefault(); if (activeId && !busy) setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleUpload(e.dataTransfer.files);
              }}>
              <Icon name="upload" size={21} />
              <strong>Upload PDFs</strong>
              <span>Drop files here or browse</span>
            </button>

            {progress && (
              <div className="progress" role="status" aria-live="polite">
                <div className="progress-label">
                  <span>{STAGES[progress.stage] || progress.stage}</span>
                  <span>{progress.progress}%</span>
                </div>
                <progress max="100" value={progress.progress} />
                {progress.current_file && <div className="progress-file">{progress.current_file}</div>}
              </div>
            )}

            {documents.length > 0 ? (
              <>
                <div className="selection-actions">
                  <button className="text-button" disabled={!!busy}
                    onClick={() => setSelected(documents.map((d) => d.id))}>Select all</button>
                  <button className="text-button" disabled={!!busy}
                    onClick={() => setSelected([])}>Clear selection</button>
                </div>
                <ul className="document-list">
                  {documents.map((doc) => (
                    <li key={doc.id} className={selected.includes(doc.id) ? "selected" : ""}>
                      <label>
                        <input type="checkbox" checked={selected.includes(doc.id)} disabled={!!busy}
                          onChange={() => toggleDocument(doc.id)} aria-label={`Select ${doc.filename}`} />
                        <span className="doc-info">
                          <span className="doc-name" title={doc.filename}>{doc.filename}</span>
                          <span className="doc-meta">
                            {doc.total_pages} {doc.total_pages === 1 ? "page" : "pages"} · {doc.total_chunks} {doc.total_chunks === 1 ? "passage" : "passages"}
                          </span>
                        </span>
                      </label>
                      <button className="icon-button" disabled={!!busy}
                        aria-label={`Review ${doc.filename}`} title={`View and review ${doc.filename}`}
                        onClick={() => openSource({
                          doc_id: doc.id, source: doc.filename, page_number: 1, initialTab: "review",
                        })}>
                        <Icon name="file" size={16} />
                      </button>
                      <button className="icon-button delete" disabled={!!busy}
                        aria-label={`Delete ${doc.filename}`} title={`Delete ${doc.filename}`}
                        onClick={() => deleteDocument(doc)}>
                        <Icon name="trash" size={16} />
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <p className="empty-docs">Documents you add will appear here.</p>
            )}
          </section>
        </div>

        <section className="model-settings" aria-label="Model settings">
          <div className="section-heading">
            <h2>Local model</h2>
            <button className="icon-button" onClick={refreshOllama} aria-label="Refresh Ollama status" title="Refresh Ollama status">
              <Icon name="refresh" size={15} />
            </button>
          </div>
          <div className="status" title={ollama?.base_url || undefined}>
            <span className={`dot ${(ollama?.available ?? ollama?.reachable) ? "online" : ""}`} />
            {ollama === null ? "Checking Ollama…" : (ollama.available ?? ollama.reachable) ? "Ollama connected" : "Ollama offline"}
          </div>
          <select aria-label="Ollama model" value={model} onChange={(e) => setModel(e.target.value)}
            disabled={!ollama?.models.length || !!busy}>
            {!ollama?.models.length && <option value="">No local models detected</option>}
            {ollama?.models.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
          <ModelPull
            available={Boolean(ollama?.available ?? ollama?.reachable)}
            onError={(err) => { if (err.status === 401) setNeedsAuth(true); }}
            onComplete={async (downloaded) => {
              await refreshOllama();
              setModel((current) => current || downloaded);
            }}
          />
          <details className="byok">
            <summary>Optional Groq fallback</summary>
            <label htmlFor="groq-key">Groq API key</label>
            <input id="groq-key" type="password" autoComplete="off" spellCheck="false"
              value={groqKey} onChange={(e) => {
                setGroqKey(e.target.value);
                if (!e.target.value.trim()) setProvider("ollama");
              }} placeholder="Enter your key" />
            <p>Kept only in this page's memory. Using Groq sends your question and retrieved passages to Groq.</p>
            <label htmlFor="provider">Answer provider</label>
            <select id="provider" value={provider} onChange={(e) => setProvider(e.target.value)}>
              <option value="ollama">Ollama, with Groq fallback if a key is set</option>
              <option value="groq" disabled={!groqKey.trim()}>Groq only</option>
            </select>
          </details>
        </section>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="topbar-title">
            <button className="icon-button mobile-only" aria-label="Open workspace panel" onClick={() => setSidebarOpen(true)}>
              <Icon name="menu" size={21} />
            </button>
            <div>
              <h1>{active?.name || "VāṇiVerse"}</h1>
              <p>{active ? `${selected.length} of ${documents.length} documents selected` : "Read, ask, and explore your documents"}</p>
            </div>
          </div>
          <div className="topbar-actions">
            {messages.length > 0 && (
              <button className="secondary small" disabled={!!busy} onClick={newConversation}>New chat</button>
            )}
            <button className="icon-button bordered" aria-label={drawerOpen ? "Hide source panel" : "Show source panel"}
              aria-expanded={drawerOpen} disabled={busy === "saving"}
              onClick={() => { setDrawerVisited(true); setDrawerOpen((v) => !v); }}>
              <Icon name="panel" />
            </button>
          </div>
        </header>

        {needsAuth && (
          <form className="auth-banner" onSubmit={connect}>
            <label htmlFor="server-key">Server API key</label>
            <input id="server-key" type="password" value={authInput} onChange={(e) => setAuthInput(e.target.value)} />
            <button className="primary small">Connect</button>
          </form>
        )}
        {error && (
          <div className="banner error" role="alert">
            <span>{error}</span>
            <button className="icon-button" aria-label="Dismiss error" onClick={() => setError("")}><Icon name="close" size={16} /></button>
          </div>
        )}
        {notice && (
          <div className="banner notice" role="status">
            <span>{notice}</span>
            <button className="icon-button" aria-label="Dismiss notification" onClick={() => setNotice("")}><Icon name="close" size={16} /></button>
          </div>
        )}

        <div className="conversation" aria-live="polite">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon"><Icon name="book" size={30} /></div>
              <div className="eyebrow">A quiet space for your documents</div>
              <h2>What would you like<br />to understand today?</h2>
              <p className="welcome-copy">
                Ask questions in Telugu, Tenglish, or English.<br />
                Every answer points back to the passages it came from.
              </p>

              {!loaded ? <p className="muted">Loading workspaces…</p> : !activeId ? (
                <form className="welcome-create" onSubmit={createWorkspace}>
                  <input aria-label="First workspace name" placeholder="Name your first workspace"
                    maxLength={120} value={newName} onChange={(e) => setNewName(e.target.value)} />
                  <button className="primary" disabled={!newName.trim() || !!busy}>Create workspace</button>
                </form>
              ) : documents.length === 0 ? (
                <button className="primary" disabled={!!busy} onClick={() => fileInput.current?.click()}>
                  <Icon name="upload" /> Add your first PDFs
                </button>
              ) : null}

              <div className="starters">
                {STARTERS.map((starter) => (
                  <button key={starter.label} type="button" className="starter" disabled={!canAsk}
                    onClick={() => send(starter.text)}>
                    <span className="starter-label">{starter.label}</span>
                    <span lang={starter.lang}>{starter.text}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message) => (
                <article key={message.id} className={`message ${message.role}`}>
                  {message.role === "user" ? (
                    <div className="user-bubble">{message.content}</div>
                  ) : message.role === "error" ? (
                    <div className="message-error" role="alert">
                      <p>{message.content}</p>
                      <button className="text-button" onClick={() => {
                        setDraft(message.question);
                        composer.current?.focus();
                      }}>Edit and retry question</button>
                    </div>
                  ) : (
                    <>
                      <div className="assistant-label"><BrandMark size="mini" /> VāṇiVerse</div>
                      <div className="assistant-card">
                        <AnswerText message={message} onCite={openSource} />
                        {message.sources.length > 0 && (
                          <div className="citations" aria-label="Sources">
                            {message.sources.map((s) => (
                              <button key={s.chunk_id} className="citation" onClick={() => openSource(s)}
                                title={s.source}>
                                <span className="citation-number">{s.number}</span>
                                <span className="citation-name">{s.source}</span>
                                <span>p. {s.page_number}</span>
                              </button>
                            ))}
                          </div>
                        )}
                        {message.outdated && (
                          <p className="viewer-note">A document used for this answer has since been edited. Ask again to use the updated text.</p>
                        )}
                        <div className="metadata">
                          <span>{SCRIPT_LABELS[message.script] || message.script}</span>
                          <span>{message.count} {message.count === 1 ? "chunk" : "chunks"} retrieved</span>
                          {message.model && <span>{message.provider === "groq" ? "Groq · " : ""}{message.model}</span>}
                        </div>
                      </div>
                    </>
                  )}
                </article>
              ))}
              {busy === "asking" && (
                <div className="thinking" role="status">
                  <BrandMark size="mini" live />
                  Reading your documents<span className="dots">…</span>
                </div>
              )}
              <div ref={endRef} />
            </div>
          )}
        </div>

        <div className="composer-wrap">
          <form className="composer" onSubmit={(e) => { e.preventDefault(); send(); }}>
            <textarea ref={composer} aria-label="Ask a question" rows={2} maxLength={1000}
              placeholder={
                !activeId ? "Create a workspace to begin…" :
                !documents.length ? "Upload a PDF to begin…" :
                !selected.length ? "Select at least one document…" :
                "Ask a question about your documents…"
              }
              value={draft} onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  if (canAsk) send();
                }
              }} />
            <div className="composer-bottom">
              <span className="composer-hint">
                {provider === "groq" ? "Using Groq" : groqKey.trim() ? "Local Ollama · Groq fallback enabled" : "Local Ollama"}
                <span className="keyboard-hint"> · Enter to send, Shift + Enter for a new line</span>
              </span>
              <div className="composer-buttons">
                <VoiceInput
                  key={activeId}
                  disabled={!!busy}
                  authVersion={authVersion}
                  onActivity={setVoiceActive}
                  onAuthError={() => setNeedsAuth(true)}
                  onTranscript={(text) => {
                    setDraft((current) => (current.trim() ? `${current.trimEnd()} ${text}` : text).slice(0, 1000));
                    composer.current?.focus();
                  }}
                />
                <button type="submit" className="send" aria-label="Send question" disabled={!canAsk || !draft.trim()}>
                  <Icon name="send" size={19} />
                </button>
              </div>
            </div>
          </form>
        </div>
      </main>

      {(drawerOpen || drawerVisited) && (
        <div className="drawer-shell" hidden={!drawerOpen}>
          <SourceDrawer
            key={activeId}
            wid={activeId}
            documents={documents}
            source={source}
            onClose={() => setDrawerOpen(false)}
            onError={reportDrawerError}
            onSaved={pageSaved}
            beginSave={() => begin("saving")}
            endSave={finish}
            busy={busy}
          />
        </div>
      )}
      <footer className="app-footer">vibe-coded by sohan with ♥</footer>
    </div>
  );
}
