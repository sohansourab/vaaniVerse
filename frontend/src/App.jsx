import { useCallback, useEffect, useRef, useState } from 'react';
import { ask, getHealth, ingest } from './api.js';

const STARTERS = [
  { label: 'తెలుగు', text: 'నేను ఎవరు?' },
  { label: 'Tenglish', text: 'eruka ante emiti?' },
  { label: 'English', text: 'What is awareness?' },
];

const STAGES = [
  { id: 'uploading', label: 'Uploading PDF' },
  { id: 'reading', label: 'Reading pages and running OCR' },
  { id: 'chunking', label: 'Splitting text into passages' },
  { id: 'embedding', label: 'Creating embeddings' },
  { id: 'saving', label: 'Saving to the index' },
];

const SCRIPT_NAMES = {
  telugu: 'Telugu',
  roman: 'Roman script',
  mixed: 'Mixed script',
  unknown: 'Unknown script',
};

let nextId = 1;

function plural(count, word) {
  return `${count} ${word}${count === 1 ? '' : 's'}`;
}

function formatSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function Answer({ message }) {
  const [selected, setSelected] = useState(null);
  const citations = message.citations || [];
  const meta = message.metadata || {};

  const parts = message.content.split(/(\[\s*SOURCE\s+\d+\s*\]|\*\*[^*]+\*\*)/gi);

  return (
    <article className="message assistant">
      <div className="speaker"><span className="mini-mark" aria-hidden="true">వా</span> VāṇiVerse</div>
      <div className="answer-text" dir="auto">
        {parts.map((part, index) => {
          const source = part.match(/^\[\s*SOURCE\s+(\d+)\s*\]$/i);
          if (source) {
            const number = Number(source[1]);
            if (citations[number - 1]) {
              return (
                <button
                  key={index}
                  type="button"
                  className="inline-citation"
                  onClick={() => setSelected(selected === number - 1 ? null : number - 1)}
                  aria-label={`Show source ${number}`}
                >
                  {number}
                </button>
              );
            }
          }
          if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
            return <strong key={index}>{part.slice(2, -2)}</strong>;
          }
          return <span key={index}>{part}</span>;
        })}
      </div>

      {citations.length > 0 && (
        <div className="citations">
          <div className="pills">
            {citations.map((citation, index) => (
              <button
                type="button"
                key={`${citation.chunk_id}-${index}`}
                className={`pill citation ${selected === index ? 'active' : ''}`}
                aria-expanded={selected === index}
                onClick={() => setSelected(selected === index ? null : index)}
                title={`${citation.source} — page ${citation.page_number}`}
              >
                <span className="citation-number">{index + 1}</span>
                <span className="citation-name">{citation.source}</span>
                <span className="citation-page">p. {citation.page_number}</span>
              </button>
            ))}
          </div>
          {selected !== null && citations[selected] && (
            <blockquote className="excerpt">
              <div className="excerpt-title">
                [SOURCE {selected + 1}] {citations[selected].source} · page {citations[selected].page_number}
                {typeof citations[selected].score === 'number' && (
                  <> · similarity {citations[selected].score.toFixed(2)}</>
                )}
              </div>
              <p dir="auto">{citations[selected].text}</p>
            </blockquote>
          )}
        </div>
      )}

      <div className="pills metadata" aria-label="Answer details">
        <span className="pill">{plural(meta.chunks_count || 0, 'passage')}</span>
        {meta.script && <span className="pill">{SCRIPT_NAMES[meta.script] || meta.script}</span>}
        {meta.hybrid && <span className="pill">Hybrid search</span>}
        {meta.model && <span className="pill">{meta.model}</span>}
        {typeof meta.latency_ms === 'number' && (
          <span className="pill">
            {meta.latency_ms < 1000 ? `${Math.round(meta.latency_ms)} ms` : `${(meta.latency_ms / 1000).toFixed(1)} s`}
          </span>
        )}
        {meta.verification && (
          <span className={`pill ${meta.verification.passed ? 'good' : 'warn'}`}>
            {meta.verification.passed ? 'Citations verified' : 'Check citations'}
          </span>
        )}
        {meta.byok && <span className="pill">Your Groq key</span>}
      </div>
    </article>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [connection, setConnection] = useState('checking');
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [upload, setUpload] = useState(null);
  const [groqKey, setGroqKey] = useState('');
  const [accessKey, setAccessKey] = useState('');
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);
  const [filter, setFilter] = useState('');

  const fileInput = useRef(null);
  const questionInput = useRef(null);
  const endRef = useRef(null);
  const askingRef = useRef(false);
  const accessRef = useRef('');
  accessRef.current = accessKey.trim();

  const indexing = Boolean(upload && !upload.done && !upload.error);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await getHealth(accessRef.current);
      setHealth(data);
      setConnection('online');
      setFilter((current) => (current && !(data.sources || []).includes(current) ? '' : current));
    } catch {
      setConnection('offline');
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(refreshHealth, accessKey ? 400 : 0);
    return () => clearTimeout(timer);
  }, [refreshHealth, accessKey]);

  useEffect(() => {
    if (connection !== 'offline') return undefined;
    const timer = setInterval(refreshHealth, 10000);
    return () => clearInterval(timer);
  }, [connection, refreshHealth]);

  useEffect(() => {
    if (messages.length) endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, asking]);

  function chooseFile(candidate) {
    if (!candidate || indexing) return;
    if (!candidate.name.toLowerCase().endsWith('.pdf')) {
      setFile(null);
      setUpload({ error: 'Please choose a PDF file.' });
      return;
    }
    const limit = health?.max_upload_mb || 50;
    if (candidate.size > limit * 1024 * 1024) {
      setFile(null);
      setUpload({ error: `This file is larger than the ${limit} MB limit.` });
      return;
    }
    setFile(candidate);
    setUpload(null);
  }

  async function indexFile() {
    if (!file || indexing) return;
    setUpload({ stage: 'uploading', percent: 0 });
    try {
      const result = await ingest(file, accessRef.current, (stage, percent) => {
        setUpload((current) => {
          if (current?.done || current?.error) return current;
          // Ignore out-of-order polling updates.
          const previous = STAGES.findIndex((item) => item.id === current?.stage);
          const next = STAGES.findIndex((item) => item.id === stage);
          if (next < previous) return current;
          return { ...current, stage, ...(percent !== undefined ? { percent } : {}) };
        });
      });
      setUpload({ done: true, result });
      setFile(null);
      if (fileInput.current) fileInput.current.value = '';
      await refreshHealth();
    } catch (error) {
      setUpload({ error: error.message });
    }
  }

  async function send(text = question) {
    const value = text.trim();
    if (!value || askingRef.current) return;
    askingRef.current = true;
    setAsking(true);

    const history = [];
    for (let i = 0; i < messages.length - 1; i += 1) {
      if (messages[i].role === 'user' && messages[i + 1].role === 'assistant') {
        history.push(
          { role: 'user', content: messages[i].content.slice(0, 8000) },
          { role: 'assistant', content: messages[i + 1].content.slice(0, 8000) },
        );
      }
    }

    const userId = nextId++;
    setMessages((current) => [...current, { id: userId, role: 'user', content: value }]);
    setQuestion('');

    const payload = { question: value, history: history.slice(-8) };
    if (groqKey.trim()) payload.groq_api_key = groqKey.trim();
    if (filter) payload.filter_source = filter;

    try {
      const data = await ask(payload, accessRef.current);
      setMessages((current) => [
        ...current,
        {
          id: nextId++,
          role: 'assistant',
          content: data.answer,
          citations: data.citations,
          metadata: data.metadata,
        },
      ]);
      if (health?.sample_index_pending) refreshHealth();
    } catch (error) {
      setMessages((current) => [
        ...current,
        { id: nextId++, role: 'error', content: error.message, question: value },
      ]);
    } finally {
      askingRef.current = false;
      setAsking(false);
    }
  }

  const stageIndex = STAGES.findIndex((stage) => stage.id === upload?.stage);
  const sources = health?.sources || [];

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <span className="monogram" aria-hidden="true">వా</span>
          <div>
            <h1>VāṇiVerse</h1>
            <p>Telugu &amp; English PDF reading room</p>
          </div>
        </div>
        <div className={`connection ${connection}`} role="status">
          <span className="dot" />
          {connection === 'online' ? 'Connected' : connection === 'checking' ? 'Connecting…' : 'Server unavailable'}
        </div>
      </header>

      <div className="layout">
        <aside className="sidebar" aria-label="Documents and settings">
          <section className="card">
            <h2>Documents</h2>
            <p className="muted">Add a Telugu or English PDF. Scanned pages are read automatically with OCR.</p>

            <div
              className={`dropzone ${dragging ? 'dragging' : ''} ${indexing ? 'disabled' : ''}`}
              onDragOver={(event) => {
                event.preventDefault();
                if (!indexing) setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                chooseFile(event.dataTransfer.files?.[0]);
              }}
            >
              <input
                ref={fileInput}
                id="pdf-upload"
                type="file"
                accept="application/pdf,.pdf"
                disabled={indexing}
                onChange={(event) => {
                  chooseFile(event.target.files?.[0]);
                  event.target.value = '';
                }}
              />
              <label htmlFor="pdf-upload">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <path d="M14 2v6h6M12 18v-6M9 15l3-3 3 3" />
                </svg>
                {file ? (
                  <>
                    <strong className="file-name">{file.name}</strong>
                    <span>{formatSize(file.size)} · Choose another</span>
                  </>
                ) : (
                  <>
                    <strong>Drop a PDF here</strong>
                    <span>or click to browse</span>
                  </>
                )}
              </label>
            </div>

            <button type="button" className="primary full" disabled={!file || indexing} onClick={indexFile}>
              {indexing ? 'Indexing…' : 'Index PDF'}
            </button>

            {upload && (
              <div className="progress-panel" aria-live="polite">
                {upload.error ? (
                  <p className="error-text" role="alert">{upload.error}</p>
                ) : upload.done ? (
                  <div className="success">
                    <strong>
                      {upload.result.status === 'skipped_unchanged' ? 'Already indexed' : 'Indexing complete'}
                    </strong>
                    <span className="break">{upload.result.source}</span>
                    <span>{plural(upload.result.pages, 'page')} · {plural(upload.result.chunks_count, 'passage')}</span>
                  </div>
                ) : (
                  <>
                    <progress
                      max="100"
                      value={upload.stage === 'uploading'
                        ? Math.round((upload.percent || 0) * 0.2)
                        : [0, 25, 45, 60, 90][Math.max(stageIndex, 0)]}
                      aria-label="Indexing progress"
                    />
                    <ol className="steps">
                      {STAGES.map((stage, index) => (
                        <li key={stage.id} className={index < stageIndex ? 'complete' : index === stageIndex ? 'current' : ''}>
                          <span className="step-dot" aria-hidden="true">{index < stageIndex ? '✓' : ''}</span>
                          {stage.label}
                          {stage.id === 'uploading' && index === stageIndex && typeof upload.percent === 'number'
                            ? ` (${upload.percent}%)` : ''}
                        </li>
                      ))}
                    </ol>
                  </>
                )}
              </div>
            )}
          </section>

          <section className="card library">
            <div className="section-row">
              <h2>Library</h2>
              {health && <span className="count">{plural(health.total_vectors || 0, 'passage')}</span>}
            </div>
            {sources.length ? (
              <>
                <label className="sr-only" htmlFor="source-filter">Search within</label>
                <select id="source-filter" value={filter} onChange={(event) => setFilter(event.target.value)}>
                  <option value="">All documents</option>
                  {sources.map((source) => <option key={source} value={source}>{source}</option>)}
                </select>
                <ul className="source-list">
                  {sources.map((source) => (
                    <li key={source} title={source}>
                      <span className="pdf-tag" aria-hidden="true">PDF</span>
                      <span>{source}</span>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <p className="muted">
                {connection === 'offline'
                  ? 'The server may be starting up. Free servers can take a minute to wake.'
                  : 'No documents indexed yet.'}
              </p>
            )}
            {connection === 'online' && health && !health.embeddings_configured && (
              <p className="notice">The server needs embedding API credentials before it can index or search documents.</p>
            )}
          </section>

          <details className="card settings">
            <summary>
              Use your own Groq key
              {groqKey.trim() && <span className="key-active">Active</span>}
            </summary>
            <div className="settings-body">
              <p className="muted">
                Optional. Your key stays in this page’s memory and is sent only with your questions.
                Leave it empty to use the server’s key.
              </p>
              <label htmlFor="groq-key">Groq API key</label>
              <input
                id="groq-key"
                type="password"
                value={groqKey}
                onChange={(event) => setGroqKey(event.target.value)}
                placeholder="gsk_…"
                autoComplete="off"
                spellCheck="false"
              />
              {groqKey && (
                <button type="button" className="text-button" onClick={() => setGroqKey('')}>Clear key</button>
              )}
            </div>
          </details>

          {health?.auth_configured && (
            <details className="card settings">
              <summary>Server access key</summary>
              <div className="settings-body">
                <p className="muted">
                  {health.require_auth_for_all
                    ? 'This server requires an access key to upload documents and ask questions.'
                    : 'This server requires an access key to upload documents.'}
                </p>
                <label htmlFor="access-key">Access key</label>
                <input
                  id="access-key"
                  type="password"
                  value={accessKey}
                  onChange={(event) => setAccessKey(event.target.value)}
                  autoComplete="off"
                />
              </div>
            </details>
          )}
        </aside>

        <main className="workspace card">
          <div className="toolbar">
            <div>
              <h2>Conversation</h2>
              {filter && <span className="filter-note">Searching in {filter}</span>}
            </div>
            <button
              type="button"
              className="secondary"
              disabled={!messages.length || asking}
              onClick={() => setMessages([])}
            >
              Clear conversation
            </button>
          </div>

          <div className="conversation" aria-live="polite">
            {!messages.length && (
              <div className="welcome">
                <span className="welcome-mark" aria-hidden="true">వా</span>
                <h3>Read closely. Ask in your own words.</h3>
                <p>
                  Ask about your documents in Telugu, Tenglish, or English.
                  Every answer points back to the passages it came from.
                </p>
              </div>
            )}

            {messages.map((message) => {
              if (message.role === 'assistant') return <Answer key={message.id} message={message} />;
              if (message.role === 'error') {
                return (
                  <div className="message error" role="alert" key={message.id}>
                    <strong>Couldn’t answer this question</strong>
                    <p>{message.content}</p>
                    <button type="button" className="text-button" disabled={asking} onClick={() => send(message.question)}>
                      Try again
                    </button>
                  </div>
                );
              }
              return (
                <div className="message user" dir="auto" key={message.id}>{message.content}</div>
              );
            })}
            {asking && (
              <div className="message assistant pending" role="status">
                <span className="dots" aria-hidden="true"><i /><i /><i /></span>
                Searching your documents…
              </div>
            )}
            <div ref={endRef} />
          </div>

          <div className="composer-area">
            <div className="starters" aria-label="Starter questions">
              {STARTERS.map((starter) => (
                <button
                  type="button"
                  className="starter"
                  key={starter.label}
                  disabled={asking}
                  onClick={() => send(starter.text)}
                >
                  <span className="starter-label">{starter.label}</span>
                  <span>{starter.text}</span>
                </button>
              ))}
            </div>
            <form
              className="composer"
              onSubmit={(event) => {
                event.preventDefault();
                send();
              }}
            >
              <label className="sr-only" htmlFor="question">Your question</label>
              <textarea
                ref={questionInput}
                id="question"
                rows="1"
                maxLength="1000"
                dir="auto"
                placeholder="Ask about your documents…"
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    send();
                  }
                }}
              />
              <button type="submit" className="primary send" disabled={!question.trim() || asking}>
                {asking ? 'Asking…' : 'Ask'}
              </button>
            </form>
          </div>
        </main>
      </div>

      <footer>
        <a href="https://github.com/sohansourab/vaaniVerse" target="_blank" rel="noopener noreferrer">VāṇiVerse on GitHub</a>
        <span aria-hidden="true">•</span>
        <span>Your Groq key is used per request only.</span>
      </footer>
    </div>
  );
}
