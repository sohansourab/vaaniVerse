import React, { useEffect, useRef, useState } from "react";
import { fetchPagePngUrl, request } from "./api.js";
import "./source-drawer.css";

const WARNING_LABELS = {
  low_confidence: "Low confidence",
  garbled: "Garbled text",
  empty: "No text extracted",
};

function basePath(wid, docId) {
  return `/workspaces/${encodeURIComponent(wid)}/documents/${encodeURIComponent(docId)}/pages`;
}

function confidenceLabel(page) {
  if (page?.ocr_confidence == null) return null;
  return `${page.edited ? "Original OCR" : "OCR"} confidence ${Math.round(page.ocr_confidence * 100)}%`;
}

function QualityBadges({ page }) {
  if (!page) return null;
  return (
    <>
      {(page.warnings || []).map((warning) => (
        <span key={warning} className="quality-badge warning">{WARNING_LABELS[warning] || warning}</span>
      ))}
      {page.edited && <span className="quality-badge reviewed">Reviewed</span>}
    </>
  );
}

export default function SourceDrawer({
  wid, documents, source, onClose, onError, onSaved, beginSave, endSave, busy,
}) {
  const initialDoc = source?.doc_id || documents[0]?.id || "";
  const [docId, setDocId] = useState(initialDoc);
  const [pageNum, setPageNum] = useState(source?.page_number || 1);
  const [tab, setTab] = useState(source?.initialTab || "source");
  const [listing, setListing] = useState(null);
  const [listError, setListError] = useState("");
  const [view, setView] = useState(null);
  const [viewError, setViewError] = useState("");
  const [filter, setFilter] = useState("flagged");
  const [drafts, setDrafts] = useState({});
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");
  const [savedMessage, setSavedMessage] = useState("");
  const [zoom, setZoom] = useState(false);
  const [retry, setRetry] = useState(0);
  const autoReview = useRef(source?.initialTab === "review");
  const errorRef = useRef(onError);
  const contentRef = useRef(null);
  errorRef.current = onError;

  const document = documents.find((d) => d.id === docId);
  const citation = source && source.doc_id === docId && source.text ? source : null;
  const onCitedPage = Boolean(citation && citation.page_number === pageNum);
  const chunkId = onCitedPage ? citation.chunk_id : "";
  const viewKey = `${docId}:${pageNum}:${tab}:${chunkId}`;
  const draftKey = `${docId}:${pageNum}`;
  const draft = drafts[draftKey];

  useEffect(() => {
    if (!source) return;
    setDocId(source.doc_id);
    setPageNum(source.page_number || 1);
    setTab(source.initialTab || "source");
    autoReview.current = source.initialTab === "review";
    setSaveError("");
    setSavedMessage("");
    // The parent may update citation metadata after a save; only a new open resets the view.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source?.openId, source?.doc_id, source?.chunk_id]);

  useEffect(() => {
    if (!documents.some((d) => d.id === docId)) {
      setDocId(documents[0]?.id || "");
      setPageNum(1);
    }
  }, [documents, docId]);

  useEffect(() => {
    let cancelled = false;
    setListing(null);
    setListError("");
    if (!wid || !docId) return undefined;
    request(basePath(wid, docId))
      .then((data) => { if (!cancelled) setListing(data); })
      .catch((err) => {
        if (cancelled) return;
        setListError(err.message);
        if (err.status === 401) errorRef.current?.(err);
      });
    return () => { cancelled = true; };
  }, [wid, docId, retry]);

  useEffect(() => {
    let cancelled = false;
    let objectUrl = "";
    setView(null);
    setViewError("");
    if (!wid || !docId) return undefined;
    const params = new URLSearchParams();
    if (tab === "review") params.set("format", "text");
    else {
      params.set("format", "meta");
      if (chunkId) params.set("chunk_id", chunkId);
    }
    const query = params.toString();
    const pagePath = `${basePath(wid, docId)}/${pageNum}`;
    const metaPromise = request(`${pagePath}?${query}`);
    const imagePromise = tab === "source"
      ? fetchPagePngUrl(wid, docId, pageNum).then((url) => {
        objectUrl = url;
        if (cancelled) URL.revokeObjectURL(url);
        return url;
      })
      : Promise.resolve("");
    Promise.all([metaPromise, imagePromise])
      .then(([data, imageUrl]) => {
        if (cancelled) return;
        setView({ key: viewKey, data, imageUrl });
      })
      .catch((err) => {
        if (cancelled) return;
        setViewError(err.message);
        if (err.status === 401) errorRef.current?.(err);
      });
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [wid, docId, pageNum, tab, chunkId, viewKey, retry]);

  useEffect(() => {
    if (!autoReview.current || !listing || listing.doc_id !== docId || tab !== "review") return;
    autoReview.current = false;
    const first = listing.pages.find((p) => p.needs_review);
    if (first) setPageNum(first.page_number);
  }, [listing, docId, tab]);

  const current = view?.key === viewKey ? view.data : null;
  const pageImage = view?.key === viewKey ? view.imageUrl : "";
  const pages = listing?.doc_id === docId ? listing.pages : [];
  const total = listing?.doc_id === docId ? listing.total_pages : (document?.total_pages || 0);
  const flagged = pages.filter((p) => p.needs_review);
  const visiblePages = filter === "flagged" ? flagged : pages;

  function resetNotices() {
    setSaveError("");
    setSavedMessage("");
  }

  function goTo(number) {
    if (saving || number < 1 || (total && number > total)) return;
    setPageNum(number);
    resetNotices();
    if (contentRef.current) contentRef.current.scrollTop = 0;
  }

  function changeTab(next) {
    if (saving) return;
    setTab(next);
    resetNotices();
    if (next === "review" && filter === "flagged" && flagged.length) {
      const selected = pages.find((p) => p.page_number === pageNum);
      if (!selected?.needs_review && !drafts[`${docId}:${pageNum}`]) {
        setPageNum(flagged[0].page_number);
      }
    }
  }

  function changeDocument(next) {
    if (saving) return;
    setDocId(next);
    setPageNum(source?.doc_id === next ? source.page_number : 1);
    resetNotices();
  }

  function setDraft(value) {
    setDrafts((all) => {
      const next = { ...all };
      if (current && value === current.edit_text) delete next[draftKey];
      else next[draftKey] = value;
      return next;
    });
    resetNotices();
  }

  function discardDraft() {
    setDrafts((all) => {
      const next = { ...all };
      delete next[draftKey];
      return next;
    });
    resetNotices();
  }

  async function save() {
    if (!current || saving || !beginSave()) return;
    const text = draft !== undefined ? draft : current.edit_text;
    const savedDoc = docId;
    const savedPage = pageNum;
    setSaving(true);
    resetNotices();
    try {
      const result = await request(`${basePath(wid, savedDoc)}/${savedPage}`, {
        method: "PATCH",
        body: { text },
      });
      setView({ key: viewKey, data: result });
      setListing((old) => {
        if (!old || old.doc_id !== savedDoc) return old;
        const updated = old.pages.map((p) => {
          if (p.page_number !== savedPage) return p;
          const summary = { ...p };
          for (const key of Object.keys(p)) {
            if (key in result) summary[key] = result[key];
          }
          return summary;
        });
        return {
          ...old,
          pages: updated,
          flagged_count: updated.filter((p) => p.needs_review).length,
        };
      });
      setDrafts((all) => {
        const next = { ...all };
        delete next[`${savedDoc}:${savedPage}`];
        return next;
      });
      setSavedMessage(`Page ${savedPage} saved and re-indexed.`);
      onSaved(result);
    } catch (err) {
      setSaveError(err.message || String(err));
      if (err.status === 401) errorRef.current?.(err);
    } finally {
      setSaving(false);
      endSave();
    }
  }

  function tabKeys(event) {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const next = tab === "source" ? "review" : "source";
      changeTab(next);
      documentGlobalFocus(next);
    }
  }

  const editorText = draft !== undefined ? draft : (current?.edit_text ?? "");
  const citationChanged = Boolean(
    onCitedPage && current && citation &&
    (citation.outdated || !normalizeSpace(current.text).includes(normalizeSpace(citation.text)))
  );

  return (
    <aside className="drawer source-drawer" aria-label="Source viewer">
      <div className="drawer-header">
        <h2>Document</h2>
        <button className="icon-button" aria-label="Close source panel" onClick={onClose} disabled={saving}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            strokeWidth="1.7" strokeLinecap="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12" /></svg>
        </button>
      </div>

      <div className="drawer-tabs" role="tablist" aria-label="Document views" onKeyDown={tabKeys}>
        <button type="button" role="tab" id="tab-source" aria-controls="panel-source"
          aria-selected={tab === "source"} tabIndex={tab === "source" ? 0 : -1}
          disabled={saving} onClick={() => changeTab("source")}>Source Viewer</button>
        <button type="button" role="tab" id="tab-review" aria-controls="panel-review"
          aria-selected={tab === "review"} tabIndex={tab === "review" ? 0 : -1}
          disabled={saving} onClick={() => changeTab("review")}>
          OCR Review
          {listing?.doc_id === docId && listing.flagged_count > 0 && (
            <span className="tab-count">{listing.flagged_count}</span>
          )}
        </button>
      </div>

      {!docId ? (
        <div className="drawer-empty">
          <p>Add a PDF or select a citation in an answer to view its source.</p>
        </div>
      ) : (
        <div className="drawer-content viewer-content" ref={contentRef}>
          <label className="viewer-label" htmlFor="viewer-document">Document</label>
          <select id="viewer-document" value={docId} disabled={saving}
            onChange={(e) => changeDocument(e.target.value)}>
            {documents.map((d) => <option key={d.id} value={d.id}>{d.filename}</option>)}
          </select>

          {listError && (
            <div className="viewer-error" role="alert">
              {listError} <button className="text-button" onClick={() => setRetry((n) => n + 1)}>Retry</button>
            </div>
          )}

          {tab === "source" ? (
            <section id="panel-source" role="tabpanel" aria-labelledby="tab-source">
              <div className="page-navigation">
                <button type="button" className="secondary small" disabled={pageNum <= 1}
                  onClick={() => goTo(pageNum - 1)} aria-label="Previous page">‹ Previous</button>
                <span aria-live="polite">Page {pageNum}{total ? ` of ${total}` : ""}</span>
                <button type="button" className="secondary small" disabled={!total || pageNum >= total}
                  onClick={() => goTo(pageNum + 1)} aria-label="Next page">Next ›</button>
              </div>

              {citation && (
                <div className="cited-passage">
                  <div className="cited-heading">
                    <h3>Cited passage · Page {citation.page_number}</h3>
                    {!onCitedPage && (
                      <button type="button" className="text-button"
                        onClick={() => goTo(citation.page_number)}>Back to citation</button>
                    )}
                  </div>
                  <blockquote className="passage"><mark>{citation.text}</mark></blockquote>
                  {citationChanged && (
                    <p className="viewer-note">This page has been edited since this answer. Ask again to use the corrected text.</p>
                  )}
                </div>
              )}

              {viewError ? (
                <div className="viewer-error" role="alert">
                  {viewError} <button className="text-button" onClick={() => setRetry((n) => n + 1)}>Retry</button>
                </div>
              ) : !current ? (
                <div className="pdf-loading" role="status">Rendering page {pageNum}…</div>
              ) : (
                <>
                  <div className="pdf-toolbar">
                    <div className="quality-list">
                      {confidenceLabel(current) && <span className="quality-badge">{confidenceLabel(current)}</span>}
                      <QualityBadges page={current} />
                    </div>
                    <button type="button" className="text-button" onClick={() => setZoom((z) => !z)}>
                      {zoom ? "Fit to width" : "Zoom in"}
                    </button>
                  </div>
                  <div className={`pdf-frame ${zoom ? "zoomed" : ""}`}>
                    <div className="pdf-page">
                      <img src={pageImage} width={current.image_width} height={current.image_height}
                        alt={`${current.filename}, page ${current.page_number}`} />
                      {(current.highlights || []).map((rect, i) => (
                        <span key={i} className="pdf-highlight" aria-hidden="true"
                          style={{
                            left: `${rect.x * 100}%`,
                            top: `${rect.y * 100}%`,
                            width: `${rect.width * 100}%`,
                            height: `${rect.height * 100}%`,
                          }} />
                      ))}
                    </div>
                  </div>
                  {onCitedPage && !current.highlights?.length && (
                    <p className="viewer-note">The cited passage could not be located in the original page image. It is highlighted above.</p>
                  )}
                  <div className="viewer-footer">
                    <details className="extracted-text">
                      <summary>Extracted text</summary>
                      <p>{current.edit_text || "No text was extracted from this page."}</p>
                    </details>
                    <button type="button" className="text-button" onClick={() => {
                      setFilter("all");
                      setTab("review");
                      resetNotices();
                    }}>Edit this page</button>
                  </div>
                </>
              )}
            </section>
          ) : (
            <section id="panel-review" role="tabpanel" aria-labelledby="tab-review">
              <div className="review-filters" role="group" aria-label="Filter review pages">
                <button type="button" aria-pressed={filter === "flagged"}
                  onClick={() => setFilter("flagged")}>Needs review ({flagged.length})</button>
                <button type="button" aria-pressed={filter === "all"}
                  onClick={() => setFilter("all")}>All pages ({pages.length})</button>
              </div>

              {!listing && !listError && <p className="viewer-note" role="status">Loading pages…</p>}
              {listing && visiblePages.length === 0 && (
                <div className="review-empty">
                  <p>No pages need review in this document.</p>
                  <button type="button" className="text-button" onClick={() => setFilter("all")}>Show all pages</button>
                </div>
              )}
              {visiblePages.length > 0 && (
                <ul className="review-list" aria-label="Review pages">
                  {visiblePages.map((p) => (
                    <li key={p.page_number}>
                      <button type="button" className={p.page_number === pageNum ? "active" : ""}
                        aria-current={p.page_number === pageNum ? "page" : undefined}
                        disabled={saving} onClick={() => goTo(p.page_number)}>
                        <span className="review-page">
                          <strong>Page {p.page_number}</strong>
                          <span>{p.char_count} characters · {p.ocr_used ? "OCR" : "PDF text"}</span>
                        </span>
                        <span className="quality-list">
                          <QualityBadges page={p} />
                          {drafts[`${docId}:${p.page_number}`] !== undefined && (
                            <span className="quality-badge">Unsaved</span>
                          )}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}

              <div className="review-editor">
                <div className="review-editor-heading">
                  <label htmlFor="ocr-page-text">Page {pageNum} text</label>
                  <button type="button" className="text-button" disabled={saving}
                    onClick={() => changeTab("source")}>View original page</button>
                </div>
                {viewError ? (
                  <div className="viewer-error" role="alert">
                    {viewError} <button className="text-button" onClick={() => setRetry((n) => n + 1)}>Retry</button>
                  </div>
                ) : !current ? (
                  <p className="viewer-note" role="status">Loading page text…</p>
                ) : (
                  <>
                    <div className="quality-list">
                      {confidenceLabel(current) && <span className="quality-badge">{confidenceLabel(current)}</span>}
                      <QualityBadges page={current} />
                    </div>
                    <textarea id="ocr-page-text" value={editorText} maxLength={100000}
                      disabled={saving} onChange={(e) => setDraft(e.target.value)}
                      rows={12} spellCheck={false} />
                    {!editorText.trim() && (
                      <p className="viewer-note">Saving an empty page removes its passages from search.</p>
                    )}
                    {saveError && <div className="viewer-error" role="alert">{saveError}</div>}
                    {savedMessage && <div className="viewer-success" role="status">{savedMessage}</div>}
                    <div className="review-actions">
                      <button type="button" className="primary small" onClick={save}
                        disabled={saving || !!busy || (draft === undefined && !current.needs_review)}>
                        {saving ? "Saving & re-indexing…" : "Save & Re-index"}
                      </button>
                      {draft !== undefined && (
                        <button type="button" className="secondary small" disabled={saving}
                          onClick={discardDraft}>Discard changes</button>
                      )}
                    </div>
                  </>
                )}
              </div>
            </section>
          )}
        </div>
      )}
    </aside>
  );
}

function normalizeSpace(value) {
  return (value || "").replace(/\s+/g, " ").trim();
}

function documentGlobalFocus(tab) {
  globalThis.document.getElementById(tab === "source" ? "tab-source" : "tab-review")?.focus();
}
