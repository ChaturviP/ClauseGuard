import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { ArrowLeft, ListTree, PanelLeftClose, Search, X } from "lucide-react";
import { useDocument } from "../hooks/useDocument";
import { getClause } from "../services/api";
import { mapClause } from "../utils/documentModel";
import DocumentReader from "../components/DocumentReader";
import ClauseInspector from "../components/ClauseInspector";
import RiskLegend from "../components/RiskLegend";
import { ErrorState, LoadingState } from "../components/StateMessage";

const FILTERS = ["All", "High", "Medium", "Low", "Red flags", "Not analyzed"];

const matchesFilter = (clause, filter) => {
  if (filter === "All") return true;
  if (filter === "Red flags") return clause.redFlag;
  if (filter === "Not analyzed") return !clause.analyzed;
  return clause.risk === filter;
};

/** Overlays the dedicated clause endpoint's fields on the clause from the document payload. */
function mergeDetail(base, data) {
  if (!base || !data) return base;
  const m = mapClause(data.clause ?? data, 0);
  if (!m.hasAnalysis) return base;
  const keep = (a, b) => (b === "" || b == null || (Array.isArray(b) && !b.length) ? a : b);
  return {
    ...base,
    category: keep(base.category, m.category),
    summary: keep(base.summary, m.summary),
    explanation: keep(base.explanation, m.explanation),
    implications: keep(base.implications, m.implications),
    watchouts: keep(base.watchouts, m.watchouts),
    unspecified: keep(base.unspecified, m.unspecified),
    simplified: keep(base.simplified, m.simplified),
    riskScore: keep(base.riskScore, m.riskScore),
    redFlagScore: keep(base.redFlagScore, m.redFlagScore),
    override: keep(base.override, m.override),
    riskSignals: keep(base.riskSignals, m.riskSignals),
    protectiveSignals: keep(base.protectiveSignals, m.protectiveSignals),
  };
}

export default function DocumentView() {
  const { documentId } = useParams();
  const [params, setParams] = useSearchParams();
  const { raw, clauses, reading, loading, error, retry } = useDocument(documentId);

  const [filter, setFilter] = useState("All");
  const [query, setQuery] = useState("");
  const [outlineOpen, setOutlineOpen] = useState(true);
  const [detail, setDetail] = useState({ id: null, data: null, loading: false, error: "" });
  const scrollRef = useRef(null);

  const activeId = params.get("clause");
  const select = (id) => setParams({ clause: id }, { replace: true });

  const located = useMemo(
    () => (reading ? reading.segments.filter((s) => s.type === "clause").map((s) => s.clause) : []),
    [reading]
  );
  const navList = useMemo(() => located.filter((c) => matchesFilter(c, filter)), [located, filter]);
  const matchIds = useMemo(
    () => (filter === "All" ? null : new Set(navList.map((c) => c.id))),
    [filter, navList]
  );
  const base = clauses.find((c) => c.id === activeId) ?? null;

  const outline = useMemo(() => {
    const seen = new Map();
    located.forEach((c) => {
      const key = c.section || c.heading;
      if (key && !seen.has(key)) seen.set(key, c.id);
    });
    return [...seen];
  }, [located]);

  // Fetch the dedicated clause analysis whenever the selection changes.
  useEffect(() => {
    if (!activeId || !documentId) return;
    let cancelled = false;
    setDetail({ id: activeId, data: null, loading: true, error: "" });
    getClause(documentId, activeId)
      .then((data) => !cancelled && setDetail({ id: activeId, data, loading: false, error: "" }))
      .catch((err) => !cancelled && setDetail({ id: activeId, data: null, loading: false, error: err.message }));
    return () => { cancelled = true; };
  }, [documentId, activeId]);

  // Scroll the reader (not the page) so the selected clause sits near the top third.
  useEffect(() => {
    const box = scrollRef.current;
    if (!box || !activeId || !reading) return;
    const el = box.querySelector(`[data-clause-id="${CSS.escape(activeId)}"]`);
    if (!el) return;
    const top = el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - box.clientHeight / 3;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    box.scrollTo({ top: Math.max(0, top), behavior: calm ? "auto" : "smooth" });
  }, [activeId, reading]);

  if (loading) return <div className="page"><LoadingState>Loading the document…</LoadingState></div>;
  if (error || !raw) {
    return (
      <div className="page">
        <ErrorState title="Unable to load this document" onRetry={retry}>{error || "No document data was returned."}</ErrorState>
        <p><Link to="/">Back to upload</Link></p>
      </div>
    );
  }

  const clause = detail.id === activeId ? mergeDetail(base, detail.data) : base;
  const idx = navList.findIndex((c) => c.id === activeId);
  const order = base?.order ?? 0;
  const prev = idx > 0 ? navList[idx - 1] : idx === -1 ? [...navList].reverse().find((c) => c.order < order) : null;
  const next = idx !== -1 ? navList[idx + 1] : navList.find((c) => c.order > order);
  const title = raw.document?.metadata?.title || raw.document?.file_name || "Terms of Service";
  const activeSection = base ? base.section || base.heading : null;

  return (
    <div className={`viewer ${outlineOpen ? "" : "outline-closed"}`}>
      <aside className="outline" aria-label="Document outline">
        <div className="outline-head">
          {outlineOpen && <strong>Outline</strong>}
          <button className="icon-btn" onClick={() => setOutlineOpen(!outlineOpen)} aria-label={outlineOpen ? "Collapse outline" : "Expand outline"}>
            {outlineOpen ? <PanelLeftClose size={17} /> : <ListTree size={17} />}
          </button>
        </div>
        {outlineOpen && (
          outline.length ? (
            <ul>
              {outline.map(([name, firstId]) => (
                <li key={name}>
                  <button className={name === activeSection ? "is-current" : ""} onClick={() => select(firstId)} title={name}>{name}</button>
                </li>
              ))}
            </ul>
          ) : <p className="muted small pad">This document has no section information.</p>
        )}
      </aside>

      <section className="reader" aria-label="Document reader">
        <div className="reader-bar">
          <div className="reader-title">
            <Link to={`/overview/${encodeURIComponent(documentId)}`} className="back"><ArrowLeft size={15} aria-hidden="true" /> Overview</Link>
            <strong title={title}>{title}</strong>
          </div>
          <div className="reader-tools">
            <div className="search">
              <Search size={15} aria-hidden="true" />
              <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search the document" aria-label="Search the document" />
              {query && <button className="icon-btn" onClick={() => setQuery("")} aria-label="Clear search"><X size={14} /></button>}
            </div>
            <div className="chips" role="group" aria-label="Filter highlights by risk">
              {FILTERS.map((f) => (
                <button key={f} className={`chip ${filter === f ? "is-on" : ""}`} aria-pressed={filter === f} onClick={() => setFilter(f)}>{f}</button>
              ))}
            </div>
            <RiskLegend />
          </div>
        </div>

        <div className="reader-scroll" ref={scrollRef}>
          {raw.document_text
            ? <DocumentReader segments={reading.segments} activeId={activeId} matchIds={matchIds} onSelect={select} query={query.trim()} />
            : <p className="muted pad">The backend did not return the document text.</p>}

          {reading.unlocated.length > 0 && (
            <div className="unlocated">
              <strong>{reading.unlocated.length} clause{reading.unlocated.length > 1 ? "s" : ""} could not be matched to the text</strong>
              <p className="muted small">They are listed here so nothing is hidden. Open one to read its analysis.</p>
              <ul>
                {reading.unlocated.map((c) => (
                  <li key={c.id}><button onClick={() => select(c.id)}>{c.id}{c.heading ? ` – ${c.heading}` : ""}</button></li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </section>

      <aside className="inspector" aria-label="Clause inspector">
        <ClauseInspector
          clause={clause}
          detailLoading={detail.id === activeId && detail.loading}
          detailError={detail.id === activeId ? detail.error : ""}
          position={idx === -1 ? null : idx + 1}
          total={navList.length}
          jumpOptions={clauses}
          hasPrev={Boolean(prev)}
          hasNext={Boolean(next)}
          onPrev={() => prev && select(prev.id)}
          onNext={() => next && select(next.id)}
          onJump={select}
        />
      </aside>
    </div>
  );
}
