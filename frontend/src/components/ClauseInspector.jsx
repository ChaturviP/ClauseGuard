import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronLeft, ChevronRight, Info, MousePointerClick } from "lucide-react";
import { RedFlagBadge, RiskBadge } from "./RiskBadge";
import { formatScore } from "../utils/documentModel";

function Section({ title, children, defaultOpen = true }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="acc">
      <button className="acc-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span>{title}</span>
        <ChevronDown size={16} className={open ? "rot" : ""} aria-hidden="true" />
      </button>
      {open && <div className="acc-body">{children}</div>}
    </section>
  );
}

const Missing = ({ children }) => <p className="muted">{children}</p>;

function List({ items }) {
  return <ul className="plain-list">{items.map((item, i) => <li key={`${i}-${item}`}>{item}</li>)}</ul>;
}

export default function ClauseInspector({
  clause, detailLoading, detailError, position, total, jumpOptions, onPrev, onNext, onJump, hasPrev, hasNext,
}) {
  if (!clause) {
    return (
      <div className="inspector-empty">
        <MousePointerClick size={22} aria-hidden="true" />
        <strong>Select a clause</strong>
        <p className="muted">Click any highlighted passage in the document to see what it means and how it could affect you.</p>
      </div>
    );
  }

  const analyzed = clause.analyzed;
  return (
    <div className="inspector-inner">
      <div className="inspector-nav">
        <button className="icon-btn" onClick={onPrev} disabled={!hasPrev} aria-label="Previous clause"><ChevronLeft size={18} /></button>
        <div className="inspector-pos">
          <strong>{clause.id}</strong>
          <span className="muted small">{position ? `${position} of ${total}` : "Outside the current filter"}</span>
        </div>
        <button className="icon-btn" onClick={onNext} disabled={!hasNext} aria-label="Next clause"><ChevronRight size={18} /></button>
      </div>

      <label className="jump">
        <span className="muted small">Go to clause</span>
        <select value={clause.id} onChange={(e) => onJump(e.target.value)}>
          {jumpOptions.map((c) => <option key={c.id} value={c.id}>{c.id}{c.heading ? ` – ${c.heading}` : ""}</option>)}
        </select>
      </label>

      <div className="inspector-body">
        <div className="chips">
          <RiskBadge risk={clause.risk} analyzed={analyzed} />
          {clause.redFlag && <RedFlagBadge />}
          {analyzed && clause.category && <span className="badge badge-neutral">{clause.category}</span>}
        </div>
        {(clause.heading || clause.section) && <h2 className="clause-heading">{clause.heading || clause.section}</h2>}
        {clause.page && <p className="muted small">Page {clause.page}</p>}

        {detailLoading && <p className="muted small" role="status">Loading full clause analysis…</p>}
        {detailError && <p className="field-error" role="alert">Could not load the detailed analysis: {detailError}</p>}

        <Section title="Original clause text">
          <p className="original">{clause.text}</p>
        </Section>

        {!analyzed ? (
          <div className="notice">
            <Info size={17} aria-hidden="true" />
            <div>
              <strong>Manual review required</strong>
              <p>This passage has no verified risk classification, so it is not shown as low, medium or high risk.</p>
              {clause.reviewReasons.length > 0 && <List items={clause.reviewReasons} />}
            </div>
          </div>
        ) : (
          <>
            <Section title="Summary">
              {clause.summary ? <p className="summary-line">{clause.summary}</p> : <Missing>No summary was returned for this clause.</Missing>}
            </Section>

            <Section title="Risk classification and score">
              <dl className="scores">
                <div><dt>Classification</dt><dd>{clause.risk} risk</dd></div>
                <div><dt>Risk model score</dt><dd>{formatScore(clause.riskScore)}</dd></div>
                <div><dt>Red-flag model score</dt><dd>{formatScore(clause.redFlagScore)}</dd></div>
                <div><dt>Category</dt><dd>{clause.category ?? "Not classified"}</dd></div>
              </dl>
              {clause.override?.reason && (
                <p className="small"><strong>Legal rule applied:</strong> {clause.override.reason}.</p>
              )}
              {(clause.riskSignals.length > 0 || clause.protectiveSignals.length > 0) && (
                <div className="small">
                  {clause.riskSignals.length > 0 && <><strong>Risk signals detected</strong><List items={clause.riskSignals} /></>}
                  {clause.protectiveSignals.length > 0 && <><strong>Protective signals detected</strong><List items={clause.protectiveSignals} /></>}
                </div>
              )}
              <p className="muted small">
                Scores are relative model outputs between 0 and 1. They are not probabilities that a clause is legally harmful.
              </p>
            </Section>

            <Section title="Plain-language explanation">
              {clause.explanation ? <p>{clause.explanation}</p> : <Missing>No explanation was returned for this clause.</Missing>}
            </Section>

            <Section title="Consumer implications">
              {clause.implications ? <p>{clause.implications}</p> : <Missing>No consumer implications were returned.</Missing>}
            </Section>

            <Section title="Potential red flags">
              {clause.redFlag && (
                <p className="flag-note"><AlertTriangle size={14} aria-hidden="true" /> The red-flag model marked this clause for attention.</p>
              )}
              {clause.watchouts.length > 0
                ? <List items={clause.watchouts} />
                : <Missing>No specific concerns were listed.</Missing>}
              {clause.unspecified.length > 0 && (
                <>
                  <h3 className="sub">Information the clause leaves unspecified</h3>
                  <List items={clause.unspecified} />
                </>
              )}
            </Section>

            {clause.simplified && (
              <Section title="Simplified version">
                <p>{clause.simplified}</p>
              </Section>
            )}
          </>
        )}

        <p className="disclaimer">AI-generated analysis is informational and not legal advice.</p>
      </div>
    </div>
  );
}
