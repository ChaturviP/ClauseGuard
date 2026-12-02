import { ArrowRight } from "lucide-react";
import { RedFlagBadge, RiskBadge } from "./RiskBadge";

const firstSentence = (text) => {
  const t = (text || "").replace(/\s+/g, " ").trim();
  return t.length > 140 ? `${t.slice(0, 140).trimEnd()}…` : t;
};

export default function RedFlagCard({ clause, onInspect }) {
  const reason = clause.explanation || clause.watchouts[0];
  return (
    <article className="flag-card">
      <div className="flag-top">
        <span className="clause-id">{clause.id}</span>
        <RedFlagBadge />
        <RiskBadge risk={clause.risk} />
        {clause.category && <span className="badge badge-neutral">{clause.category}</span>}
      </div>
      {clause.heading && <h3>{clause.heading}</h3>}
      <p className="flag-text">{firstSentence(clause.text)}</p>
      <p className="flag-reason">
        <strong>Why it was flagged: </strong>
        {reason
          ? firstSentence(reason)
          : "The red-flag model marked this clause. No written explanation was returned."}
      </p>
      <button className="btn btn-secondary" onClick={() => onInspect(clause)}>
        Inspect clause <ArrowRight size={14} aria-hidden="true" />
      </button>
    </article>
  );
}
