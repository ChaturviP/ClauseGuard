import { AlertTriangle, CheckCircle2, AlertCircle, FileText, Flag } from "lucide-react";

function Stat({ label, value, note, icon, tone }) {
  return (
    <div className={`stat stat-${tone ?? "default"}`}>
      <div className="stat-head">
        <span>{label}</span>
        <span className="stat-icon">{icon}</span>
      </div>
      <strong>{value}</strong>
      {note && <span className="muted small">{note}</span>}
    </div>
  );
}

export default function RiskSummary({ stats }) {
  const { dist, analyzed, total, notAnalyzed, redFlags, distTotal } = stats;
  const highShare = distTotal ? Math.round((dist.High / distTotal) * 100) : 0;
  const leading = ["High", "Medium", "Low"].reduce((a, b) => (dist[b] > dist[a] ? b : a), "Low");

  return (
    <section aria-labelledby="summary-title" className="block">
      <h2 id="summary-title" className="block-title">Risk summary</h2>

      <div className="overall">
        <div>
          <span className="muted small">Overall profile (derived from clause results)</span>
          <p className="overall-line">
            {distTotal
              ? `${highShare}% of analyzed clauses are classified high risk`
              : "No clauses were classified"}
          </p>
          {distTotal > 0 && (
            <span className="muted small">Most common classification: {leading} risk</span>
          )}
        </div>
        <div className="stackbar" role="img" aria-label={`High ${dist.High}, medium ${dist.Medium}, low ${dist.Low}`}>
          {distTotal > 0 && (
            <>
              <span className="seg-high" style={{ flexGrow: dist.High }} />
              <span className="seg-medium" style={{ flexGrow: dist.Medium }} />
              <span className="seg-low" style={{ flexGrow: dist.Low }} />
            </>
          )}
        </div>
      </div>

      <div className="stats">
        <Stat label="Clauses analyzed" value={analyzed} note={`${total} extracted, ${notAnalyzed} not analyzed`} icon={<FileText size={16} />} />
        <Stat label="High risk" value={dist.High} tone="high" icon={<AlertTriangle size={16} />} />
        <Stat label="Medium risk" value={dist.Medium} tone="medium" icon={<AlertCircle size={16} />} />
        <Stat label="Low risk" value={dist.Low} tone="low" icon={<CheckCircle2 size={16} />} />
        <Stat label="Red flags" value={redFlags.length} tone="high" icon={<Flag size={16} />} />
      </div>
    </section>
  );
}
