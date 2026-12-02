import { Link, useNavigate, useParams } from "react-router-dom";
import { AlertTriangle, BookOpen, Calendar, FileText, Layers } from "lucide-react";
import { useDocument } from "../hooks/useDocument";
import { LoadingState, ErrorState } from "../components/StateMessage";
import RiskSummary from "../components/RiskSummary";
import RiskDistribution from "../components/RiskDistribution";
import CategoryBreakdown from "../components/CategoryBreakdown";
import RedFlagCard from "../components/RedFlagCard";
import { formatDate } from "../utils/documentModel";

export default function Overview() {
  const { documentId } = useParams();
  const navigate = useNavigate();
  const { raw, stats, loading, error, retry } = useDocument(documentId);

  if (loading) return <div className="page"><LoadingState>Loading the analysis…</LoadingState></div>;
  if (error || !raw) {
    return (
      <div className="page">
        <ErrorState title="Unable to load this document" onRetry={retry}>{error || "No analysis data was returned."}</ErrorState>
        <p><Link to="/">Back to upload</Link></p>
      </div>
    );
  }

  const doc = raw.document ?? {};
  const title = doc.metadata?.title || doc.file_name || "Terms of Service";
  const uploaded = formatDate(doc.uploaded_at ?? doc.upload_date ?? doc.created_at ?? raw.uploaded_at ?? raw.created_at);
  const status = raw.status ?? doc.status ?? raw.analysis_status ?? "Analysis complete";
  const read = () => navigate(`/document/${encodeURIComponent(documentId)}`);
  const inspect = (clause) => navigate(`/document/${encodeURIComponent(documentId)}?clause=${encodeURIComponent(clause.id)}`);

  return (
    <div className="page">
      <header className="doc-header">
        <div>
          <h1>{title}</h1>
          <dl className="meta">
            {uploaded && <div><Calendar size={14} aria-hidden="true" /><dt>Uploaded</dt><dd>{uploaded}</dd></div>}
            {doc.total_pages && <div><FileText size={14} aria-hidden="true" /><dt>Pages</dt><dd>{doc.total_pages}</dd></div>}
            <div><Layers size={14} aria-hidden="true" /><dt>Clauses extracted</dt><dd>{stats.total}</dd></div>
            <div><dt>Status</dt><dd><span className="badge badge-low">{String(status)}</span></dd></div>
          </dl>
        </div>
        <button className="btn btn-primary" onClick={read}><BookOpen size={15} aria-hidden="true" /> View full document</button>
      </header>

      {raw.quality_notice?.message && (
        <div className="notice" role="status">
          <AlertTriangle size={16} aria-hidden="true" />
          <p>{raw.quality_notice.message}</p>
        </div>
      )}

      <RiskSummary stats={stats} />

      <div className="grid-2">
        <RiskDistribution dist={stats.dist} total={stats.distTotal} />
        <CategoryBreakdown categories={stats.categories} />
      </div>

      <section className="block" aria-labelledby="flags-title">
        <h2 id="flags-title" className="block-title">Critical red flags</h2>
        {stats.redFlags.length === 0 ? (
          <p className="muted card pad">The red-flag model did not mark any analyzed clause in this document.</p>
        ) : (
          <div className="flag-list">
            {stats.redFlags.map((c) => <RedFlagCard key={c.id} clause={c} onInspect={inspect} />)}
          </div>
        )}
      </section>

      <section className="cta card pad">
        <div>
          <h2>Read the original document</h2>
          <p className="muted">See every clause highlighted in context, exactly as written.</p>
        </div>
        <button className="btn btn-primary btn-lg" onClick={read}>Read full document</button>
      </section>

      {stats.notAnalyzed > 0 && (
        <p className="muted small note">
          {stats.notAnalyzed} extracted segments were kept without a classification and are marked for manual review.
        </p>
      )}
      <p className="disclaimer">AI-generated analysis is informational and not legal advice.</p>
    </div>
  );
}
