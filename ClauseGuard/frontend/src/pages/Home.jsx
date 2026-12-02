import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { FileText, ScanSearch, Search, Upload } from "lucide-react";
import UploadZone from "../components/UploadZone";
import { listDocuments } from "../services/api";

const steps = [
  { icon: Upload, title: "Upload", text: "Upload any Terms of Service PDF." },
  { icon: ScanSearch, title: "Analyze", text: "AI examines clauses, identifies risks and simplifies legal language." },
  { icon: Search, title: "Understand", text: "Explore risk summaries and inspect highlighted clauses." },
];

function RecentDocuments() {
  const [docs, setDocs] = useState([]);
  useEffect(() => {
    let cancelled = false;
    listDocuments()
      .then((data) => {
        const list = Array.isArray(data) ? data : data?.documents ?? [];
        if (!cancelled) setDocs(list.map((d) => ({
          id: d.document_id ?? d.id,
          name: d.file_name ?? d.name ?? d.metadata?.title ?? "Untitled document",
        })).filter((d) => d.id).slice(0, 5));
      })
      .catch(() => { });
    return () => { cancelled = true; };
  }, []);
  if (!docs.length) return null;
  return (
    <div className="recent">
      <h3>Previously analyzed</h3>
      <ul>
        {docs.map((d) => (
          <li key={d.id}>
            <Link to={`/overview/${encodeURIComponent(d.id)}`}><FileText size={15} aria-hidden="true" /> {d.name}</Link>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function Home() {
  const { hash } = useLocation();

  useEffect(() => {
    if (!hash) {
      window.scrollTo(0, 0);
      return;
    }

    document.getElementById(hash.slice(1))?.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  }, [hash]);

  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <h1>Understand what you’re agreeing to.</h1>
          <p>
            AI-powered analysis that uncovers hidden risks, simplifies legal language, and helps you make
            informed decisions before accepting Terms of Service.
          </p>
        </div>
        <div className="hero-card card">
          <UploadZone />
          <RecentDocuments />
        </div>
      </section>

      <section className="how" id="how-it-works">
        <h2>How it works</h2>
        <ol className="steps">
          {steps.map(({ icon: Icon, title, text }, i) => (
            <li key={title}>
              <span className="step-n">{i + 1}</span>
              <Icon size={20} aria-hidden="true" />
              <h3>{title}</h3>
              <p className="muted">{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="about" id="about">
        <h2>About ClauseGuard</h2>
        <p>
          ClauseGuard reads a Terms of Service document clause by clause. Language models classify each clause’s
          category and risk, flag clauses that deserve attention, and explain them in plain English. Every highlight
          points back to the original text, so you can always check the wording yourself.
        </p>
        <p className="muted">
          Scores are relative model outputs, not legal assessments. ClauseGuard is informational and is not legal advice.
        </p>
      </section>
    </>
  );
}
