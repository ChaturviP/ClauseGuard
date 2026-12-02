import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ShieldCheck, Upload } from "lucide-react";
import { getHealth } from "../services/api";

export default function Navbar() {
  const navigate = useNavigate();
  const [status, setStatus] = useState("checking");

  useEffect(() => {
    let cancelled = false;
    getHealth()
      .then((h) => !cancelled && setStatus(h?.status === "healthy" ? "online" : "error"))
      .catch(() => !cancelled && setStatus("error"));
    return () => { cancelled = true; };
  }, []);

  const label = { online: "Analysis engine online", checking: "Connecting", error: "Backend unreachable" }[status];

  return (
    <header className="navbar">
      <Link to="/" className="brand" aria-label="ClauseGuard home">
        <span className="brand-mark"><ShieldCheck size={18} /></span>
        <span>ClauseGuard</span>
      </Link>

      <nav className="nav-links" aria-label="Primary">
        <Link to="/">Home</Link>
        <Link to="/#how-it-works">How it works</Link>
        <Link to="/#about">About</Link>
      </nav>

      <div className="nav-actions">
        <span className="health" title={label}>
          <span className={`dot dot-${status}`} />
          <span className="health-label">{label}</span>
        </span>
        <button className="btn btn-primary" onClick={() => navigate("/#upload")}>
          <Upload size={15} aria-hidden="true" /> Analyze a document
        </button>
      </div>
    </header>
  );
}
