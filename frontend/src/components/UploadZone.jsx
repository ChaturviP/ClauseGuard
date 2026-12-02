import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { FileText, LoaderCircle, UploadCloud, X } from "lucide-react";
import { extractDocumentId, uploadDocument } from "../services/api";
import { formatBytes } from "../utils/documentModel";

const isPdf = (file) => file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");

export default function UploadZone() {
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const abortRef = useRef(null);
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [progress, setProgress] = useState(null); // { phase, percent }
  const [error, setError] = useState("");

  const busy = progress !== null;

  const choose = (candidate) => {
    setError("");
    if (!candidate) return;
    if (!isPdf(candidate)) return setError("Only PDF files are supported. Choose a Terms of Service PDF.");
    if (candidate.size === 0) return setError("That file is empty. Choose a different PDF.");
    setFile(candidate);
  };

  const analyze = async () => {
    if (!file || busy) return;
    setError("");
    setProgress({ phase: "uploading", percent: 0 });
    abortRef.current = new AbortController();
    try {
      const result = await uploadDocument(file, setProgress, abortRef.current.signal);
      const id = extractDocumentId(result);
      if (!id) throw new Error("The backend finished but did not return a document ID.");
      localStorage.setItem("clauseguard:lastDocument", id);
      navigate(`/overview/${encodeURIComponent(id)}`);
    } catch (err) {
      if (err.name !== "AbortError") setError(err.message);
      setProgress(null);
    }
  };

  const cancel = () => abortRef.current?.abort();

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (!busy) choose(e.dataTransfer.files?.[0]);
  };

  const processing = progress?.phase === "processing";
  const determinate = !processing || typeof progress?.percent === "number";

  return (
    <div className="upload" id="upload">
      <div
        className={`dropzone ${dragging ? "is-dragging" : ""} ${file ? "has-file" : ""}`}
        onDragOver={(e) => { e.preventDefault(); if (!busy) setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          hidden
          onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }}
        />

        {!file ? (
          <>
            <span className="dropzone-icon"><UploadCloud size={26} /></span>
            <p className="dropzone-title">Drop a Terms of Service PDF here</p>
            <p className="muted">or</p>
            <button className="btn btn-secondary" onClick={() => inputRef.current?.click()}>Browse files</button>
            <p className="muted small">PDF documents only</p>
          </>
        ) : (
          <div className="file-row">
            <span className="file-icon"><FileText size={22} /></span>
            <div className="file-meta">
              <strong title={file.name}>{file.name}</strong>
              <span className="muted small">{formatBytes(file.size)}</span>
            </div>
            {!busy && (
              <button className="icon-btn" aria-label="Remove file" onClick={() => { setFile(null); setError(""); }}>
                <X size={16} />
              </button>
            )}
          </div>
        )}

        {busy && (
          <div className="progress-wrap" role="status">
            <div
              className={`progress ${determinate ? "" : "progress-indeterminate"}`}
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={determinate ? progress.percent : undefined}
            >
              <span style={{ width: determinate ? `${progress.percent}%` : "100%" }} />
            </div>
            <p className="muted small">
              {processing
                ? `${progress.message || "Analyzing the document"}${typeof progress.percent === "number" ? ` (${progress.percent}%)` : ""}. This can take several minutes for long documents.`
                : `Uploading ${progress.percent}%`}
            </p>
          </div>
        )}
      </div>

      {error && <p className="field-error" role="alert">{error}</p>}

      <div className="upload-actions">
        <button className="btn btn-primary btn-lg" disabled={!file || busy} onClick={analyze}>
          {busy ? <LoaderCircle size={16} className="spin" /> : null}
          {busy ? (processing ? "Analyzing" : "Uploading") : "Analyze document"}
        </button>
        {busy && <button className="btn btn-ghost" onClick={cancel}>Cancel</button>}
      </div>
    </div>
  );
}
