const API_BASE = (import.meta.env.VITE_API_BASE || "/api").replace(/\/$/, "");

async function parseError(response) {
  try {
    const body = await response.json();
    const detail = body?.detail ?? body?.message;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
  } catch {
    /* response was not JSON */
  }
  return `The server responded with HTTP ${response.status}.`;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new Error("Cannot reach the ClauseGuard backend. Check that FastAPI is running on port 8000.");
  }
  if (!response.ok) throw new Error(await parseError(response));
  return response.json();
}

export const getHealth = () => request("/health");
export const listDocuments = () => request("/documents");
export const getDocument = (id) => request(`/documents/${encodeURIComponent(id)}`);
export const getClause = (documentId, clauseId) =>
  request(`/documents/${encodeURIComponent(documentId)}/clauses/${encodeURIComponent(clauseId)}`);

/**
 * Uploads a PDF with real progress events. XMLHttpRequest is used because fetch
 * cannot report upload progress. onProgress receives { phase, percent }:
 * phase "uploading" while bytes are sent, then "processing" while the backend
 * runs the analysis pipeline and the response is pending.
 */
export const getJob = (jobId) => request(`/jobs/${encodeURIComponent(jobId)}`);

const sleep = (ms, signal) =>
  new Promise((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => { clearTimeout(t); reject(new DOMException("Upload cancelled", "AbortError")); });
  });

/**
 * Uploads the PDF, then follows the background analysis job until it finishes.
 * The backend answers the upload at once with a job id, so no request runs for
 * minutes (tunnels such as Cloudflare cut requests after ~100 s).
 * onProgress receives { phase, percent, message, done, total }.
 */
export async function uploadDocument(file, onProgress, signal) {
  const queued = await sendFile(file, onProgress, signal);
  if (!queued?.job_id) return queued;              // older backend: analysis already in the response

  let misses = 0;
  for (;;) {
    await sleep(2000, signal);
    let job;
    try {
      job = await getJob(queued.job_id);
      misses = 0;
    } catch (err) {
      if (++misses >= 5) throw err;                 // tolerate short network blips
      continue;
    }
    if (job.status === "done") return job;
    if (job.status === "failed") throw new Error(job.error || "Document analysis failed.");
    const percent = job.total ? Math.round((job.done / job.total) * 100) : null;
    const message = job.status === "queued" && job.queue_position > 1
      ? `Waiting in queue (position ${job.queue_position})`
      : job.message;
    onProgress?.({ phase: "processing", percent, message, done: job.done, total: job.total });
  }
}

function sendFile(file, onProgress, signal) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/documents/upload`);
    xhr.responseType = "json";

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress?.({ phase: "uploading", percent: Math.round((event.loaded / event.total) * 100) });
      }
    };
    xhr.upload.onload = () => onProgress?.({ phase: "processing", percent: null, message: "Upload complete, starting analysis" });

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) return resolve(xhr.response);
      const detail = xhr.response?.detail ?? xhr.response?.message;
      reject(new Error(typeof detail === "string" ? detail : `Upload failed with HTTP ${xhr.status}.`));
    };
    xhr.onerror = () => reject(new Error("Cannot reach the ClauseGuard backend. Check that FastAPI is running on port 8000."));
    xhr.onabort = () => reject(new DOMException("Upload cancelled", "AbortError"));
    signal?.addEventListener("abort", () => xhr.abort());

    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

/** The upload response schema is not documented; accept the common id shapes. */
export function extractDocumentId(payload) {
  return (
    payload?.document_id ??
    payload?.id ??
    payload?.document?.document_id ??
    payload?.document?.id ??
    null
  );
}
