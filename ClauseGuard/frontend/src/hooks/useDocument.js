import { useCallback, useEffect, useMemo, useState } from "react";
import { getDocument } from "../services/api";
import { buildSegments, deriveStats, mapClause } from "../utils/documentModel";

const cache = new Map();

export function useDocument(documentId) {
  const [raw, setRaw] = useState(() => cache.get(documentId) ?? null);
  const [loading, setLoading] = useState(!cache.has(documentId));
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!documentId) return;
    let cancelled = false;
    if (attempt === 0 && cache.has(documentId)) {
      setRaw(cache.get(documentId));
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    getDocument(documentId)
      .then((data) => {
        if (!Array.isArray(data?.clauses)) throw new Error("The analysis response has no clause list.");
        cache.set(documentId, data);
        if (!cancelled) setRaw(data);
      })
      .catch((err) => !cancelled && setError(err.message))
      .finally(() => !cancelled && setLoading(false));
    return () => { cancelled = true; };
  }, [documentId, attempt]);

  const clauses = useMemo(() => (raw?.clauses ?? []).map(mapClause).sort((a, b) => a.order - b.order), [raw]);
  const stats = useMemo(
    () => (raw ? deriveStats(clauses, raw.risk_summary, raw.integration_summary) : null),
    [raw, clauses]
  );
  const reading = useMemo(
    () => (raw ? buildSegments(raw.document_text, clauses) : null),
    [raw, clauses]
  );

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return { raw, clauses, stats, reading, loading, error, retry };
}
