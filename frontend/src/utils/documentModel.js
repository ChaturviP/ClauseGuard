/* Maps the backend document payload into UI-friendly shapes and locates each
   clause inside the original document text so it can be highlighted in place. */

export const RISK_LEVELS = ["High", "Medium", "Low"];

export function riskKey(risk) {
  const value = String(risk ?? "").toLowerCase();
  return RISK_LEVELS.some((r) => r.toLowerCase() === value) ? value : "unclassified";
}

export function normalizeRisk(risk) {
  const key = riskKey(risk);
  return key === "unclassified" ? null : key[0].toUpperCase() + key.slice(1);
}

const pick = (obj, keys) => {
  for (const key of keys) {
    const value = obj?.[key];
    if (value !== undefined && value !== null && value !== "") return value;
  }
  return undefined;
};

/** Relative score of the predicted class, normalised across the class scores (0-1).
    It is a model-relative value, never a calibrated probability. */
export function relativeScore(scores, predicted) {
  if (!scores || typeof scores !== "object") return null;
  const entries = Object.entries(scores).filter(([, v]) => typeof v === "number" && Number.isFinite(v));
  if (!entries.length) return null;
  const max = Math.max(...entries.map(([, v]) => v));
  const exps = entries.map(([k, v]) => [k, Math.exp(v - max)]);
  const total = exps.reduce((s, [, v]) => s + v, 0);
  const hit = exps.find(([k]) => k.toLowerCase() === String(predicted).toLowerCase());
  return hit && total > 0 ? hit[1] / total : null;
}

const toList = (value) => (Array.isArray(value) ? value.filter(Boolean) : value ? [String(value)] : []);

export function mapClause(source, index) {
  const analysis = source.analysis ?? null;
  const predictions = analysis?.predictions ?? {};
  const llm = analysis?.llm_analysis ?? {};
  const riskPred = predictions.risk_level;
  const flagPred = predictions.red_flag;
  const risk = normalizeRisk(riskPred?.prediction);
  const analyzed = Boolean(analysis) && risk !== null;

  const redFlag =
    flagPred?.is_red_flag ?? String(flagPred?.prediction).toLowerCase() === "true";

  return {
    id: String(source.clause_id ?? `clause-${index + 1}`),
    order: source.clause_order ?? index,
    section: source.section_path || source.section_heading || "",
    heading: source.section_heading || "",
    page: source.page_number ?? null,
    text: source.text ?? "",
    start: pick(source, ["char_start", "start_char", "start_offset", "start", "text_start"]),
    end: pick(source, ["char_end", "end_char", "end_offset", "end", "text_end"]),
    risk: analyzed ? risk : null,
    hasAnalysis: Boolean(analysis),
    analyzed,
    category: predictions.clause_category?.prediction ?? null,
    redFlag: analyzed && Boolean(redFlag),
    riskScore: analyzed ? relativeScore(riskPred?.scores, riskPred?.prediction) : null,
    redFlagScore: analyzed && typeof flagPred?.red_flag_probability === "number" ? flagPred.red_flag_probability : null,
    summary: llm.clause_summary ?? "",
    explanation: llm.plain_language_explanation ?? "",
    implications: llm.consumer_implications ?? "",
    watchouts: toList(llm.important_watchouts),
    unspecified: toList(llm.unspecified_information),
    simplified: pick(llm, ["simplified_clause", "simplified_version", "simplified_text", "simplified", "plain_language_version"]) ?? "",
    llmStatus: llm.status ?? null,
    override: riskPred?.override ?? null,
    riskSignals: toList(predictions.signals?.risk_signals),
    protectiveSignals: toList(predictions.signals?.protective_signals),
    needsReview: Boolean(source.needs_review),
    reviewReasons: toList(source.review_reasons),
  };
}

/* ---------- Locating clauses in the document text ---------- */

const escapeRegex = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Matches a clause ignoring differences in whitespace and line breaks. */
function findClause(text, clauseText, from) {
  const trimmed = clauseText.trim();
  if (!trimmed) return null;
  const exact = text.indexOf(trimmed, from);
  if (exact !== -1) return [exact, exact + trimmed.length];

  const words = trimmed.split(/\s+/).map(escapeRegex);
  // Very long clauses: matching the first and last words avoids huge regexes.
  const pattern = words.length > 400
    ? `${words.slice(0, 40).join("\\s+")}[\\s\\S]*?${words.slice(-40).join("\\s+")}`
    : words.join("\\s+");
  const re = new RegExp(pattern, "g");
  re.lastIndex = from;
  const match = re.exec(text);
  return match ? [match.index, match.index + match[0].length] : null;
}

/**
 * Builds ordered, non-overlapping segments covering the whole document text.
 * Each segment is plain text or a clause. Clause positions come from the backend
 * when offsets are provided and they match the text; otherwise the clause text is
 * located in document order. Returns { segments, located, unlocated }.
 */
export function buildSegments(documentText, clauses) {
  const text = documentText ?? "";
  const placed = [];
  const unlocated = [];
  let cursor = 0;

  const ordered = [...clauses].sort((a, b) => a.order - b.order);
  for (const clause of ordered) {
    let range = null;
    const hasOffsets = Number.isInteger(clause.start) && Number.isInteger(clause.end) && clause.end > clause.start;
    if (hasOffsets && clause.end <= text.length) {
      const slice = text.slice(clause.start, clause.end);
      const sample = clause.text.trim().slice(0, 30);
      if (!sample || slice.replace(/\s+/g, " ").includes(sample.replace(/\s+/g, " "))) {
        range = [clause.start, clause.end];
      }
    }
    if (!range) range = findClause(text, clause.text, cursor) ?? findClause(text, clause.text, 0);

    if (!range || range[0] < cursor) {
      unlocated.push(clause);
      continue;
    }
    placed.push({ clause, start: range[0], end: range[1] });
    cursor = range[1];
  }

  const segments = [];
  let pos = 0;
  for (const item of placed) {
    if (item.start > pos) segments.push({ type: "text", text: text.slice(pos, item.start), start: pos });
    segments.push({ type: "clause", clause: item.clause, text: text.slice(item.start, item.end), start: item.start });
    pos = item.end;
  }
  if (pos < text.length) segments.push({ type: "text", text: text.slice(pos), start: pos });
  return { segments, located: placed.length, unlocated };
}

/* ---------- Derived statistics ---------- */

export function deriveStats(clauses, riskSummary = {}, integration = {}) {
  const analyzed = clauses.filter((c) => c.analyzed);
  const counted = { High: 0, Medium: 0, Low: 0 };
  analyzed.forEach((c) => { counted[c.risk] += 1; });

  const backend = riskSummary.risk_level_distribution;
  const dist = backend && typeof backend === "object"
    ? { High: backend.High ?? counted.High, Medium: backend.Medium ?? counted.Medium, Low: backend.Low ?? counted.Low }
    : counted;

  const categories = {};
  analyzed.forEach((c) => { if (c.category) categories[c.category] = (categories[c.category] ?? 0) + 1; });

  return {
    total: clauses.length,
    analyzed: integration.analyzed_clauses ?? analyzed.length,
    notAnalyzed: integration.unanalysed_segments ?? clauses.length - analyzed.length,
    dist,
    distTotal: dist.High + dist.Medium + dist.Low,
    redFlags: analyzed.filter((c) => c.redFlag),
    categories: Object.entries(categories).sort((a, b) => b[1] - a[1]),
  };
}

export function formatScore(value) {
  return typeof value === "number" ? value.toFixed(3) : "Unavailable";
}

export function formatDate(value) {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
