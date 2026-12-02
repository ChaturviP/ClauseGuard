import { memo } from "react";
import { riskKey } from "../utils/documentModel";

/** Wraps case-insensitive search matches without altering the original text. */
function WithSearch({ text, query }) {
  if (!query) return text;
  const lower = text.toLowerCase();
  const q = query.toLowerCase();
  const parts = [];
  let from = 0;
  let at = lower.indexOf(q, from);
  while (at !== -1) {
    if (at > from) parts.push(text.slice(from, at));
    parts.push(<span className="find" key={at}>{text.slice(at, at + q.length)}</span>);
    from = at + q.length;
    at = lower.indexOf(q, from);
  }
  parts.push(text.slice(from));
  return parts;
}

function DocumentReader({ segments, activeId, matchIds, onSelect, query }) {
  return (
    <article className="paper" aria-label="Original document text">
      {segments.map((seg) => {
        if (seg.type === "text") {
          return <span key={`t${seg.start}`}><WithSearch text={seg.text} query={query} /></span>;
        }
        const c = seg.clause;
        const dimmed = matchIds && !matchIds.has(c.id);
        const classes = [
          "hl",
          `hl-${riskKey(c.risk)}`,
          c.redFlag ? "hl-flag" : "",
          activeId === c.id ? "is-active" : "",
          dimmed ? "is-dimmed" : "",
        ].join(" ");
        const label = c.analyzed
          ? `${c.id}, ${c.risk} risk${c.redFlag ? ", red flag" : ""}`
          : `${c.id}, not analyzed`;
        return (
          <mark
            key={`c${seg.start}`}
            className={classes}
            data-clause-id={c.id}
            role="button"
            tabIndex={0}
            aria-label={label}
            aria-pressed={activeId === c.id}
            onClick={() => onSelect(c.id)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(c.id); }
            }}
          >
            <WithSearch text={seg.text} query={query} />
          </mark>
        );
      })}
    </article>
  );
}

export default memo(DocumentReader);
