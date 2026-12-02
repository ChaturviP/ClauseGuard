import { Flag } from "lucide-react";
import { riskKey } from "../utils/documentModel";

export function RiskBadge({ risk, analyzed = true }) {
  if (!analyzed || !risk) return <span className="badge badge-neutral">Not analyzed</span>;
  return <span className={`badge badge-${riskKey(risk)}`}>{risk} risk</span>;
}

export function RedFlagBadge() {
  return (
    <span className="badge badge-flag">
      <Flag size={11} aria-hidden="true" /> Red flag
    </span>
  );
}
