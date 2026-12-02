import { AlertCircle, LoaderCircle } from "lucide-react";

export function LoadingState({ children }) {
  return (
    <div className="state" role="status">
      <LoaderCircle size={20} className="spin" aria-hidden="true" />
      <span>{children}</span>
    </div>
  );
}

export function ErrorState({ title = "Something went wrong", children, onRetry }) {
  return (
    <div className="state state-error" role="alert">
      <AlertCircle size={20} aria-hidden="true" />
      <div>
        <strong>{title}</strong>
        <p>{children}</p>
        {onRetry && <button className="btn btn-secondary" onClick={onRetry}>Try again</button>}
      </div>
    </div>
  );
}
