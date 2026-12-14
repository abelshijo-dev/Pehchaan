export function Loader({ text = "Working…" }) {
  return (
    <div className="loader" role="status">
      <span className="spinner" /> {text}
    </div>
  );
}

export function ErrorMessage({ message }) {
  if (!message) return null;
  return <div className="alert error" role="alert">{message}</div>;
}
