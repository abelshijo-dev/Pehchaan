import { useEffect, useState } from "react";

const MAX_MB = 8;

export default function PhotoUpload({ label, file, onChange, onError }) {
  const [url, setUrl] = useState(null);

  useEffect(() => {
    if (!file) return setUrl(null);
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);

  function pick(e) {
    const f = e.target.files[0];
    if (!f) return;
    if (!f.type.startsWith("image/")) return onError?.("Choose an image file (JPG or PNG).");
    if (f.size > MAX_MB * 1024 * 1024) return onError?.(`Photo is larger than ${MAX_MB} MB.`);
    onError?.("");
    onChange(f);
  }

  return (
    <label className="drop">
      <span className="field-label">{label}</span>
      {url ? <img src={url} alt="Selected" className="preview" /> : <span className="hint">Click to choose a clear, front-facing photo</span>}
      <input type="file" accept="image/*" onChange={pick} />
    </label>
  );
}
