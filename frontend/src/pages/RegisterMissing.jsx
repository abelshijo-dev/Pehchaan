import { useState } from "react";
import { registerMissing } from "../api/client";
import PhotoUpload from "../components/PhotoUpload";
import { Loader, ErrorMessage } from "../components/Ui";

const empty = { name: "", age: "", lastSeen: "" };

export default function RegisterMissing() {
  const [form, setForm] = useState(empty);
  const [photo, setPhoto] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState("");

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });

  async function submit(e) {
    e.preventDefault();
    setError(""); setDone("");
    const age = Number(form.age);
    if (!form.name.trim() || !form.lastSeen.trim()) return setError("Enter the name and last-seen location.");
    if (!Number.isInteger(age) || age < 0 || age > 120) return setError("Enter an age between 0 and 120.");
    if (!photo) return setError("Add a photo of the missing person.");
    setLoading(true);
    try {
      const r = await registerMissing({ name: form.name.trim(), age, lastSeen: form.lastSeen.trim(), photo });
      setDone(r?.message || "Missing person registered.");
      setForm(empty); setPhoto(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section>
      <h1>Register a missing person</h1>
      <p className="lead">The photo is stored so it can be compared with photos of people who are found.</p>
      <form onSubmit={submit} className="card form">
        <label><span className="field-label">Full name</span><input value={form.name} onChange={set("name")} /></label>
        <label><span className="field-label">Age</span><input type="number" min="0" max="120" value={form.age} onChange={set("age")} /></label>
        <label><span className="field-label">Last seen location</span><input value={form.lastSeen} onChange={set("lastSeen")} /></label>
        <PhotoUpload label="Photo" file={photo} onChange={setPhoto} onError={setError} />
        <ErrorMessage message={error} />
        {done && <div className="alert ok" role="status">{done}</div>}
        {loading ? <Loader text="Saving registration…" /> : <button className="btn" type="submit">Register person</button>}
      </form>
    </section>
  );
}
