import { useState } from "react";
import { searchFound } from "../api/client";
import PhotoUpload from "../components/PhotoUpload";
import MatchCard from "../components/MatchCard";
import { Loader, ErrorMessage } from "../components/Ui";

export default function UploadFound() {
  const [photo, setPhoto] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [decisions, setDecisions] = useState({});

  async function search() {
    setError(""); setResult(null); setDecisions({});
    if (!photo) return setError("Add a photo of the found person.");
    setLoading(true);
    try {
      setResult(await searchFound(photo));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const top3 = result ? [...result.matches].sort((a, b) => b.similarity - a.similarity).slice(0, 3) : [];
  const decide = (id) => (d) => setDecisions((s) => ({ ...s, [id]: d }));

  return (
    <section>
      <h1>Check a found person</h1>
      <p className="lead">Upload a photo. The three closest registered people are shown for a human to review.</p>
      <div className="card form">
        <PhotoUpload label="Found person photo" file={photo} onChange={setPhoto} onError={setError} />
        <ErrorMessage message={error} />
        {loading ? <Loader text="Comparing faces…" /> : <button className="btn" onClick={search}>Find matches</button>}
      </div>

      {result && (
        <div className="results">
          {result.message && <p className="lead">{result.message}</p>}
          {result.warnings.map((w, i) => <div key={i} className="alert warn">{w}</div>)}
          {top3.length === 0 ? (
            <div className="alert warn">No registered person matched this photo. Try a clearer photo, or register the person first.</div>
          ) : (
            <>
              <h2>Top {top3.length} matches</h2>
              <p className="lead">Scores are suggestions. A person must confirm or reject each one.</p>
              {top3.map((m, i) => (
                <MatchCard key={m.id} match={m} rank={i + 1} decision={decisions[m.id]} onDecide={decide(m.id)} />
              ))}
            </>
          )}
          {result.disclaimer && <p className="lead">{result.disclaimer}</p>}
        </div>
      )}
    </section>
  );
}