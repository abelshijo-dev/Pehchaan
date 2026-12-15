import { useState } from "react";
import { verdict } from "../api/client";

export default function MatchCard({ match, rank, decision, onDecide }) {
  const [broken, setBroken] = useState(false);
  const v = verdict(match.similarity);
  const pct = Math.max(0, Math.min(100, Math.round(match.similarity * 100)));
  return (
    <article className={`match ${v.key} ${decision || ""}`}>
      <div className="match-photo">
        {match.photo_url && !broken
          ? <img src={match.photo_url} alt={match.name} onError={() => setBroken(true)} />
          : <span>No photo</span>}
      </div>
      <div className="match-body">
        <h3>{rank}. {match.name}</h3>
        <p className="meta">
          {match.age != null ? `Age ${match.age}` : "Age unknown"}
          {match.last_seen ? `, last seen ${match.last_seen}` : ""}
          {match.contact ? `. Contact: ${match.contact}` : ""}
        </p>
        <div className="score" aria-label={`Similarity ${pct} percent`}>
          <div className="bar"><div style={{ width: `${pct}%` }} /></div>
          <strong>{match.similarity.toFixed(2)}</strong>
        </div>
        <span className={`badge ${v.key}`}>{v.label}</span>
        <div className="actions">
          {decision ? (
            <>
              <span className="decided">{decision === "confirmed" ? "Confirmed by reviewer" : "Rejected by reviewer"}</span>
              <button className="link" onClick={() => onDecide(null)}>Undo</button>
            </>
          ) : (
            <>
              <button className="btn" onClick={() => onDecide("confirmed")}>Confirm match</button>
              <button className="btn ghost" onClick={() => onDecide("rejected")}>Reject</button>
            </>
          )}
        </div>
      </div>
    </article>
  );
}