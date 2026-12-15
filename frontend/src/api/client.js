import axios from "axios";

const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
const MOCK = import.meta.env.VITE_USE_MOCK === "true";
const http = axios.create({ baseURL: BASE, timeout: 120000 });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export const SAME_AT = 0.4;
export const UNSURE_AT = 0.25;

export function verdict(sim) {
  if (sim >= SAME_AT) return { key: "likely", label: "Likely match" };
  if (sim >= UNSURE_AT) return { key: "possible", label: "Possible match" };
  return { key: "unlikely", label: "Unlikely match" };
}

function fail(e) {
  if (e.response) {
    const d = e.response.data?.detail;
    if (typeof d === "string") throw new Error(d);
    if (d?.error) {
      const w = (d.warnings || []).join(" ");
      throw new Error(w ? `${d.error} ${w}` : d.error);
    }
    if (Array.isArray(d)) throw new Error(d.map((x) => x.msg).join("; "));
    throw new Error(`Server error (${e.response.status}).`);
  }
  throw new Error(`Cannot reach the backend at ${BASE}. Start the FastAPI server first.`);
}

export async function registerMissing({ name, age, lastSeen, photo }) {
  if (MOCK) {
    await wait(900);
    return { message: "Registered (mock data)." };
  }
  const fd = new FormData();
  fd.append("name", name);
  fd.append("age", age);
  fd.append("last_known_location", lastSeen);
  fd.append("photo", photo);
  try {
    const d = (await http.post("/register", fd)).data;
    return { message: d.message || "Registered." };
  } catch (e) {
    fail(e);
  }
}

export async function searchFound(photo) {
  if (MOCK) {
    await wait(1400);
    return {
      message: "Mock results. Set VITE_USE_MOCK=false to use the real backend.",
      warnings: [],
      disclaimer: "Similarity scores are NOT proof of identity. All candidates require human verification.",
      matches: [
        { id: 1, name: "Asha Menon", age: 14, last_seen: "Ernakulam South", similarity: 0.62 },
        { id: 2, name: "Rahul Nair", age: 17, last_seen: "Fort Kochi", similarity: 0.33 },
        { id: 3, name: "Meera Thomas", age: 12, last_seen: "Aluva", similarity: 0.18 },
      ],
    };
  }
  const fd = new FormData();
  fd.append("photo", photo);
  try {
    const d = (await http.post("/match", fd)).data;
    return {
      message: d.message || "",
      warnings: [],
      disclaimer: d.disclaimer || "",
      matches: (d.matches || []).map((m) => ({
        id: m.person_id,
        name: m.name,
        age: m.age,
        last_seen: m.location,
        contact: m.contact_info,
        description: m.description,
        similarity: Number(m.similarity_score ?? 0),
        photo_url: `${BASE}/persons/${m.person_id}/photo`,
      })),
    };
  } catch (e) {
    fail(e);
  }
}