import axios from "axios";

const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
const MOCK = import.meta.env.VITE_USE_MOCK === "true";
const http = axios.create({ baseURL: BASE, timeout: 60000 });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// Thresholds from face_engine's compare(): >=0.40 same person, <0.25 different.
export const SAME_AT = 0.4;
export const UNSURE_AT = 0.25;

export function verdict(sim) {
  if (sim >= SAME_AT) return { key: "likely", label: "Likely match" };
  if (sim >= UNSURE_AT) return { key: "possible", label: "Possible match" };
  return { key: "unlikely", label: "Unlikely match" };
}

function fail(e) {
  if (e.response) {
    const d = e.response.data;
    throw new Error(d?.detail?.message || d?.detail || d?.message || `Server error (${e.response.status}).`);
  }
  throw new Error(`Cannot reach the backend at ${BASE}. Start the FastAPI server and check CORS.`);
}

// ADJUST the paths/field names below to match Member 2's endpoints.
export async function registerMissing({ name, age, lastSeen, photo }) {
  if (MOCK) {
    await wait(900);
    return { id: Date.now(), message: "Registered (mock data)." };
  }
  const fd = new FormData();
  fd.append("name", name);
  fd.append("age", age);
  fd.append("last_seen", lastSeen);
  fd.append("photo", photo);
  try {
    return (await http.post("/register", fd)).data;
  } catch (e) {
    fail(e);
  }
}

export async function searchFound(photo) {
  if (MOCK) {
    await wait(1400);
    return {
      status: "SUCCESS",
      message: "Mock results. Turn off VITE_USE_MOCK to use the real backend.",
      warnings: [],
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
    const d = (await http.post("/search", fd)).data;
    const list = d.matches || d.results || [];
    return {
      status: d.status || "SUCCESS",
      message: d.message || "",
      warnings: d.warnings || [],
      matches: list.map((m, i) => ({
        id: m.id ?? i,
        name: m.name,
        age: m.age,
        last_seen: m.last_seen ?? m.lastSeen,
        similarity: Number(m.similarity ?? m.score ?? 0),
        photo_url: m.photo_url
          ? m.photo_url.startsWith("http") ? m.photo_url : BASE + m.photo_url
          : null,
      })),
    };
  } catch (e) {
    fail(e);
  }
}
