import { BrowserRouter, NavLink, Route, Routes, Navigate } from "react-router-dom";
import RegisterMissing from "./pages/RegisterMissing";
import UploadFound from "./pages/UploadFound";

export default function App() {
  return (
    <BrowserRouter>
      <header className="top">
        <strong>Missing Person Finder</strong>
        <nav>
          <NavLink to="/register">Register missing person</NavLink>
          <NavLink to="/found">Check found person</NavLink>
        </nav>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Navigate to="/register" replace />} />
          <Route path="/register" element={<RegisterMissing />} />
          <Route path="/found" element={<UploadFound />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
