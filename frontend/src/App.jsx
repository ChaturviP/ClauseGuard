import { Navigate, Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar";
import Home from "./pages/Home";
import Overview from "./pages/Overview";
import DocumentView from "./pages/DocumentView";

function LastDocument({ to }) {
  const id = localStorage.getItem("clauseguard:lastDocument");
  return <Navigate to={id ? `/${to}/${encodeURIComponent(id)}` : "/#upload"} replace />;
}

export default function App() {
  return (
    <div className="app">
      <Navbar />
      <main>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/overview" element={<LastDocument to="overview" />} />
          <Route path="/overview/:documentId" element={<Overview />} />
          <Route path="/document" element={<LastDocument to="document" />} />
          <Route path="/document/:documentId" element={<DocumentView />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}
