import { useEffect, useState } from "react";
import { API_BASE_URL, fetchAnalytics, fetchEmotions, fetchHealth, fetchModelInfo } from "./api/client";
import Navbar from "./components/Navbar";
import AboutPage from "./pages/AboutPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import DashboardPage from "./pages/DashboardPage";
import PredictPage from "./pages/PredictPage";
import WebcamPage from "./pages/WebcamPage";

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [darkMode, setDarkMode] = useState(() => {
    const savedTheme = localStorage.getItem("fer_theme");
    return savedTheme ? savedTheme === "dark" : true;
  });

  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [emotionsData, setEmotionsData] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [apiError, setApiError] = useState("");

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
      localStorage.setItem("fer_theme", "dark");
    } else {
      root.classList.remove("dark");
      localStorage.setItem("fer_theme", "light");
    }
  }, [darkMode]);

  useEffect(() => {
    let mounted = true;
    async function loadInitialData() {
      const [hRes, mRes, eRes, aRes] = await Promise.allSettled([
        fetchHealth(),
        fetchModelInfo(),
        fetchEmotions(),
        fetchAnalytics(),
      ]);
      if (!mounted) return;
      const hVal = hRes.status === "fulfilled" ? hRes.value : null;
      const isFerApi = typeof hVal?.model_loaded === "boolean";
      if (isFerApi) {
        setHealth(hVal);
        setApiError("");
      } else {
        setHealth(null);
        setApiError(
          `Facial Emotion Recognition backend was not found at ${API_BASE_URL}. Start it with: uvicorn backend.main:app --host 127.0.0.1 --port 8001`
        );
      }
      if (mRes.status === "fulfilled") setModelInfo(mRes.value);
      if (eRes.status === "fulfilled") setEmotionsData(eRes.value);
      if (aRes.status === "fulfilled") setAnalytics(aRes.value);
    }
    loadInitialData();
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode((prev) => !prev)}
        health={health}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-5 sm:px-8 lg:px-10 py-8 sm:py-10">
        {apiError && (
          <div className="mb-6 rounded-xl border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/40 px-4 py-3 text-xs text-red-800 dark:text-red-200">
            <strong>Backend Not Connected:</strong> {apiError}
          </div>
        )}
        {activeTab === "dashboard" && (
          <DashboardPage
            health={health}
            modelInfo={modelInfo}
            emotionsData={emotionsData}
            analytics={analytics}
            onNavigate={setActiveTab}
          />
        )}
        {activeTab === "predict" && <PredictPage emotionsData={emotionsData} />}
        {activeTab === "webcam" && <WebcamPage />}
        {activeTab === "analytics" && <AnalyticsPage analytics={analytics} />}
        {activeTab === "about" && <AboutPage />}
      </main>
    </div>
  );
}
