import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { API_BASE_URL, fetchAnalytics, fetchEmotions, fetchHealth, fetchModelInfo } from "./api/client";
import Navbar from "./components/Navbar";
import AboutPage from "./pages/AboutPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import DashboardPage from "./pages/DashboardPage";
import PredictPage from "./pages/PredictPage";
import WebcamPage from "./pages/WebcamPage";

const WAKE_RETRY_INTERVAL_MS = 4000;
const MAX_WAKE_ATTEMPTS = 24; // ~96 seconds total for cold-start wake-up on Render free tier
const KEEP_ALIVE_PING_INTERVAL_MS = 4 * 60 * 1000; // Ping /api/health every 4 minutes while tab is open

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
  const [isWakingUp, setIsWakingUp] = useState(true);
  const [wakeAttempt, setWakeAttempt] = useState(0);
  const [apiError, setApiError] = useState("");

  const retryTimerRef = useRef(null);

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

  const loadMetadata = useCallback(async () => {
    const [mRes, eRes, aRes] = await Promise.allSettled([
      fetchModelInfo(),
      fetchEmotions(),
      fetchAnalytics(),
    ]);
    if (mRes.status === "fulfilled") setModelInfo(mRes.value);
    if (eRes.status === "fulfilled") setEmotionsData(eRes.value);
    if (aRes.status === "fulfilled") setAnalytics(aRes.value);
  }, []);

  const connectAndWakeBackend = useCallback(
    async (attempt = 0) => {
      if (retryTimerRef.current) {
        clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }

      try {
        const hVal = await fetchHealth();
        const isFerApi = typeof hVal?.model_loaded === "boolean";
        if (isFerApi) {
          setHealth(hVal);
          setIsWakingUp(false);
          setApiError("");
          await loadMetadata();
          return;
        }
      } catch {
        // Backend may still be cold-starting on Render free tier; retry below.
      }

      const nextAttempt = attempt + 1;
      if (nextAttempt <= MAX_WAKE_ATTEMPTS) {
        setIsWakingUp(true);
        setWakeAttempt(nextAttempt);
        setApiError("");
        retryTimerRef.current = setTimeout(() => {
          connectAndWakeBackend(nextAttempt);
        }, WAKE_RETRY_INTERVAL_MS);
      } else {
        setIsWakingUp(false);
        setHealth(null);
        setApiError(
          `Facial Emotion Recognition backend did not respond at ${API_BASE_URL}. Ensure the server is running or click Retry.`
        );
      }
    },
    [loadMetadata]
  );

  useEffect(() => {
    connectAndWakeBackend(0);
    return () => {
      if (retryTimerRef.current) {
        clearTimeout(retryTimerRef.current);
        retryTimerRef.current = null;
      }
    };
  }, [connectAndWakeBackend]);

  // Keep the backend warm while a user has the application open.
  useEffect(() => {
    if (!health?.model_loaded) return undefined;
    const keepAliveTimer = setInterval(() => {
      fetchHealth().catch(() => {});
    }, KEEP_ALIVE_PING_INTERVAL_MS);
    return () => clearInterval(keepAliveTimer);
  }, [health?.model_loaded]);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <Navbar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode((prev) => !prev)}
        health={health}
        isWakingUp={isWakingUp}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-5 sm:px-8 lg:px-10 py-8 sm:py-10">
        {isWakingUp && !health && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-indigo-200 dark:border-indigo-900 bg-indigo-50 dark:bg-indigo-950/40 px-4 py-3 text-xs text-indigo-800 dark:text-indigo-200">
            <div className="flex items-center gap-2.5">
              <Loader2 className="w-4 h-4 animate-spin shrink-0" />
              <span>
                <strong>Waking up AI backend server...</strong> Cold starts on free hosting can take
                30–60 seconds (attempt {wakeAttempt}/{MAX_WAKE_ATTEMPTS}).
              </span>
            </div>
            <button
              type="button"
              onClick={() => connectAndWakeBackend(0)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-600 text-white font-medium hover:bg-indigo-700 transition-colors"
            >
              <RefreshCw className="w-3 h-3" />
              Retry Now
            </button>
          </div>
        )}

        {apiError && !isWakingUp && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/40 px-4 py-3 text-xs text-red-800 dark:text-red-200">
            <span>
              <strong>Backend Not Connected:</strong> {apiError}
            </span>
            <button
              type="button"
              onClick={() => connectAndWakeBackend(0)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-red-600 text-white font-medium hover:bg-red-700 transition-colors"
            >
              <RefreshCw className="w-3 h-3" />
              Wake / Retry
            </button>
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
