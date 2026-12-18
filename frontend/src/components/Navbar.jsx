import { Activity, BarChart3, Camera, Info, LayoutDashboard, Loader2, Moon, Sun, Upload } from "lucide-react";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "predict", label: "Image Upload", icon: Upload },
  { id: "webcam", label: "Live Webcam", icon: Camera },
  { id: "analytics", label: "Model Analytics", icon: BarChart3 },
  { id: "about", label: "About", icon: Info },
];

export default function Navbar({
  activeTab,
  onSelectTab,
  darkMode,
  onToggleDarkMode,
  health,
  isWakingUp = false,
}) {
  const isFerApi = typeof health?.model_loaded === "boolean";
  const isHealthy = isFerApi && health?.status === "ok" && health?.model_loaded === true;
  const isReachable = isFerApi;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 dark:border-slate-800 bg-white/85 dark:bg-slate-900/85 backdrop-blur">
      <div className="max-w-7xl mx-auto px-5 sm:px-8 lg:px-10">
        <div className="flex items-center justify-between h-[72px] gap-6">
          <div className="flex items-center gap-3.5 min-w-0">
            <div className="h-9 w-9 rounded-xl bg-indigo-600 text-white flex items-center justify-center font-bold shadow-sm shrink-0">
              FE
            </div>
            <div className="truncate">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-900 dark:text-white truncate">
                Facial Emotion Recognition
              </h1>
              <p className="text-xs text-slate-500 dark:text-slate-400 hidden sm:block">
                CNN &bull; OpenCV &bull; FastAPI &bull; React
              </p>
            </div>
          </div>

          <nav className="hidden md:flex items-center gap-2" aria-label="Primary Navigation">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onSelectTab(id)}
                  className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition-colors ${
                    active
                      ? "bg-indigo-600 text-white shadow-sm"
                      : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <div
              className={`hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                isHealthy
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-300 dark:border-emerald-800"
                  : isWakingUp
                  ? "bg-indigo-50 text-indigo-700 border-indigo-200 dark:bg-indigo-950/50 dark:text-indigo-300 dark:border-indigo-800"
                  : isReachable
                  ? "bg-amber-50 text-amber-700 border-amber-200 dark:bg-amber-950/50 dark:text-amber-300 dark:border-amber-800"
                  : "bg-red-50 text-red-700 border-red-200 dark:bg-red-950/50 dark:text-red-300 dark:border-red-800"
              }`}
              title={health?.message || (isWakingUp ? "Waking backend server..." : "Backend unreachable")}
            >
              {isWakingUp ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Activity className="w-3.5 h-3.5" />
              )}
              <span>
                {isHealthy
                  ? "Model Ready"
                  : isWakingUp
                  ? "Waking Backend..."
                  : isReachable
                  ? "Model Not Loaded"
                  : "API Offline"}
              </span>
            </div>

            <button
              type="button"
              onClick={onToggleDarkMode}
              aria-label="Toggle dark mode"
              className="p-2 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            >
              {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile navigation */}
        <nav className="flex md:hidden items-center gap-1 pb-2 overflow-x-auto" aria-label="Mobile Navigation">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onSelectTab(id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? "bg-indigo-600 text-white"
                    : "text-slate-600 dark:text-slate-300 bg-slate-100 dark:bg-slate-800"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
