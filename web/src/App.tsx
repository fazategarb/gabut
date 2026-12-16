import { useCallback, useEffect, useState } from 'react';
import { EmergencyBanner } from './components/EmergencyBanner';
import { ImageUpload } from './components/ImageUpload';
import { WebcamFeed } from './components/WebcamFeed';
import type { Detection, HealthResponse } from './types/detection';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const WS_URL = API_URL.replace(/^http/, 'ws') + '/ws/predict';

type InputMode = 'webcam' | 'upload';

export function App() {
  const [mode, setMode] = useState<InputMode>('webcam');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [hasEmergency, setHasEmergency] = useState(false);

  const handleResult = useCallback((nextDetections: Detection[], emergency: boolean) => {
    setDetections(nextDetections);
    setHasEmergency(emergency);
  }, []);

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_URL}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data: HealthResponse = await res.json();
        if (active) {
          setHealth(data);
          setApiError(null);
        }
      } catch {
        if (active) {
          setHealth(null);
          setApiError('Backend API tidak terjangkau di ' + API_URL);
        }
      }
    };
    void checkHealth();
    return () => {
      active = false;
    };
  }, []);

  const switchMode = (nextMode: InputMode) => {
    setMode(nextMode);
    setDetections([]);
    setHasEmergency(false);
  };

  return (
    <div className="mx-auto flex min-h-screen max-w-4xl flex-col gap-5 px-4 py-6">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">
            GABUT — Gesture Detection
          </h1>
          <p className="text-xs text-slate-400">
            YOLOv8 ONNX Multi-Platform Client (Web)
          </p>
        </div>

        <span
          className={`rounded-full px-3 py-1 text-xs font-medium ${
            health?.model_loaded
              ? 'bg-emerald-950 text-emerald-300 ring-1 ring-emerald-500/40'
              : 'bg-amber-950 text-amber-300 ring-1 ring-amber-500/40'
          }`}
        >
          {apiError
            ? 'API Offline'
            : health?.model_loaded
              ? 'Model ONNX Siap'
              : 'Model ONNX Belum Tersedia'}
        </span>
      </header>

      {(apiError || (health && !health.model_loaded && health.detail)) && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/40 px-4 py-3 text-xs text-amber-200">
          {apiError || health?.detail}
        </div>
      )}

      <div className="flex gap-2">
        <button
          type="button"
          onClick={() => switchMode('webcam')}
          className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
            mode === 'webcam'
              ? 'bg-slate-100 text-slate-900'
              : 'bg-slate-900 text-slate-300 hover:bg-slate-800'
          }`}
        >
          Webcam Live
        </button>
        <button
          type="button"
          onClick={() => switchMode('upload')}
          className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
            mode === 'upload'
              ? 'bg-slate-100 text-slate-900'
              : 'bg-slate-900 text-slate-300 hover:bg-slate-800'
          }`}
        >
          Unggah Gambar
        </button>
      </div>

      <EmergencyBanner hasEmergency={hasEmergency} detections={detections} />

      <main className="flex-1">
        {mode === 'webcam' ? (
          <WebcamFeed wsUrl={WS_URL} onResult={handleResult} />
        ) : (
          <ImageUpload apiUrl={API_URL} onResult={handleResult} />
        )}
      </main>

      <footer className="border-t border-slate-800 pt-3 text-center text-xs text-slate-500">
        Purwarupa Tugas Akhir Deep Learning — tidak untuk penggunaan keselamatan kritis tanpa validasi lanjutan.
      </footer>
    </div>
  );
}

export default App;
