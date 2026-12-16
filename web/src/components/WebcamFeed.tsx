import { useEffect, useRef, useState } from 'react';
import type { Detection, PredictionResponse } from '../types/detection';
import { drawDetections } from '../utils/drawDetections';

interface WebcamFeedProps {
  wsUrl: string;
  onResult: (detections: Detection[], hasEmergency: boolean) => void;
}

export function WebcamFeed({ wsUrl, onResult }: WebcamFeedProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const inFlightRef = useRef(false);

  const [active, setActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  useEffect(() => {
    if (!active) {
      return;
    }

    let cancelled = false;
    let stream: MediaStream | null = null;
    let timerId: number | null = null;

    const start = async () => {
      try {
        setErrorMsg(null);
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = stream;
        await video.play();

        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;

        ws.onmessage = (event) => {
          inFlightRef.current = false;
          const data: PredictionResponse = JSON.parse(event.data);
          if (data.error) {
            setErrorMsg(data.error);
            onResult([], false);
            return;
          }
          setErrorMsg(null);
          if (typeof data.inference_ms === 'number') {
            setLatencyMs(data.inference_ms);
          }

          const overlay = overlayRef.current;
          const v = videoRef.current;
          if (overlay && v && v.videoWidth > 0 && v.videoHeight > 0) {
            if (overlay.width !== v.videoWidth || overlay.height !== v.videoHeight) {
              overlay.width = v.videoWidth;
              overlay.height = v.videoHeight;
            }
            const ctx = overlay.getContext('2d');
            if (ctx) {
              ctx.clearRect(0, 0, overlay.width, overlay.height);
              drawDetections(ctx, data.detections);
            }
          }
          onResult(data.detections, data.has_emergency);
        };

        ws.onerror = () => {
          inFlightRef.current = false;
          setErrorMsg('Koneksi WebSocket ke API gagal. Pastikan backend berjalan.');
        };

        timerId = window.setInterval(() => {
          const v = videoRef.current;
          if (
            !v ||
            v.readyState < 2 ||
            !wsRef.current ||
            wsRef.current.readyState !== WebSocket.OPEN ||
            inFlightRef.current
          ) {
            return;
          }

          if (!captureCanvasRef.current) {
            captureCanvasRef.current = document.createElement('canvas');
          }
          const cap = captureCanvasRef.current;
          cap.width = v.videoWidth;
          cap.height = v.videoHeight;
          const capCtx = cap.getContext('2d');
          if (!capCtx) return;

          capCtx.drawImage(v, 0, 0, cap.width, cap.height);
          inFlightRef.current = true;
          cap.toBlob(
            (blob) => {
              if (!blob || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
                inFlightRef.current = false;
                return;
              }
              wsRef.current.send(blob);
            },
            'image/jpeg',
            0.8
          );
        }, 70);
      } catch (err) {
        setErrorMsg(
          err instanceof Error ? err.message : 'Kamera tidak dapat diakses.'
        );
        setActive(false);
      }
    };

    void start();

    return () => {
      cancelled = true;
      inFlightRef.current = false;
      if (timerId !== null) window.clearInterval(timerId);
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
      const overlay = overlayRef.current;
      if (overlay) {
        overlay.getContext('2d')?.clearRect(0, 0, overlay.width, overlay.height);
      }
    };
  }, [active, wsUrl, onResult]);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={() => setActive((prev) => !prev)}
          className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
            active
              ? 'bg-rose-600 text-white hover:bg-rose-500'
              : 'bg-emerald-600 text-white hover:bg-emerald-500'
          }`}
        >
          {active ? 'Hentikan Kamera' : 'Mulai Kamera Live'}
        </button>

        {latencyMs !== null && active && (
          <span className="rounded-md bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-300">
            Inferensi: {latencyMs.toFixed(1)} ms
          </span>
        )}
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-950/50 px-3 py-2 text-xs text-amber-200">
          {errorMsg}
        </div>
      )}

      <div className="relative flex aspect-video w-full items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-900">
        <video
          ref={videoRef}
          playsInline
          muted
          className="h-full w-full object-contain"
        />
        <canvas
          ref={overlayRef}
          className="pointer-events-none absolute inset-0 h-full w-full object-contain"
        />
        {!active && (
          <p className="absolute text-sm text-slate-400">
            Klik &ldquo;Mulai Kamera Live&rdquo; untuk deteksi gesture real-time
          </p>
        )}
      </div>
    </div>
  );
}
