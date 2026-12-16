import { useRef, useState, type ChangeEvent } from 'react';
import type { Detection, PredictionResponse } from '../types/detection';
import { drawDetections } from '../utils/drawDetections';

interface ImageUploadProps {
  apiUrl: string;
  onResult: (detections: Detection[], hasEmergency: boolean) => void;
}

export function ImageUpload({ apiUrl, onResult }: ImageUploadProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [hasImage, setHasImage] = useState(false);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setLoading(true);
    setErrorMsg(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const res = await fetch(`${apiUrl}/predict`, {
        method: 'POST',
        body: formData,
      });

      const data: PredictionResponse & { detail?: string } = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      const img = new Image();
      const objectUrl = URL.createObjectURL(file);
      img.onload = () => {
        const canvas = canvasRef.current;
        if (canvas) {
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0);
            drawDetections(ctx, data.detections);
          }
        }
        URL.revokeObjectURL(objectUrl);
        setHasImage(true);
        setLatencyMs(data.inference_ms ?? null);
        onResult(data.detections, data.has_emergency);
      };
      img.src = objectUrl;
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal memproses gambar.');
      onResult([], false);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="inline-flex cursor-pointer items-center rounded-lg bg-sky-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-sky-500">
          <span>{loading ? 'Memproses...' : 'Pilih Gambar Gesture'}</span>
          <input
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            disabled={loading}
            className="hidden"
          />
        </label>

        {latencyMs !== null && (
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
        <canvas
          ref={canvasRef}
          className={`max-h-full max-w-full object-contain ${hasImage ? 'block' : 'hidden'}`}
        />
        {!hasImage && (
          <p className="text-sm text-slate-400">
            Unggah gambar (.jpg / .png) untuk menguji deteksi gesture
          </p>
        )}
      </div>
    </div>
  );
}
