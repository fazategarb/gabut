import type { Detection } from '../types/detection';

interface EmergencyBannerProps {
  hasEmergency: boolean;
  detections: Detection[];
}

export function EmergencyBanner({ hasEmergency, detections }: EmergencyBannerProps) {
  if (hasEmergency) {
    return (
      <div
        role="alert"
        className="flex items-center justify-between rounded-xl border border-red-500/60 bg-red-950/80 px-4 py-3 text-red-100 shadow-lg shadow-red-950/40"
      >
        <div className="flex items-center gap-3">
          <span className="inline-flex h-3 w-3 animate-ping rounded-full bg-red-400" />
          <div>
            <p className="text-sm font-bold tracking-wide uppercase">
              Peringatan Darurat: Help Me Terdeteksi
            </p>
            <p className="text-xs text-red-200/90">
              Isyarat bantuan darurat aktif pada kamera atau gambar uji.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const topLabel = detections[0]
    ? `${detections[0].label} (${(detections[0].confidence * 100).toFixed(0)}%)`
    : 'Menunggu deteksi gesture...';

  return (
    <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-2.5 text-sm text-slate-300">
      <span>Status: <strong className="font-medium text-emerald-400">{topLabel}</strong></span>
      <span className="text-xs text-slate-400">
        {detections.length} objek terdeteksi
      </span>
    </div>
  );
}
