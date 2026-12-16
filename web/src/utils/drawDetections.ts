import type { Detection } from '../types/detection';

const EMERGENCY_COLOR = '#ef4444';
const OPERATIONAL_COLOR = '#10b981';

/**
 * Draws YOLOv8 bounding boxes and labels onto a 2D canvas context.
 */
export function drawDetections(
  ctx: CanvasRenderingContext2D,
  detections: Detection[],
  scaleX = 1,
  scaleY = 1
): void {
  ctx.lineWidth = 2.5;
  ctx.font = '600 14px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'top';

  for (const det of detections) {
    const [rawX1, rawY1, rawX2, rawY2] = det.bbox;
    const x1 = rawX1 * scaleX;
    const y1 = rawY1 * scaleY;
    const w = (rawX2 - rawX1) * scaleX;
    const h = (rawY2 - rawY1) * scaleY;

    const color = det.is_emergency ? EMERGENCY_COLOR : OPERATIONAL_COLOR;
    const text = `${det.label} ${(det.confidence * 100).toFixed(0)}%`;

    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, w, h);

    const metrics = ctx.measureText(text);
    const padX = 6;
    const padY = 4;
    const boxH = 22;
    const labelY = y1 >= boxH ? y1 - boxH : y1;

    ctx.fillStyle = color;
    ctx.fillRect(x1, labelY, metrics.width + padX * 2, boxH);

    ctx.fillStyle = '#ffffff';
    ctx.fillText(text, x1 + padX, labelY + padY);
  }
}
