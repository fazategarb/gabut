export interface Detection {
  class_id: number;
  label: string;
  confidence: number;
  bbox: [number, number, number, number];
  is_emergency: boolean;
}

export interface PredictionResponse {
  detections: Detection[];
  has_emergency: boolean;
  inference_ms?: number;
  image_width?: number;
  image_height?: number;
  error?: string;
  code?: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_path: string;
  classes: string[];
  input_size: number;
  detail: string | null;
}
