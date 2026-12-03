import type {
  AnalysisSummary,
  AnalyzeTextResponse,
  DatasetPreview,
  HealthResponse,
  HistoryItem,
} from '../types/sentiment';

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) {
        message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      const txt = await res.text();
      if (txt) message = txt;
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

function uploadWithProgress<T>(
  url: string,
  formData: FormData,
  onProgress?: (pct: number) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url, true);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        const pct = Math.round((event.loaded / event.total) * 70);
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      if (onProgress) onProgress(100);
      try {
        const parsed = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as T);
        } else {
          reject(new Error(parsed?.detail || `Upload failed (${xhr.status})`));
        }
      } catch {
        reject(new Error(`Server returned an unexpected response (${xhr.status}).`));
      }
    };

    xhr.onerror = () => {
      reject(new Error('Network error while communicating with the analysis backend.'));
    };

    xhr.send(formData);
  });
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  return handleResponse<HealthResponse>(res);
}

export async function analyzeText(text: string): Promise<AnalyzeTextResponse> {
  const res = await fetch('/api/analyze-text', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  return handleResponse<AnalyzeTextResponse>(res);
}

export function analyzeImages(
  files: File[],
  onProgress?: (pct: number) => void,
): Promise<AnalysisSummary> {
  const form = new FormData();
  for (const f of files) {
    form.append('files', f);
  }
  return uploadWithProgress<AnalysisSummary>('/api/analyze-image', form, onProgress);
}

export async function previewDataset(file: File): Promise<DatasetPreview> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch('/api/preview-dataset', {
    method: 'POST',
    body: form,
  });
  return handleResponse<DatasetPreview>(res);
}

export function analyzeDataset(
  file: File,
  textColumn: string,
  labelColumn?: string | null,
  dateColumn?: string | null,
  onProgress?: (pct: number) => void,
): Promise<AnalysisSummary> {
  const form = new FormData();
  form.append('file', file);
  form.append('text_column', textColumn);
  if (labelColumn) form.append('label_column', labelColumn);
  if (dateColumn) form.append('date_column', dateColumn);
  return uploadWithProgress<AnalysisSummary>('/api/analyze-dataset', form, onProgress);
}

export async function fetchAnalysisSummary(analysisId?: string): Promise<{
  has_analysis: boolean;
  analysis: AnalysisSummary | null;
}> {
  const url = analysisId
    ? `/api/analysis-summary?analysis_id=${encodeURIComponent(analysisId)}`
    : '/api/analysis-summary';
  const res = await fetch(url);
  return handleResponse(res);
}

export async function fetchHistory(): Promise<{ items: HistoryItem[] }> {
  const res = await fetch('/api/history');
  return handleResponse(res);
}

export async function deleteHistoryItem(analysisId: string): Promise<void> {
  const res = await fetch(`/api/history/${encodeURIComponent(analysisId)}`, {
    method: 'DELETE',
  });
  await handleResponse(res);
}

export async function clearAllHistory(): Promise<void> {
  const res = await fetch('/api/history', { method: 'DELETE' });
  await handleResponse(res);
}

export async function fetchModelInfo(): Promise<Record<string, any>> {
  const res = await fetch('/api/model-info');
  return handleResponse(res);
}

export async function switchActiveModel(origin: 'original' | 'custom_trained'): Promise<Record<string, any>> {
  const res = await fetch('/api/switch-model', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ origin }),
  });
  return handleResponse(res);
}

export function trainCustomModel(
  file: File,
  textColumn: string,
  labelColumn: string,
  algorithm: string,
  onProgress?: (pct: number) => void,
): Promise<Record<string, any>> {
  const form = new FormData();
  form.append('file', file);
  form.append('text_column', textColumn);
  form.append('label_column', labelColumn);
  form.append('algorithm', algorithm);
  return uploadWithProgress('/api/train-model', form, onProgress);
}

export async function fetchSampleFileAsFile(
  kind: 'csv' | 'xlsx' | 'png' | 'jpg',
  filename: string,
): Promise<File> {
  const res = await fetch(`/api/sample-file/${kind}`);
  if (!res.ok) {
    throw new Error(`Could not fetch sample file (${res.status})`);
  }
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type });
}

export function getDownloadUrl(analysisId: string, format: 'csv' | 'xlsx'): string {
  return `/api/download-results?analysis_id=${encodeURIComponent(analysisId)}&format=${format}`;
}
