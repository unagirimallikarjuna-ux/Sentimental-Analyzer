import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Image as ImageIcon,
  Loader2,
  Trash2,
  Upload,
} from 'lucide-react';
import { analyzeImages, fetchSampleFileAsFile } from '../services/api';
import type { AnalysisSummary } from '../types/sentiment';
import { validateImageFileClient } from '../utils/dashboardHelpers';

interface ImageAnalysisPageProps {
  onAnalysisComplete: (summary: AnalysisSummary) => void;
}

interface QueuedImage {
  id: string;
  file: File;
  previewUrl: string;
}

export const ImageAnalysisPage: React.FC<ImageAnalysisPageProps> = ({
  onAnalysisComplete,
}) => {
  const [queue, setQueue] = useState<QueuedImage[]>([]);
  const [dragActive, setDragActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      queue.forEach((item) => URL.revokeObjectURL(item.previewUrl));
    };
  }, [queue]);

  const addFiles = (files: FileList | File[]) => {
    setError(null);
    const list = Array.from(files);
    const validationErrors: string[] = [];
    const accepted: QueuedImage[] = [];

    for (const file of list) {
      const err = validateImageFileClient(file);
      if (err) {
        validationErrors.push(err);
      } else {
        accepted.push({
          id: `${file.name}-${file.size}-${Math.random().toString(36).slice(2, 8)}`,
          file,
          previewUrl: URL.createObjectURL(file),
        });
      }
    }

    if (validationErrors.length > 0) {
      setError(validationErrors.join(' '));
    }
    if (accepted.length > 0) {
      setQueue((prev) => [...prev, ...accepted].slice(0, 20));
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files?.length) {
      addFiles(e.dataTransfer.files);
    }
  };

  const removeImage = (id: string) => {
    setQueue((prev) => {
      const target = prev.find((i) => i.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((i) => i.id !== id);
    });
  };

  const clearQueue = () => {
    queue.forEach((item) => URL.revokeObjectURL(item.previewUrl));
    setQueue([]);
    setError(null);
  };

  const handleLoadExample = async (kind: 'png' | 'jpg', filename: string) => {
    setError(null);
    try {
      const file = await fetchSampleFileAsFile(kind, filename);
      addFiles([file]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load example image.');
    }
  };

  const handleAnalyze = async () => {
    if (queue.length === 0) {
      setError('Select or drop at least one PNG, JPG, or JPEG image before running OCR.');
      return;
    }
    setLoading(true);
    setProgress(10);
    setError(null);
    try {
      const summary = await analyzeImages(
        queue.map((q) => q.file),
        (pct) => setProgress(pct),
      );
      onAnalysisComplete(summary);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not extract readable text from the uploaded image(s).',
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-6">
          <div>
            <h1 className="text-xl font-bold text-white">
              Image Upload &amp; OCR Sentiment Analysis
            </h1>
            <p className="mt-1 text-sm text-slate-300">
              Upload PNG, JPG, or JPEG images. Tesseract OCR extracts text from each
              image and passes it through the trained NLP sentiment model.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => handleLoadExample('png', 'example_positive_review.png')}
              className="px-3 py-1.5 text-xs font-medium text-emerald-300 bg-emerald-500/15 border border-emerald-500/30 hover:bg-emerald-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Example Positive PNG
            </button>
            <button
              type="button"
              onClick={() => handleLoadExample('jpg', 'example_negative_complaint.jpg')}
              className="px-3 py-1.5 text-xs font-medium text-red-300 bg-red-500/15 border border-red-500/30 hover:bg-red-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Example Negative JPG
            </button>
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors ${
            dragActive
              ? 'border-blue-400 bg-blue-500/10'
              : 'border-slate-700 bg-[#090F1D] hover:border-slate-500'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".png,.jpg,.jpeg,image/png,image/jpeg"
            multiple
            className="hidden"
            aria-label="Upload PNG, JPG, or JPEG images"
            onChange={(e) => {
              if (e.target.files?.length) {
                addFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <div className="mx-auto w-12 h-12 rounded-xl bg-blue-500/15 border border-blue-500/30 flex items-center justify-center text-blue-400 mb-3">
            <Upload className="w-5 h-5" />
          </div>
          <p className="text-sm font-medium text-slate-100">
            Drag and drop PNG, JPG, or JPEG images here
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Up to 20 images per batch · Max 10 MB per image · Extracted text only
          </p>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="mt-4 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-blue-300 bg-blue-500/15 border border-blue-500/30 hover:bg-blue-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            <ImageIcon className="w-4 h-4" />
            <span>Browse Image Files</span>
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-3 px-4 py-3 text-sm text-red-200 bg-red-950/60 border border-red-500/40 rounded-lg"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
            <span>{error}</span>
          </div>
        )}

        {queue.length > 0 && (
          <div className="mt-6 pt-6 border-t border-slate-800 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-white tabular-nums">
                Selected Images ({queue.length})
              </h2>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={clearQueue}
                  disabled={loading}
                  className="px-3 py-1.5 text-xs font-medium text-slate-300 hover:text-white hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0"
                >
                  Clear All
                </button>
                <button
                  type="button"
                  onClick={handleAnalyze}
                  disabled={loading}
                  className="inline-flex items-center gap-2 px-5 py-2 text-sm font-medium text-white bg-blue-600 hover:bg-blue-500 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0"
                >
                  {loading && <Loader2 className="w-4 h-4 animate-spin" />}
                  <span>
                    {loading ? 'Extracting Text & Analyzing...' : 'Extract Text & Analyze Sentiment'}
                  </span>
                </button>
              </div>
            </div>

            {loading && (
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs text-slate-300 tabular-nums">
                  <span>Running Tesseract OCR &amp; Linear SVM classification</span>
                  <span>{progress}%</span>
                </div>
                <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-500 transition-all duration-200"
                    style={{ width: `${progress}%` }}
                  />
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {queue.map((item) => (
                <div
                  key={item.id}
                  className="border border-slate-800 rounded-lg overflow-hidden bg-[#090F1D] flex flex-col"
                >
                  <div className="h-44 bg-slate-900/90 border-b border-slate-800 flex items-center justify-center p-2">
                    <img
                      src={item.previewUrl}
                      alt={`Preview of ${item.file.name}`}
                      className="max-h-full max-w-full object-contain rounded"
                    />
                  </div>
                  <div className="px-3 py-2.5 flex items-center justify-between gap-2 bg-[#0E172A]">
                    <div className="min-w-0">
                      <p className="text-xs font-medium text-slate-100 truncate">
                        {item.file.name}
                      </p>
                      <p className="text-xs text-slate-400 tabular-nums">
                        {(item.file.size / 1024).toFixed(1)} KB
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => removeImage(item.id)}
                      aria-label={`Remove ${item.file.name}`}
                      className="p-1.5 text-slate-400 hover:text-red-400 rounded-md"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
