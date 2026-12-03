import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FileSpreadsheet,
  Loader2,
  Upload,
} from 'lucide-react';
import {
  analyzeDataset,
  fetchSampleFileAsFile,
  previewDataset,
} from '../services/api';
import type { AnalysisSummary, DatasetPreview } from '../types/sentiment';
import { validateDatasetFileClient } from '../utils/dashboardHelpers';

interface DatasetAnalysisPageProps {
  onAnalysisComplete: (summary: AnalysisSummary) => void;
}

export const DatasetAnalysisPage: React.FC<DatasetAnalysisPageProps> = ({
  onAnalysisComplete,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const [textColumn, setTextColumn] = useState('');
  const [labelColumn, setLabelColumn] = useState('');
  const [dateColumn, setDateColumn] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const loadFile = async (file: File) => {
    setError(null);
    const clientErr = validateDatasetFileClient(file);
    if (clientErr) {
      setError(clientErr);
      setSelectedFile(null);
      setPreview(null);
      return;
    }

    setSelectedFile(file);
    setPreviewLoading(true);
    try {
      const data = await previewDataset(file);
      setPreview(data);
      setTextColumn(data.suggested_text_column || data.columns[0] || '');
      setLabelColumn(data.suggested_label_column || '');
      setDateColumn(data.suggested_date_column || '');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to parse dataset.');
      setSelectedFile(null);
      setPreview(null);
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleLoadExample = async (kind: 'csv' | 'xlsx', filename: string) => {
    setError(null);
    try {
      const file = await fetchSampleFileAsFile(kind, filename);
      await loadFile(file);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load example file.');
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) {
      loadFile(e.dataTransfer.files[0]);
    }
  };

  const handleRunAnalysis = async () => {
    if (!selectedFile || !textColumn) {
      setError('Upload a dataset and select a text column first.');
      return;
    }
    setAnalyzing(true);
    setProgress(15);
    setError(null);
    try {
      const summary = await analyzeDataset(
        selectedFile,
        textColumn,
        labelColumn || null,
        dateColumn || null,
        (pct) => setProgress(pct),
      );
      onAnalysisComplete(summary);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to process dataset.');
    } finally {
      setAnalyzing(false);
    }
  };

  const missingInSelectedText =
    preview && textColumn ? (preview.missing_by_column[textColumn] ?? 0) : 0;

  return (
    <div className="space-y-6">
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-6">
          <div>
            <h1 className="text-xl font-bold text-white">
              CSV / Excel Dataset Upload &amp; Analysis
            </h1>
            <p className="mt-1 text-sm text-slate-300">
              Upload .csv, .xlsx, or .xls files. Inspect columns with Pandas, select
              your text field, and optionally map ground-truth labels or timestamps.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => handleLoadExample('csv', 'example_airline_tweets.csv')}
              className="px-3 py-1.5 text-xs font-medium text-blue-300 bg-blue-500/15 border border-blue-500/30 hover:bg-blue-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Example CSV (12 rows)
            </button>
            <button
              type="button"
              onClick={() => handleLoadExample('xlsx', 'example_airline_tweets.xlsx')}
              className="px-3 py-1.5 text-xs font-medium text-yellow-300 bg-yellow-500/15 border border-yellow-500/30 hover:bg-yellow-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Example Excel (.xlsx)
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
              ? 'border-emerald-400 bg-emerald-500/10'
              : 'border-slate-700 bg-[#090F1D] hover:border-slate-500'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv,.xlsx,.xls,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,application/vnd.ms-excel"
            className="hidden"
            aria-label="Upload CSV or Excel file"
            onChange={(e) => {
              if (e.target.files?.[0]) {
                loadFile(e.target.files[0]);
                e.target.value = '';
              }
            }}
          />
          <div className="mx-auto w-12 h-12 rounded-xl bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400 mb-3">
            <Upload className="w-5 h-5" />
          </div>
          <p className="text-sm font-medium text-slate-100">
            Drag and drop a CSV or Excel dataset here
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Supports .csv, .xlsx, .xls · Up to 25 MB / 50,000 rows
          </p>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="mt-4 inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-emerald-300 bg-emerald-500/15 border border-emerald-500/30 hover:bg-emerald-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            <FileSpreadsheet className="w-4 h-4" />
            <span>Browse Dataset File</span>
          </button>
        </div>

        {previewLoading && (
          <div className="mt-4 flex items-center gap-2 text-sm text-slate-300">
            <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
            <span>Reading dataset with Pandas and detecting columns...</span>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-3 px-4 py-3 text-sm text-red-200 bg-red-950/60 border border-red-500/40 rounded-lg"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {preview && (
        <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-slate-800">
            <div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                <h2 className="text-base font-semibold text-white">
                  {preview.filename}
                </h2>
              </div>
              <p className="mt-1 text-xs text-slate-400 tabular-nums">
                {preview.total_rows.toLocaleString()} rows · {preview.total_columns} columns ·{' '}
                {preview.duplicate_rows.toLocaleString()} duplicate row(s) detected ·{' '}
                {missingInSelectedText.toLocaleString()} missing value(s) in selected text column
              </p>
            </div>
            <button
              type="button"
              onClick={handleRunAnalysis}
              disabled={analyzing || !textColumn}
              className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-600 hover:bg-blue-500 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              {analyzing && <Loader2 className="w-4 h-4 animate-spin" />}
              <span>
                {analyzing ? 'Processing Dataset...' : 'Run Sentiment Analysis'}
              </span>
            </button>
          </div>

          {analyzing && (
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs text-slate-300 tabular-nums">
                <span>Preprocessing rows and predicting sentiment</span>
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

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label
                htmlFor="select-text-column"
                className="block text-xs font-semibold text-slate-300 mb-1.5"
              >
                Text Column (Required)
              </label>
              <select
                id="select-text-column"
                value={textColumn}
                onChange={(e) => setTextColumn(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                {preview.columns.map((col) => (
                  <option key={col} value={col}>
                    {col}
                    {col === preview.suggested_text_column ? ' (auto-detected)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="select-label-column"
                className="block text-xs font-semibold text-slate-300 mb-1.5"
              >
                Ground-Truth Label Column (Optional)
              </label>
              <select
                id="select-label-column"
                value={labelColumn}
                onChange={(e) => setLabelColumn(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                <option value="">None (Unlabeled Prediction Only)</option>
                {preview.columns
                  .filter((col) => col !== textColumn)
                  .map((col) => (
                    <option key={col} value={col}>
                      {col}
                      {col === preview.suggested_label_column ? ' (auto-detected)' : ''}
                    </option>
                  ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="select-date-column"
                className="block text-xs font-semibold text-slate-300 mb-1.5"
              >
                Date / Time Column (Optional Trends)
              </label>
              <select
                id="select-date-column"
                value={dateColumn}
                onChange={(e) => setDateColumn(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                <option value="">None (Skip Trend Chart)</option>
                {preview.columns
                  .filter((col) => col !== textColumn && col !== labelColumn)
                  .map((col) => (
                    <option key={col} value={col}>
                      {col}
                      {col === preview.suggested_date_column ? ' (auto-detected)' : ''}
                    </option>
                  ))}
              </select>
            </div>
          </div>

          <div>
            <h3 className="text-sm font-semibold text-white mb-3">
              Dataset Preview (First {preview.preview_rows.length} Rows)
            </h3>
            <div className="overflow-x-auto border border-slate-800 rounded-lg">
              <table className="min-w-full divide-y divide-slate-800 text-xs">
                <thead className="bg-[#090F1D]">
                  <tr>
                    {preview.columns.map((col) => (
                      <th
                        key={col}
                        scope="col"
                        className={`px-3 py-2.5 text-left font-semibold whitespace-nowrap ${
                          col === textColumn
                            ? 'text-blue-300 bg-blue-500/15'
                            : col === labelColumn
                              ? 'text-emerald-300 bg-emerald-500/15'
                              : 'text-slate-300'
                        }`}
                      >
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 bg-[#0E172A]">
                  {preview.preview_rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/50">
                      {preview.columns.map((col) => (
                        <td
                          key={col}
                          className="px-3 py-2 text-slate-300 max-w-xs truncate"
                          title={row[col] || ''}
                        >
                          {row[col] || <span className="text-slate-500">empty</span>}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
