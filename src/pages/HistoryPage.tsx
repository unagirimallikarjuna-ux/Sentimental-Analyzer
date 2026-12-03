import React, { useEffect, useState } from 'react';
import { ExternalLink, Loader2, Trash2 } from 'lucide-react';
import {
  clearAllHistory,
  deleteHistoryItem,
  fetchAnalysisSummary,
  fetchHistory,
} from '../services/api';
import type { AnalysisSummary, HistoryItem } from '../types/sentiment';

interface HistoryPageProps {
  onOpenAnalysis: (summary: AnalysisSummary) => void;
}

export const HistoryPage: React.FC<HistoryPageProps> = ({ onOpenAnalysis }) => {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [openingId, setOpeningId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchHistory();
      setItems(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load prediction history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleOpen = async (id: string) => {
    setOpeningId(id);
    setError(null);
    try {
      const res = await fetchAnalysisSummary(id);
      if (res.analysis) {
        onOpenAnalysis(res.analysis);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to open saved analysis.');
    } finally {
      setOpeningId(null);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteHistoryItem(id);
      setItems((prev) => prev.filter((item) => item.analysis_id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete entry.');
    }
  };

  const handleClearAll = async () => {
    try {
      await clearAllHistory();
      setItems([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to clear history.');
    }
  };

  return (
    <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-slate-800">
        <div>
          <h1 className="text-xl font-bold text-white">Prediction History</h1>
          <p className="mt-1 text-sm text-slate-300">
            Re-open any previous image OCR or dataset sentiment analysis run in the dashboard.
          </p>
        </div>
        {items.length > 0 && (
          <button
            type="button"
            onClick={handleClearAll}
            className="px-3.5 py-2 text-xs font-medium text-red-300 bg-red-500/15 border border-red-500/30 hover:bg-red-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0 self-start"
          >
            Clear All History
          </button>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="px-4 py-3 text-sm text-red-200 bg-red-950/60 border border-red-500/40 rounded-lg"
        >
          {error}
        </div>
      )}

      {loading ? (
        <div className="py-10 flex items-center justify-center gap-2 text-sm text-slate-300">
          <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
          <span>Loading saved analyses...</span>
        </div>
      ) : items.length === 0 ? (
        <div className="py-12 text-center text-sm text-slate-400">
          No saved analysis runs yet. Analyze an image or dataset to record it here.
        </div>
      ) : (
        <div className="overflow-x-auto border border-slate-800 rounded-lg">
          <table className="min-w-full divide-y divide-slate-800 text-xs">
            <thead className="bg-[#090F1D]">
              <tr>
                <th className="px-4 py-3 text-left font-semibold text-slate-300">Source</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-300">Type</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-300">Model</th>
                <th className="px-4 py-3 text-right font-semibold text-slate-300">Processed</th>
                <th className="px-4 py-3 text-right font-semibold text-slate-300">Pos / Neg / Neu</th>
                <th className="px-4 py-3 text-right font-semibold text-slate-300">Accuracy</th>
                <th className="px-4 py-3 text-right font-semibold text-slate-300">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 bg-[#0E172A] tabular-nums">
              {items.map((item) => (
                <tr key={item.analysis_id} className="hover:bg-slate-800/50">
                  <td className="px-4 py-3">
                    <p className="font-medium text-slate-100">{item.source_name}</p>
                    <p className="text-[11px] text-slate-400">
                      {new Date(item.created_at).toLocaleString()}
                    </p>
                  </td>
                  <td className="px-4 py-3 capitalize text-slate-300">
                    {item.source_type}
                  </td>
                  <td className="px-4 py-3 text-slate-300">
                    {item.model_name}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold text-white">
                    {item.total_processed.toLocaleString()}
                  </td>
                  <td className="px-4 py-3 text-right whitespace-nowrap">
                    <span className="text-emerald-400 font-medium">{item.positive_count}</span>
                    <span className="text-slate-500"> / </span>
                    <span className="text-red-400 font-medium">{item.negative_count}</span>
                    <span className="text-slate-500"> / </span>
                    <span className="text-orange-400 font-medium">{item.neutral_count}</span>
                  </td>
                  <td className="px-4 py-3 text-right text-slate-300">
                    {item.has_evaluation && item.accuracy !== null
                      ? `${(item.accuracy * 100).toFixed(2)}%`
                      : 'Unlabeled'}
                  </td>
                  <td className="px-4 py-3 text-right whitespace-nowrap">
                    <div className="inline-flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleOpen(item.analysis_id)}
                        disabled={openingId === item.analysis_id}
                        className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-blue-300 bg-blue-500/15 border border-blue-500/30 hover:bg-blue-500/25 rounded-md"
                      >
                        <ExternalLink className="w-3 h-3" />
                        <span>Open</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDelete(item.analysis_id)}
                        aria-label={`Delete ${item.source_name}`}
                        className="p-1 text-slate-400 hover:text-red-400 rounded"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
