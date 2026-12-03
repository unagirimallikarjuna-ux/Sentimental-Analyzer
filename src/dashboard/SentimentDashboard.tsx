import React, { useMemo, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Download,
  FileSpreadsheet,
  FileText,
  RotateCcw,
  Search,
  X,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { getDownloadUrl } from '../services/api';
import type {
  AnalysisRecord,
  AnalysisSummary,
  AppPage,
  SentimentLabel,
} from '../types/sentiment';
import {
  extractFilterableMetadataFields,
  filterAndSortRecords,
  getSentimentStyles,
  type SortDirection,
  type SortField,
} from '../utils/dashboardHelpers';
import { exportDashboardPdf } from '../utils/pdfExport';

interface SentimentDashboardProps {
  summary: AnalysisSummary | null;
  onClearAnalysis: () => void;
  onNavigate: (page: AppPage) => void;
}

const SENTIMENT_HEX: Record<SentimentLabel, string> = {
  positive: '#22C55E', // Green
  negative: '#EF4444', // Red
  neutral: '#F97316',  // Orange
};

const DARK_TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: '#090F1D',
  borderColor: '#334155',
  borderRadius: '8px',
  color: '#F8FAFC',
  fontSize: '12px',
};

export const SentimentDashboard: React.FC<SentimentDashboardProps> = ({
  summary,
  onClearAnalysis,
  onNavigate,
}) => {
  const [sentimentFilter, setSentimentFilter] = useState<'all' | SentimentLabel>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [metaFilterCol, setMetaFilterCol] = useState('');
  const [metaFilterVal, setMetaFilterVal] = useState('all');
  const [sortField, setSortField] = useState<SortField>('row_index');
  const [sortDirection, setSortDirection] = useState<SortDirection>('asc');
  const [wordClass, setWordClass] = useState<SentimentLabel>('negative');
  const [selectedRecord, setSelectedRecord] = useState<AnalysisRecord | null>(null);
  const [pageSize, setPageSize] = useState(25);

  const metadataFields = useMemo(
    () => (summary ? extractFilterableMetadataFields(summary.records) : []),
    [summary],
  );

  const activeMetaFieldObj = useMemo(() => {
    if (!metadataFields.length) return null;
    const chosen = metadataFields.find((m) => m.field === metaFilterCol) || metadataFields[0];
    return chosen;
  }, [metadataFields, metaFilterCol]);

  const filteredRecords = useMemo(() => {
    if (!summary) return [];
    return filterAndSortRecords(summary.records, {
      sentimentFilter,
      searchQuery,
      metadataFilterColumn: activeMetaFieldObj?.field,
      metadataFilterValue: metaFilterVal,
      sortField,
      sortDirection,
    });
  }, [
    summary,
    sentimentFilter,
    searchQuery,
    activeMetaFieldObj,
    metaFilterVal,
    sortField,
    sortDirection,
  ]);

  if (!summary) {
    return (
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-10 text-center max-w-2xl mx-auto">
        <h1 className="text-xl font-bold text-white">No Active Analysis Yet</h1>
        <p className="mt-2 text-sm text-slate-300">
          Upload an image with readable text for OCR extraction or upload a CSV/Excel
          dataset to populate the Sentiment Analytics Dashboard.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-3">
          <button
            type="button"
            onClick={() => onNavigate('image-upload')}
            className="px-4 py-2 text-sm font-medium text-white bg-blue-600 hover:bg-blue-500 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            Analyze Image (OCR)
          </button>
          <button
            type="button"
            onClick={() => onNavigate('dataset-upload')}
            className="px-4 py-2 text-sm font-medium text-emerald-300 bg-emerald-500/15 border border-emerald-500/30 hover:bg-emerald-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            Analyze CSV / Excel Dataset
          </button>
        </div>
      </section>
    );
  }

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDirection((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortField(field);
      setSortDirection('asc');
    }
  };

  const renderSortIcon = (field: SortField) => {
    if (sortField !== field) return <ArrowUpDown className="w-3.5 h-3.5 text-slate-500" />;
    return sortDirection === 'asc' ? (
      <ArrowUp className="w-3.5 h-3.5 text-blue-400" />
    ) : (
      <ArrowDown className="w-3.5 h-3.5 text-blue-400" />
    );
  };

  const chartDistribution = summary.distribution.map((d) => ({
    ...d,
    label: d.sentiment.charAt(0).toUpperCase() + d.sentiment.slice(1),
    fill: SENTIMENT_HEX[d.sentiment],
  }));

  const currentWords = summary.word_frequencies?.[wordClass] || [];
  const supportsProbabilities = Boolean(summary.model_info?.supports_probabilities);
  const visibleRecords = filteredRecords.slice(0, pageSize);

  return (
    <div className="space-y-6">
      {/* Header Bar */}
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span className="text-blue-400 font-medium">
              {summary.source_type === 'images' ? 'Image OCR Batch' : 'Dataset Analysis'}
            </span>
            <span aria-hidden="true">·</span>
            <span className="text-yellow-300">{summary.model_info.model_name}</span>
            <span aria-hidden="true">·</span>
            <span>
              {summary.model_info.model_origin === 'original'
                ? 'Original Notebook Model'
                : 'Custom Trained Model'}
            </span>
          </div>
          <h1 className="text-xl font-bold text-white break-words">
            {summary.source_name}
          </h1>
          <p className="text-xs text-slate-400 tabular-nums">
            Input: {summary.validation.total_input_rows.toLocaleString()} · Processed:{' '}
            {summary.kpis.total_processed.toLocaleString()} · Skipped empty/unreadable:{' '}
            {summary.validation.skipped_empty_rows.toLocaleString()} · Duplicates detected:{' '}
            {summary.validation.duplicate_rows.toLocaleString()}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <a
            href={getDownloadUrl(summary.analysis_id, 'csv')}
            download
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-blue-300 bg-blue-500/15 border border-blue-500/30 hover:bg-blue-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            <span>CSV</span>
          </a>
          <a
            href={getDownloadUrl(summary.analysis_id, 'xlsx')}
            download
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-emerald-300 bg-emerald-500/15 border border-emerald-500/30 hover:bg-emerald-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            <span>Excel</span>
          </a>
          <button
            type="button"
            onClick={() => exportDashboardPdf(summary)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-yellow-300 bg-yellow-500/15 border border-yellow-500/30 hover:bg-yellow-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            <FileText className="w-3.5 h-3.5" />
            <span>PDF Summary</span>
          </button>
          <button
            type="button"
            onClick={onClearAnalysis}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-red-300 bg-red-500/15 border border-red-500/30 hover:bg-red-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset Analysis</span>
          </button>
        </div>
      </section>

      {/* 5 KPI Cards */}
      <section aria-label="Key Performance Indicators" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
        <div className="bg-[#0E172A] border border-blue-500/30 rounded-xl p-5">
          <p className="text-xs font-medium text-blue-400">
            Total {summary.source_type === 'images' ? 'Images' : 'Records'} Processed
          </p>
          <p className="mt-2 text-2xl font-bold text-white tabular-nums">
            {summary.kpis.total_processed.toLocaleString()}
          </p>
          <p className="mt-1 text-xs text-slate-400 tabular-nums">
            of {summary.validation.total_input_rows.toLocaleString()} submitted
          </p>
        </div>

        <div className="bg-[#0E172A] border border-emerald-500/35 rounded-xl p-5">
          <p className="text-xs font-medium text-emerald-400">Positive Sentiment</p>
          <p className="mt-2 text-2xl font-bold text-white tabular-nums">
            {summary.kpis.positive_count.toLocaleString()}
          </p>
          <p className="mt-1 text-xs font-medium text-emerald-400 tabular-nums">
            {summary.kpis.positive_pct.toFixed(1)}% of valid total
          </p>
        </div>

        <div className="bg-[#0E172A] border border-red-500/35 rounded-xl p-5">
          <p className="text-xs font-medium text-red-400">Negative Sentiment</p>
          <p className="mt-2 text-2xl font-bold text-white tabular-nums">
            {summary.kpis.negative_count.toLocaleString()}
          </p>
          <p className="mt-1 text-xs font-medium text-red-400 tabular-nums">
            {summary.kpis.negative_pct.toFixed(1)}% of valid total
          </p>
        </div>

        <div className="bg-[#0E172A] border border-orange-500/35 rounded-xl p-5">
          <p className="text-xs font-medium text-orange-400">Neutral Sentiment</p>
          <p className="mt-2 text-2xl font-bold text-white tabular-nums">
            {summary.kpis.neutral_count.toLocaleString()}
          </p>
          <p className="mt-1 text-xs font-medium text-orange-400 tabular-nums">
            {summary.kpis.neutral_pct.toFixed(1)}% of valid total
          </p>
        </div>

        <div className="bg-[#0E172A] border border-yellow-500/30 rounded-xl p-5">
          <p className="text-xs font-medium text-yellow-400">Processing Status</p>
          <p className="mt-2 text-base font-bold text-white">
            {summary.errors.length === 0 ? 'Completed Cleanly' : 'Completed with Notices'}
          </p>
          <p className="mt-1 text-xs text-slate-400 tabular-nums">
            {summary.errors.length === 0
              ? 'Zero row/OCR errors'
              : `${summary.errors.length} validation notice(s)`}
          </p>
        </div>
      </section>

      {summary.errors.length > 0 && (
        <section
          aria-label="Processing notices"
          className="bg-orange-950/50 border border-orange-500/40 rounded-xl px-5 py-4 text-xs text-orange-200 space-y-1"
        >
          <p className="font-semibold text-orange-300">Processing &amp; Validation Notes</p>
          <ul className="list-disc pl-5 space-y-0.5">
            {summary.errors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        </section>
      )}

      {/* OCR Image Results Gallery (for Image Uploads) */}
      {summary.source_type === 'images' && (
        <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-4">
          <h2 className="text-base font-semibold text-white">
            OCR Extracted Text &amp; Sentiment per Image
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {summary.records.map((rec) => {
              const tone = getSentimentStyles(rec.predicted_sentiment);
              const imgUrl = rec.metadata?.image_data_url
                ? String(rec.metadata.image_data_url)
                : null;
              return (
                <div
                  key={rec.id}
                  className="rounded-lg p-4 flex flex-col sm:flex-row gap-4 bg-[#090F1D]"
                >
                  {imgUrl && (
                    <div className="w-full sm:w-36 h-32 bg-slate-900 rounded-lg flex items-center justify-center p-1.5 shrink-0">
                      <img
                        src={imgUrl}
                        alt={`Uploaded ${String(rec.metadata?.filename || 'image')}`}
                        className="max-h-full max-w-full object-contain rounded"
                      />
                    </div>
                  )}
                  <div className="flex-1 min-w-0 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-xs font-semibold text-white truncate">
                        {String(rec.metadata?.filename || `Image #${rec.row_index}`)}
                      </p>
                      <span
                        className={`px-2 py-0.5 text-xs font-semibold rounded border ${tone.bgClass} ${tone.textClass} ${tone.borderClass} whitespace-nowrap shrink-0`}
                      >
                        {tone.label}
                      </span>
                    </div>
                    <div>
                      <p className="text-xs font-medium text-slate-400">Extracted OCR Text</p>
                      <p className="mt-0.5 text-xs text-slate-200 whitespace-pre-wrap break-words">
                        {rec.original_text}
                      </p>
                    </div>
                    <p className="text-xs text-slate-400 tabular-nums">
                      {rec.metadata?.dimensions ? `${rec.metadata.dimensions} · ` : ''}
                      {rec.metadata?.ocr_confidence != null
                        ? `Mean OCR confidence: ${rec.metadata.ocr_confidence}%`
                        : 'OCR processed'}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Primary Charts Grid: Doughnut, Count Bar, Percentage Comparison */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-[#0E172A] border border-slate-800 rounded-xl p-6">
          <h2 className="text-sm font-semibold text-white mb-4">
            Sentiment Distribution
          </h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={chartDistribution}
                  dataKey="count"
                  nameKey="label"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={84}
                  paddingAngle={2}
                  stroke="#0E172A"
                  strokeWidth={2}
                  isAnimationActive={false}
                >
                  {chartDistribution.map((entry) => (
                    <Cell key={entry.sentiment} fill={entry.fill} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={DARK_TOOLTIP_STYLE}
                  itemStyle={{ color: '#F8FAFC' }}
                  formatter={(value, name) => [
                    Number(value ?? 0).toLocaleString(),
                    String(name ?? ''),
                  ]}
                />
                <Legend
                  verticalAlign="bottom"
                  height={32}
                  wrapperStyle={{ color: '#E2E8F0', fontSize: '12px' }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#0E172A] border border-slate-800 rounded-xl p-6">
          <h2 className="text-sm font-semibold text-white mb-4">
            Sentiment Count Comparison
          </h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartDistribution} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 12, fill: '#CBD5E1' }} stroke="#334155" />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#94A3B8' }} stroke="#334155" />
                <Tooltip
                  contentStyle={DARK_TOOLTIP_STYLE}
                  itemStyle={{ color: '#F8FAFC' }}
                  cursor={{ fill: 'rgba(148, 163, 184, 0.08)' }}
                  formatter={(v) => [Number(v ?? 0).toLocaleString(), 'Count']}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={54} isAnimationActive={false}>
                  {chartDistribution.map((entry) => (
                    <Cell key={entry.sentiment} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white mb-4">
              Sentiment Percentage Comparison
            </h2>
            <div className="space-y-4">
              {chartDistribution.map((item) => (
                <div key={item.sentiment} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">{item.label}</span>
                    <span className="font-mono text-slate-300 tabular-nums">
                      {item.percentage.toFixed(1)}% ({item.count.toLocaleString()})
                    </span>
                  </div>
                  <div className="w-full h-3 bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.min(100, item.percentage)}%`,
                        backgroundColor: item.fill,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 pt-4 border-t border-slate-800 text-xs text-slate-400">
            Percentages are calculated across all {summary.kpis.total_processed.toLocaleString()} valid processed items.
          </div>
        </div>
      </section>

      {/* Word Frequency Chart per Sentiment Class + Key Findings */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-[#0E172A] border border-slate-800 rounded-xl p-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Top Preprocessed Words by Sentiment Class
              </h2>
              <p className="text-xs text-slate-400">
                Lemmatized tokens (negations retained) within each predicted class
              </p>
            </div>
            <div className="flex items-center gap-1 p-1 bg-[#090F1D] border border-slate-800 rounded-lg self-start">
              {(['negative', 'neutral', 'positive'] as SentimentLabel[]).map((cls) => (
                <button
                  key={cls}
                  type="button"
                  onClick={() => setWordClass(cls)}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition-colors capitalize whitespace-nowrap shrink-0 ${
                    wordClass === cls
                      ? cls === 'positive'
                        ? 'bg-emerald-600 text-white'
                        : cls === 'neutral'
                          ? 'bg-orange-500 text-white'
                          : 'bg-red-600 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {cls}
                </button>
              ))}
            </div>
          </div>

          {currentWords.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-sm text-slate-400">
              No tokens predicted in the {wordClass} class for this run.
            </div>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[...currentWords].reverse()}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" horizontal={false} />
                  <XAxis
                    type="number"
                    allowDecimals={false}
                    tick={{ fontSize: 12, fill: '#94A3B8' }}
                    stroke="#334155"
                  />
                  <YAxis
                    type="category"
                    dataKey="word"
                    width={96}
                    tick={{ fontSize: 12, fill: '#E2E8F0' }}
                    stroke="#334155"
                  />
                  <Tooltip
                    contentStyle={DARK_TOOLTIP_STYLE}
                    itemStyle={{ color: '#F8FAFC' }}
                    cursor={{ fill: 'rgba(148, 163, 184, 0.08)' }}
                    formatter={(v) => [Number(v ?? 0).toLocaleString(), 'Occurrences']}
                  />
                  <Bar
                    dataKey="count"
                    fill={SENTIMENT_HEX[wordClass]}
                    radius={[0, 4, 4, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="bg-[#0E172A] border border-slate-800 rounded-xl p-6">
          <h2 className="text-sm font-semibold text-white mb-4">
            Summary of Findings
          </h2>
          <ul className="space-y-3 text-sm text-slate-300 leading-relaxed">
            {summary.findings.map((finding, idx) => (
              <li key={idx} className="pb-3 border-b border-slate-800 last:border-b-0 last:pb-0">
                {finding}
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* Sentiment Trend Chart (ONLY when valid date/time column exists) */}
      {summary.trends && summary.trends.length >= 2 && (
        <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-white">
              Sentiment Trends Over Time
            </h2>
            <p className="text-xs text-slate-400">
              Derived from mapped timestamp column ({summary.validation.date_column})
            </p>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={summary.trends} margin={{ top: 8, right: 16, left: -8, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="date" tick={{ fontSize: 12, fill: '#94A3B8' }} stroke="#334155" />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#94A3B8' }} stroke="#334155" />
                <Tooltip
                  contentStyle={DARK_TOOLTIP_STYLE}
                  labelStyle={{ color: '#CBD5E1' }}
                />
                <Legend wrapperStyle={{ color: '#E2E8F0', fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="positive"
                  name="Positive"
                  stroke="#22C55E"
                  strokeWidth={2.5}
                  dot={{ r: 3.5, fill: '#22C55E' }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="negative"
                  name="Negative"
                  stroke="#EF4444"
                  strokeWidth={2.5}
                  dot={{ r: 3.5, fill: '#EF4444' }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="neutral"
                  name="Neutral"
                  stroke="#F97316"
                  strokeWidth={2.5}
                  dot={{ r: 3.5, fill: '#F97316' }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Ground-Truth Evaluation Section (ONLY when actual labels exist) */}
      {summary.evaluation && (
        <section
          aria-labelledby="evaluation-heading"
          className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-6"
        >
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 pb-4 border-b border-slate-800">
            <div>
              <h2 id="evaluation-heading" className="text-base font-semibold text-white">
                Ground-Truth Evaluation &amp; Confusion Matrix
              </h2>
              <p className="text-xs text-slate-400">
                Computed against column &ldquo;{summary.validation.label_column}&rdquo; across{' '}
                {summary.evaluation.evaluated_count.toLocaleString()} labelled rows
              </p>
            </div>
            <div className="flex flex-wrap gap-5 text-xs tabular-nums">
              <div>
                <span className="text-slate-400">Accuracy: </span>
                <span className="font-bold text-blue-300">
                  {(summary.evaluation.accuracy * 100).toFixed(2)}%
                </span>
              </div>
              <div>
                <span className="text-slate-400">Macro F1: </span>
                <span className="font-bold text-yellow-300">
                  {summary.evaluation.f1_macro.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-slate-400">Weighted F1: </span>
                <span className="font-bold text-emerald-300">
                  {summary.evaluation.f1_weighted.toFixed(4)}
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div>
              <h3 className="text-sm font-semibold text-white mb-3">
                Classification Report
              </h3>
              <div className="overflow-x-auto border border-slate-800 rounded-lg">
                <table className="min-w-full divide-y divide-slate-800 text-xs">
                  <thead className="bg-[#090F1D]">
                    <tr>
                      <th className="px-3 py-2.5 text-left font-semibold text-slate-300">Class</th>
                      <th className="px-3 py-2.5 text-right font-semibold text-slate-300">Precision</th>
                      <th className="px-3 py-2.5 text-right font-semibold text-slate-300">Recall</th>
                      <th className="px-3 py-2.5 text-right font-semibold text-slate-300">F1-Score</th>
                      <th className="px-3 py-2.5 text-right font-semibold text-slate-300">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 bg-[#0E172A] tabular-nums">
                    {summary.evaluation.per_class.map((row) => (
                      <tr key={row.label}>
                        <td
                          className={`px-3 py-2.5 font-medium capitalize ${
                            row.label === 'positive'
                              ? 'text-emerald-400'
                              : row.label === 'neutral'
                                ? 'text-orange-400'
                                : 'text-red-400'
                          }`}
                        >
                          {row.label}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {row.precision.toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {row.recall.toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-semibold text-white">
                          {row.f1_score.toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-400">
                          {row.support.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                    <tr className="bg-[#090F1D] font-medium">
                      <td className="px-3 py-2.5 text-slate-200">Macro Average</td>
                      <td className="px-3 py-2.5 text-right text-slate-200">
                        {summary.evaluation.precision_macro.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-200">
                        {summary.evaluation.recall_macro.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-yellow-300">
                        {summary.evaluation.f1_macro.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-300">
                        {summary.evaluation.evaluated_count.toLocaleString()}
                      </td>
                    </tr>
                    <tr className="bg-[#090F1D] font-medium">
                      <td className="px-3 py-2.5 text-slate-200">Weighted Average</td>
                      <td className="px-3 py-2.5 text-right text-slate-200">
                        {summary.evaluation.precision_weighted.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-200">
                        {summary.evaluation.recall_weighted.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-blue-300">
                        {summary.evaluation.f1_weighted.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-300">
                        {summary.evaluation.evaluated_count.toLocaleString()}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-white mb-3">
                Confusion Matrix (Rows = Actual · Columns = Predicted)
              </h3>
              <div className="overflow-x-auto border border-slate-800 rounded-lg">
                <table className="min-w-full divide-y divide-slate-800 text-xs tabular-nums">
                  <thead className="bg-[#090F1D]">
                    <tr>
                      <th className="px-3 py-2.5 text-left font-semibold text-slate-400">
                        Actual \ Pred
                      </th>
                      {summary.evaluation.confusion_matrix.labels.map((lbl) => (
                        <th
                          key={lbl}
                          className="px-3 py-2.5 text-center font-semibold capitalize text-slate-200"
                        >
                          {lbl}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 bg-[#0E172A]">
                    {summary.evaluation.confusion_matrix.matrix.map((rowVals, i) => {
                      const rowLabel = summary.evaluation!.confusion_matrix.labels[i];
                      const rowTotal = rowVals.reduce((acc, v) => acc + v, 0);
                      return (
                        <tr key={rowLabel}>
                          <td className="px-3 py-3 font-semibold capitalize text-slate-200 bg-[#090F1D]">
                            {rowLabel}
                          </td>
                          {rowVals.map((val, j) => {
                            const pct = rowTotal > 0 ? (val / rowTotal) * 100 : 0;
                            const isDiag = i === j;
                            return (
                              <td
                                key={j}
                                className={`px-3 py-3 text-center ${
                                  isDiag
                                    ? 'bg-blue-500/20 text-blue-200 font-semibold'
                                    : 'text-slate-300'
                                }`}
                              >
                                <div>{val.toLocaleString()}</div>
                                <div className="text-[11px] text-slate-400">
                                  ({pct.toFixed(1)}%)
                                </div>
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Searchable, Filterable, Sortable Predictions Table */}
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-white">
              Predictions Explorer
            </h2>
            <p className="text-xs text-slate-400 tabular-nums">
              Showing {visibleRecords.length.toLocaleString()} of{' '}
              {filteredRecords.length.toLocaleString()} matching records
              {!supportsProbabilities &&
                ' · LinearSVC does not produce calibrated probability scores'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1 p-1 bg-[#090F1D] border border-slate-800 rounded-lg">
              {(['all', 'positive', 'negative', 'neutral'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setSentimentFilter(tab)}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition-colors capitalize whitespace-nowrap shrink-0 ${
                    sentimentFilter === tab
                      ? tab === 'positive'
                        ? 'bg-emerald-600 text-white'
                        : tab === 'negative'
                          ? 'bg-red-600 text-white'
                          : tab === 'neutral'
                            ? 'bg-orange-500 text-white'
                            : 'bg-blue-600 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>

            {activeMetaFieldObj && (
              <div className="flex items-center gap-2">
                {metadataFields.length > 1 && (
                  <select
                    aria-label="Select metadata filter field"
                    value={activeMetaFieldObj.field}
                    onChange={(e) => {
                      setMetaFilterCol(e.target.value);
                      setMetaFilterVal('all');
                    }}
                    className="px-2.5 py-1.5 text-xs bg-[#090F1D] border border-slate-700 rounded-lg text-slate-200"
                  >
                    {metadataFields.map((m) => (
                      <option key={m.field} value={m.field}>
                        {m.field}
                      </option>
                    ))}
                  </select>
                )}
                <select
                  aria-label={`Filter by ${activeMetaFieldObj.field}`}
                  value={metaFilterVal}
                  onChange={(e) => setMetaFilterVal(e.target.value)}
                  className="px-2.5 py-1.5 text-xs bg-[#090F1D] border border-slate-700 rounded-lg text-slate-200"
                >
                  <option value="all">All {activeMetaFieldObj.field}</option>
                  {activeMetaFieldObj.values.map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search text or tokens..."
                aria-label="Search prediction records"
                className="pl-8 pr-3 py-1.5 text-xs bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none w-52"
              />
            </div>
          </div>
        </div>

        <div className="overflow-x-auto border border-slate-800 rounded-lg">
          <table className="min-w-full divide-y divide-slate-800 text-xs">
            <thead className="bg-[#090F1D]">
              <tr>
                <th className="px-3 py-2.5 text-left font-semibold text-slate-300">
                  <button
                    type="button"
                    onClick={() => toggleSort('row_index')}
                    className="inline-flex items-center gap-1 hover:text-white whitespace-nowrap"
                  >
                    <span>#</span>
                    {renderSortIcon('row_index')}
                  </button>
                </th>
                <th className="px-3 py-2.5 text-left font-semibold text-slate-300">
                  <button
                    type="button"
                    onClick={() => toggleSort('original_text')}
                    className="inline-flex items-center gap-1 hover:text-white whitespace-nowrap"
                  >
                    <span>Original Text</span>
                    {renderSortIcon('original_text')}
                  </button>
                </th>
                <th className="px-3 py-2.5 text-left font-semibold text-slate-300">
                  <button
                    type="button"
                    onClick={() => toggleSort('predicted_sentiment')}
                    className="inline-flex items-center gap-1 hover:text-white whitespace-nowrap"
                  >
                    <span>Predicted Sentiment</span>
                    {renderSortIcon('predicted_sentiment')}
                  </button>
                </th>
                {summary.evaluation && (
                  <th className="px-3 py-2.5 text-left font-semibold text-slate-300">
                    <button
                      type="button"
                      onClick={() => toggleSort('true_label')}
                      className="inline-flex items-center gap-1 hover:text-white whitespace-nowrap"
                    >
                      <span>Actual Label</span>
                      {renderSortIcon('true_label')}
                    </button>
                  </th>
                )}
                {supportsProbabilities && (
                  <th className="px-3 py-2.5 text-right font-semibold text-slate-300 whitespace-nowrap">
                    Confidence
                  </th>
                )}
                <th className="px-3 py-2.5 text-right font-semibold text-slate-300 whitespace-nowrap">
                  Details
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 bg-[#0E172A]">
              {visibleRecords.length === 0 ? (
                <tr>
                  <td
                    colSpan={summary.evaluation ? 6 : 5}
                    className="px-4 py-8 text-center text-slate-400"
                  >
                    No records match your current filter or search query.
                  </td>
                </tr>
              ) : (
                visibleRecords.map((rec) => {
                  const tone = getSentimentStyles(rec.predicted_sentiment);
                  const topProb =
                    supportsProbabilities && rec.probabilities
                      ? Math.max(...Object.values(rec.probabilities))
                      : null;
                  return (
                    <tr key={rec.id} className="hover:bg-slate-800/50">
                      <td className="px-3 py-2.5 text-slate-400 tabular-nums whitespace-nowrap">
                        {rec.row_index}
                      </td>
                      <td className="px-3 py-2.5 text-slate-200 max-w-lg">
                        <p className="line-clamp-2 break-words">{rec.original_text}</p>
                      </td>
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <span
                          className={`inline-flex items-center px-2 py-0.5 text-xs font-semibold rounded border ${tone.bgClass} ${tone.textClass} ${tone.borderClass}`}
                        >
                          {tone.label}
                        </span>
                      </td>
                      {summary.evaluation && (
                        <td className="px-3 py-2.5 whitespace-nowrap capitalize text-slate-300">
                          {rec.true_label ? (
                            <span>
                              {rec.true_label}{' '}
                              <span
                                className={
                                  rec.is_correct ? 'text-emerald-400 font-medium' : 'text-red-400 font-medium'
                                }
                              >
                                ({rec.is_correct ? 'Match' : 'Mismatch'})
                              </span>
                            </span>
                          ) : (
                            <span className="text-slate-500">n/a</span>
                          )}
                        </td>
                      )}
                      {supportsProbabilities && (
                        <td className="px-3 py-2.5 text-right font-mono text-slate-300 tabular-nums whitespace-nowrap">
                          {topProb !== null ? `${(topProb * 100).toFixed(1)}%` : '—'}
                        </td>
                      )}
                      <td className="px-3 py-2.5 text-right whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => setSelectedRecord(rec)}
                          className="text-xs font-medium text-blue-400 hover:text-blue-300"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {filteredRecords.length > visibleRecords.length && (
          <div className="flex justify-center pt-2">
            <button
              type="button"
              onClick={() => setPageSize((s) => s + 50)}
              className="px-4 py-2 text-xs font-medium text-blue-300 bg-blue-500/15 border border-blue-500/30 hover:bg-blue-500/25 rounded-lg transition-colors"
            >
              Show More ({(filteredRecords.length - visibleRecords.length).toLocaleString()} remaining)
            </button>
          </div>
        )}
      </section>

      {/* Prediction Detail Modal */}
      {selectedRecord && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="record-detail-title"
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-xs"
        >
          <div className="bg-[#0E172A] border border-slate-700 rounded-xl max-w-xl w-full p-6 space-y-4 shadow-2xl max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between gap-3 pb-3 border-b border-slate-800">
              <h3 id="record-detail-title" className="text-base font-bold text-white">
                Prediction Detail · Record #{selectedRecord.row_index}
              </h3>
              <button
                type="button"
                onClick={() => setSelectedRecord(null)}
                aria-label="Close detail modal"
                className="p-1.5 text-slate-400 hover:text-white rounded-lg"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {selectedRecord.metadata?.image_data_url && (
              <div className="border border-slate-800 rounded-lg p-2 bg-[#090F1D] flex justify-center">
                <img
                  src={String(selectedRecord.metadata.image_data_url)}
                  alt="OCR source image"
                  className="max-h-48 object-contain rounded"
                />
              </div>
            )}

            <div className="space-y-3 text-sm">
              <div>
                <p className="text-xs font-semibold text-slate-400">Original Text</p>
                <p className="mt-1 text-slate-100 bg-[#090F1D] border border-slate-800 rounded-lg p-3 whitespace-pre-wrap break-words">
                  {selectedRecord.original_text}
                </p>
              </div>
              <div>
                <p className="text-xs font-semibold text-slate-400">
                  NLTK Preprocessed Text (Lemmatized, Negations Preserved)
                </p>
                <p className="mt-1 font-mono text-xs text-slate-200 bg-[#090F1D] border border-slate-800 rounded-lg p-3 break-words">
                  {selectedRecord.preprocessed_text}
                </p>
              </div>

              <div className="grid grid-cols-2 gap-4 pt-1">
                <div>
                  <p className="text-xs font-semibold text-slate-400">Predicted Sentiment</p>
                  <p
                    className={`mt-1 font-semibold capitalize ${
                      selectedRecord.predicted_sentiment === 'positive'
                        ? 'text-emerald-400'
                        : selectedRecord.predicted_sentiment === 'neutral'
                          ? 'text-orange-400'
                          : 'text-red-400'
                    }`}
                  >
                    {selectedRecord.predicted_sentiment}
                  </p>
                </div>
                {selectedRecord.true_label && (
                  <div>
                    <p className="text-xs font-semibold text-slate-400">Actual Label</p>
                    <p className="mt-1 font-semibold capitalize text-white">
                      {selectedRecord.true_label}
                    </p>
                  </div>
                )}
              </div>

              {supportsProbabilities && selectedRecord.probabilities && (
                <div>
                  <p className="text-xs font-semibold text-slate-400 mb-1">
                    Calibrated Class Probabilities
                  </p>
                  <div className="grid grid-cols-3 gap-2 text-xs tabular-nums">
                    {(['positive', 'neutral', 'negative'] as SentimentLabel[]).map((cls) => (
                      <div key={cls} className="bg-[#090F1D] border border-slate-800 rounded-lg p-2">
                        <span className="capitalize text-slate-400">{cls}: </span>
                        <span
                          className={`font-semibold ${
                            cls === 'positive'
                              ? 'text-emerald-400'
                              : cls === 'neutral'
                                ? 'text-orange-400'
                                : 'text-red-400'
                          }`}
                        >
                          {((selectedRecord.probabilities?.[cls] ?? 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
