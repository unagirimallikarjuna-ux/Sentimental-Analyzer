import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchModelInfo,
  previewDataset,
  switchActiveModel,
  trainCustomModel,
} from '../services/api';
import type { DatasetPreview } from '../types/sentiment';
import { validateDatasetFileClient } from '../utils/dashboardHelpers';

interface ModelInfoPageProps {
  onModelChanged: () => void;
}

const DARK_TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: '#090F1D',
  borderColor: '#334155',
  borderRadius: '8px',
  color: '#F8FAFC',
  fontSize: '12px',
};

export const ModelInfoPage: React.FC<ModelInfoPageProps> = ({ onModelChanged }) => {
  const [info, setInfo] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [switching, setSwitching] = useState(false);

  // Explicit supervised retraining workflow state
  const [trainFile, setTrainFile] = useState<File | null>(null);
  const [trainPreview, setTrainPreview] = useState<DatasetPreview | null>(null);
  const [trainTextCol, setTrainTextCol] = useState('');
  const [trainLabelCol, setTrainLabelCol] = useState('');
  const [trainAlgo, setTrainAlgo] = useState('linear_svm');
  const [training, setTraining] = useState(false);
  const [trainMessage, setTrainMessage] = useState<string | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);
  const trainInputRef = useRef<HTMLInputElement>(null);

  const loadInfo = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchModelInfo();
      setInfo(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load model metadata.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInfo();
  }, []);

  const handleSwitchModel = async (origin: 'original' | 'custom_trained') => {
    setSwitching(true);
    setError(null);
    try {
      await switchActiveModel(origin);
      await loadInfo();
      onModelChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not switch model.');
    } finally {
      setSwitching(false);
    }
  };

  const handleSelectTrainFile = async (file: File) => {
    setTrainError(null);
    setTrainMessage(null);
    const err = validateDatasetFileClient(file);
    if (err) {
      setTrainError(err);
      return;
    }
    setTrainFile(file);
    try {
      const prev = await previewDataset(file);
      setTrainPreview(prev);
      setTrainTextCol(prev.suggested_text_column || prev.columns[0] || '');
      setTrainLabelCol(prev.suggested_label_column || prev.columns[1] || prev.columns[0] || '');
    } catch (e) {
      setTrainError(e instanceof Error ? e.message : 'Failed to inspect training file.');
      setTrainFile(null);
      setTrainPreview(null);
    }
  };

  const handleRunTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!trainFile || !trainTextCol || !trainLabelCol) {
      setTrainError('Select a labelled dataset and map both text and label columns.');
      return;
    }
    if (trainTextCol === trainLabelCol) {
      setTrainError('Text column and label column must be different.');
      return;
    }
    setTraining(true);
    setTrainError(null);
    setTrainMessage(null);
    try {
      const res = await trainCustomModel(trainFile, trainTextCol, trainLabelCol, trainAlgo);
      setTrainMessage(
        `Trained ${res.custom_model.model_name} on ${res.custom_model.dataset.train_rows.toLocaleString()} samples. ` +
          `Test accuracy: ${(res.custom_model.test_metrics.accuracy * 100).toFixed(2)}%, Macro F1: ${res.custom_model.test_metrics.f1_macro.toFixed(4)}.`,
      );
      await loadInfo();
      onModelChanged();
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Training failed.');
    } finally {
      setTraining(false);
    }
  };

  if (loading) {
    return (
      <div className="bg-[#0E172A] border border-slate-800 rounded-xl p-10 flex items-center justify-center gap-2 text-sm text-slate-300">
        <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
        <span>Loading model artifacts and notebook benchmarks...</span>
      </div>
    );
  }

  if (error || !info) {
    return (
      <div className="bg-red-950/60 border border-red-500/40 rounded-xl p-6 text-sm text-red-200">
        {error || 'Model information unavailable.'}
      </div>
    );
  }

  const active = info.active_model;
  const nb = info.notebook_results || {};
  const allBenchmarks = [
    ...(nb.baseline_models || []),
    ...(nb.tuned_models || []),
    ...(nb.lstm
      ? [
          {
            model: 'BiLSTM (Keras)',
            features: 'Embeddings',
            accuracy: nb.lstm.test_metrics.accuracy,
            f1_macro: nb.lstm.test_metrics.f1_macro,
            f1_weighted: nb.lstm.test_metrics.f1_weighted,
          },
        ]
      : []),
  ];

  const chartData = allBenchmarks.map((m: any) => ({
    name: `${m.model} (${m.features})`,
    accuracy: Number((m.accuracy * 100).toFixed(2)),
    f1Macro: Number((m.f1_macro * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6">
      {/* Active Inference Model & Artifact Status */}
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-4 border-b border-slate-800">
          <div>
            <p className="text-xs font-medium text-blue-400">
              {active.model_origin === 'original'
                ? 'Active Inference Model · Original Notebook Model'
                : 'Active Inference Model · Custom Supervised Model'}
            </p>
            <h1 className="mt-1 text-xl font-bold text-white">{active.model_name}</h1>
            <p className="mt-1 text-xs text-slate-400">
              Classifier: {active.classifier_type} · Vectorizer: {active.vectorizer_type} ·
              Vocabulary: {active.vocab_size?.toLocaleString()} terms · OCR Engine:{' '}
              {info.ocr?.available ? `Tesseract ${info.ocr.version}` : 'Unavailable'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={switching || active.model_origin === 'original'}
              onClick={() => handleSwitchModel('original')}
              className={`px-3.5 py-2 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                active.model_origin === 'original'
                  ? 'bg-blue-600 text-white border-blue-500'
                  : 'bg-[#090F1D] text-slate-300 border-slate-700 hover:bg-slate-800'
              }`}
            >
              Use Original Notebook Model
            </button>
            {info.custom_model_available && (
              <button
                type="button"
                disabled={switching || active.model_origin === 'custom_trained'}
                onClick={() => handleSwitchModel('custom_trained')}
                className={`px-3.5 py-2 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                  active.model_origin === 'custom_trained'
                    ? 'bg-blue-600 text-white border-blue-500'
                    : 'bg-[#090F1D] text-slate-300 border-slate-700 hover:bg-slate-800'
                }`}
              >
                Use Custom Trained Model
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 tabular-nums">
          <div className="bg-[#090F1D] border border-blue-500/30 rounded-lg p-4">
            <p className="text-xs text-blue-400">Test Accuracy</p>
            <p className="mt-1 text-xl font-bold text-white">
              {(active.test_metrics.accuracy * 100).toFixed(2)}%
            </p>
          </div>
          <div className="bg-[#090F1D] border border-yellow-500/30 rounded-lg p-4">
            <p className="text-xs text-yellow-400">Macro F1-Score</p>
            <p className="mt-1 text-xl font-bold text-white">
              {active.test_metrics.f1_macro.toFixed(4)}
            </p>
          </div>
          <div className="bg-[#090F1D] border border-emerald-500/30 rounded-lg p-4">
            <p className="text-xs text-emerald-400">Weighted F1-Score</p>
            <p className="mt-1 text-xl font-bold text-white">
              {active.test_metrics.f1_weighted.toFixed(4)}
            </p>
          </div>
          <div className="bg-[#090F1D] border border-orange-500/30 rounded-lg p-4">
            <p className="text-xs text-orange-400">Calibrated Probabilities</p>
            <p className="mt-1 text-base font-bold text-white">
              {active.supports_probabilities ? 'Supported' : 'Not Supported'}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-2 text-xs text-slate-300 leading-relaxed">
          <div className="space-y-1.5">
            <h2 className="text-sm font-semibold text-white">
              Notebook Preprocessing &amp; Negation Handling
            </h2>
            <p>
              Every input (single text, OCR output, or CSV/Excel row) runs through the exact
              NLTK pipeline from <span className="font-mono text-blue-300">Sentiment_Analysis.ipynb</span>:
              HTML unescaping, lowercasing, URL &amp; @mention stripping, hashtag word
              retention, contraction expansion (<span className="font-mono text-yellow-300">n&apos;t → not</span>,
              <span className="font-mono text-yellow-300">can&apos;t → can not</span>,{' '}
              <span className="font-mono text-yellow-300">won&apos;t → will not</span>), stop-word filtering
              keeping negations (<span className="font-mono text-emerald-300">not, no, nor, never, n&apos;t</span>),
              and WordNet lemmatization.
            </p>
          </div>
          <div className="space-y-1.5">
            <h2 className="text-sm font-semibold text-white">
              Saved Artifacts &amp; Optional Notebook Models
            </h2>
            <p>
              Active inference loads <span className="font-mono text-blue-300">model/artifacts/best_pipeline.joblib</span>,{' '}
              <span className="font-mono text-blue-300">vectorizer.joblib</span>, and{' '}
              <span className="font-mono text-blue-300">best_model.joblib</span> built reproducibly with{' '}
              <span className="font-mono text-yellow-300">random_state=42</span>. Optional TensorFlow{' '}
              <span className="font-mono text-slate-200">bilstm_model.keras</span> (77.13% accuracy) and
              HuggingFace <span className="font-mono text-slate-200">twitter-roberta-base-sentiment-latest</span>{' '}
              (not run offline in notebook) are documented in the benchmark table below.
            </p>
          </div>
        </div>
      </section>

      {/* Notebook Benchmark Comparison */}
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-6">
        <div>
          <h2 className="text-base font-semibold text-white">
            Notebook Experiment Results (Twitter US Airline Sentiment · 2,882 Test Tweets)
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Verified metrics from <span className="font-mono text-slate-300">results.json</span> and the
            internship report. Tuned Linear SVM (C=0.1, class_weight=balanced, min_df=3,
            ngram_range=(1,2)) outperformed all baselines and the BiLSTM. Neutral was the
            hardest class (F1 = 0.6121 vs 0.8764 negative and 0.7204 positive).
          </p>
        </div>

        {chartData.length > 0 && (
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 20, left: 48, bottom: 56 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-22}
                  textAnchor="end"
                  interval={0}
                  height={76}
                  tick={{ fontSize: 10, fill: '#CBD5E1' }}
                  stroke="#334155"
                />
                <YAxis
                  domain={[45, 85]}
                  tick={{ fontSize: 11, fill: '#94A3B8' }}
                  stroke="#334155"
                  unit="%"
                />
                <Tooltip
                  contentStyle={DARK_TOOLTIP_STYLE}
                  itemStyle={{ color: '#F8FAFC' }}
                  cursor={{ fill: 'rgba(148, 163, 184, 0.08)' }}
                  formatter={(val) => `${Number(val ?? 0)}%`}
                />
                <Legend
                  verticalAlign="top"
                  height={32}
                  wrapperStyle={{ color: '#E2E8F0', fontSize: '12px' }}
                />
                <Bar
                  dataKey="accuracy"
                  name="Accuracy (%)"
                  fill="#3B82F6"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
                <Bar
                  dataKey="f1Macro"
                  name="Macro F1 (%)"
                  fill="#EAB308"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        <div className="overflow-x-auto border border-slate-800 rounded-lg">
          <table className="min-w-full divide-y divide-slate-800 text-xs tabular-nums">
            <thead className="bg-[#090F1D]">
              <tr>
                <th className="px-4 py-2.5 text-left font-semibold text-slate-300">Model</th>
                <th className="px-4 py-2.5 text-left font-semibold text-slate-300">Features</th>
                <th className="px-4 py-2.5 text-right font-semibold text-slate-300">Accuracy</th>
                <th className="px-4 py-2.5 text-right font-semibold text-slate-300">Macro F1</th>
                <th className="px-4 py-2.5 text-right font-semibold text-slate-300">Weighted F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 bg-[#0E172A]">
              {allBenchmarks.map((row: any, idx: number) => {
                const isBest = row.model === 'Linear SVM (tuned)';
                return (
                  <tr key={idx} className={isBest ? 'bg-blue-500/15 font-semibold' : 'hover:bg-slate-800/40'}>
                    <td className={`px-4 py-2.5 ${isBest ? 'text-blue-200' : 'text-slate-100'}`}>
                      {row.model}
                    </td>
                    <td className="px-4 py-2.5 text-slate-300">{row.features}</td>
                    <td className="px-4 py-2.5 text-right text-slate-100">
                      {(row.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="px-4 py-2.5 text-right text-yellow-300">
                      {row.f1_macro.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right text-emerald-300">
                      {row.f1_weighted.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Separate Explicit Supervised Training Workflow */}
      <section className="bg-[#0E172A] border border-slate-800 rounded-xl p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-white">
            Explicit Supervised Training Workflow (Labelled Datasets Only)
          </h2>
          <p className="mt-1 text-xs text-slate-300">
            Prediction never retrains the model on unlabeled data. To train a separate custom
            model on your own labelled CSV/Excel dataset (using a stratified 80/20 split),
            upload it explicitly below.
          </p>
        </div>

        <form onSubmit={handleRunTraining} className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <input
              ref={trainInputRef}
              type="file"
              accept=".csv,.xlsx,.xls"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.[0]) {
                  handleSelectTrainFile(e.target.files[0]);
                  e.target.value = '';
                }
              }}
            />
            <button
              type="button"
              onClick={() => trainInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-blue-300 bg-blue-500/15 border border-blue-500/30 hover:bg-blue-500/25 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <FileSpreadsheet className="w-4 h-4" />
              <span>{trainFile ? trainFile.name : 'Choose Labelled CSV / Excel File'}</span>
            </button>
            {trainPreview && (
              <span className="text-xs text-slate-400 tabular-nums">
                {trainPreview.total_rows.toLocaleString()} rows · {trainPreview.total_columns} columns
              </span>
            )}
          </div>

          {trainPreview && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label
                  htmlFor="train-text-col"
                  className="block text-xs font-semibold text-slate-300 mb-1"
                >
                  Text Column
                </label>
                <select
                  id="train-text-col"
                  value={trainTextCol}
                  onChange={(e) => setTrainTextCol(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100"
                >
                  {trainPreview.columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="train-label-col"
                  className="block text-xs font-semibold text-slate-300 mb-1"
                >
                  Sentiment Label Column
                </label>
                <select
                  id="train-label-col"
                  value={trainLabelCol}
                  onChange={(e) => setTrainLabelCol(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100"
                >
                  {trainPreview.columns.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="train-algo"
                  className="block text-xs font-semibold text-slate-300 mb-1"
                >
                  Algorithm
                </label>
                <select
                  id="train-algo"
                  value={trainAlgo}
                  onChange={(e) => setTrainAlgo(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100"
                >
                  {Object.entries(info.retrain_algorithms || {}).map(([key, label]) => (
                    <option key={key} value={key}>
                      {String(label)}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}

          {trainError && (
            <div
              role="alert"
              className="flex items-start gap-2 px-4 py-3 text-xs text-red-200 bg-red-950/60 border border-red-500/40 rounded-lg"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
              <span>{trainError}</span>
            </div>
          )}

          {trainMessage && (
            <div className="flex items-start gap-2 px-4 py-3 text-xs text-emerald-200 bg-emerald-950/60 border border-emerald-500/40 rounded-lg">
              <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-400" />
              <span>{trainMessage}</span>
            </div>
          )}

          {trainPreview && (
            <button
              type="submit"
              disabled={training}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-500 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              {training ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <RefreshCw className="w-3.5 h-3.5" />
              )}
              <span>{training ? 'Training Custom Model...' : 'Train & Activate Custom Model'}</span>
            </button>
          )}
        </form>
      </section>
    </div>
  );
};
