import React, { useState } from 'react';
import {
  ArrowRight,
  FileSpreadsheet,
  Image as ImageIcon,
  Loader2,
  Send,
} from 'lucide-react';
import { analyzeText } from '../services/api';
import type { AnalyzeTextResponse, AppPage } from '../types/sentiment';
import { getSentimentStyles } from '../utils/dashboardHelpers';

interface OverviewPageProps {
  onNavigate: (page: AppPage) => void;
  activeModelName: string;
  activeModelOrigin: string;
}

const SAMPLE_SENTENCES = [
  'The flight was smooth and the crew were really friendly, thank you!',
  'Not happy at all, the flight was delayed for five hours.',
  'What time does the first flight to Boston leave tomorrow?',
];

export const OverviewPage: React.FC<OverviewPageProps> = ({
  onNavigate,
  activeModelName,
  activeModelOrigin,
}) => {
  const [inputText, setInputText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeTextResponse | null>(null);

  const handleAnalyzeSingle = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputText.trim();
    if (!trimmed) {
      setError('Enter a sentence or tweet to classify.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await analyzeText(trimmed);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to classify text.');
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const resultTone = result ? getSentimentStyles(result.predicted_sentiment) : null;

  return (
    <div className="space-y-8">
      <section className="bg-gradient-to-br from-[#0F1B33] via-[#0E172A] to-[#0B1221] border border-slate-800 rounded-xl p-6 lg:p-8">
        <div className="max-w-3xl space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-blue-300/90">
            <span>Internship Project Workbench</span>
            <span aria-hidden="true" className="text-slate-500">·</span>
            <span className="text-yellow-300">{activeModelName}</span>
            <span aria-hidden="true" className="text-slate-500">·</span>
            <span className="text-emerald-300">
              {activeModelOrigin === 'original'
                ? 'Original Notebook Model'
                : 'Custom Trained Model'}
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-white [text-wrap:balance]">
            Sentiment Analysis Using NLP
          </h1>
          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            Classify text into Positive, Negative, and Neutral sentiment using the
            negation-preserving NLTK preprocessing pipeline and tuned Linear SVM
            classifier trained on 14,407 unique tweets from the Twitter US Airline
            Sentiment dataset.
          </p>
        </div>

        <div className="mt-6 pt-6 border-t border-slate-800 grid grid-cols-2 lg:grid-cols-4 gap-6">
          <div>
            <p className="text-xs font-medium text-blue-400">Cleaned Dataset</p>
            <p className="mt-1 text-2xl font-bold text-white tabular-nums">14,407</p>
            <p className="text-xs text-slate-400">From 14,640 raw tweets</p>
          </div>
          <div>
            <p className="text-xs font-medium text-emerald-400">Test Accuracy</p>
            <p className="mt-1 text-2xl font-bold text-white tabular-nums">79.84%</p>
            <p className="text-xs text-slate-400">2,882 stratified test samples</p>
          </div>
          <div>
            <p className="text-xs font-medium text-yellow-400">Macro F1-Score</p>
            <p className="mt-1 text-2xl font-bold text-white tabular-nums">0.7363</p>
            <p className="text-xs text-slate-400">Weighted F1: 0.7957</p>
          </div>
          <div>
            <p className="text-xs font-medium text-orange-400">Winning Pipeline</p>
            <p className="mt-1 text-lg font-bold text-white">Linear SVM + TF-IDF</p>
            <p className="text-xs text-slate-400">C=0.1 · balanced · (1,2)-grams</p>
          </div>
        </div>
      </section>

      <section aria-labelledby="upload-methods-heading" className="space-y-4">
        <div className="flex items-baseline justify-between gap-4">
          <h2 id="upload-methods-heading" className="text-lg font-semibold text-white">
            Choose an Upload Method
          </h2>
          <span className="text-xs text-slate-400">
            Both inputs feed the same trained NLP pipeline
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="bg-[#0E172A] border border-slate-800 hover:border-blue-500/50 transition-colors rounded-xl p-6 flex flex-col justify-between">
            <div className="space-y-3">
              <div className="w-10 h-10 rounded-lg bg-blue-500/15 border border-blue-500/30 flex items-center justify-center text-blue-400">
                <ImageIcon className="w-5 h-5" />
              </div>
              <h3 className="text-lg font-semibold text-white">
                Image Upload &amp; OCR Analysis
              </h3>
              <p className="text-sm text-slate-300 leading-relaxed">
                Upload one or more PNG, JPG, or JPEG images containing text. Tesseract
                OCR extracts the written text and passes it to the sentiment classifier,
                never guessing sentiment from visual pixels.
              </p>
              <div className="pt-1 text-xs text-slate-400 flex flex-wrap gap-2">
                <span>PNG / JPG / JPEG</span>
                <span aria-hidden="true">·</span>
                <span>Multi-image support</span>
                <span aria-hidden="true">·</span>
                <span>Preview before analysis</span>
              </div>
            </div>

            <div className="mt-6 pt-4 border-t border-slate-800">
              <button
                type="button"
                onClick={() => onNavigate('image-upload')}
                className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-600 hover:bg-blue-500 rounded-lg transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-blue-500"
              >
                <span>Open Image OCR Upload</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="bg-[#0E172A] border border-slate-800 hover:border-emerald-500/50 transition-colors rounded-xl p-6 flex flex-col justify-between">
            <div className="space-y-3">
              <div className="w-10 h-10 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
                <FileSpreadsheet className="w-5 h-5" />
              </div>
              <h3 className="text-lg font-semibold text-white">
                CSV / Excel Dataset Upload
              </h3>
              <p className="text-sm text-slate-300 leading-relaxed">
                Upload .csv, .xlsx, or .xls files with Pandas inspection, automatic
                text and label column detection, missing-value validation, interactive
                analytics, and downloadable CSV or Excel output.
              </p>
              <div className="pt-1 text-xs text-slate-400 flex flex-wrap gap-2">
                <span>CSV / XLSX / XLS</span>
                <span aria-hidden="true">·</span>
                <span>Column mapping</span>
                <span aria-hidden="true">·</span>
                <span>Evaluation metrics if labelled</span>
              </div>
            </div>

            <div className="mt-6 pt-4 border-t border-slate-800">
              <button
                type="button"
                onClick={() => onNavigate('dataset-upload')}
                className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-emerald-600 hover:bg-emerald-500 rounded-lg transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-emerald-500"
              >
                <span>Open Dataset Upload</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      </section>

      <section
        aria-labelledby="quick-text-heading"
        className="bg-[#0E172A] border border-slate-800 rounded-xl p-6"
      >
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
          <div>
            <h2 id="quick-text-heading" className="text-base font-semibold text-white">
              Quick Single-Text Sentiment Check
            </h2>
            <p className="text-xs text-slate-400">
              Test how the NLTK preprocessing and negation handling classify a single sentence.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_SENTENCES.map((sample, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => {
                  setInputText(sample);
                  setError(null);
                }}
                className="px-2.5 py-1 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                Sample {idx + 1}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleAnalyzeSingle} className="space-y-3">
          <label htmlFor="quick-text-input" className="sr-only">
            Enter text to classify
          </label>
          <div className="flex flex-col sm:flex-row gap-3">
            <input
              id="quick-text-input"
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="Type a tweet, review, or message (e.g. Not happy at all, the flight was delayed)..."
              className="flex-1 px-4 py-2.5 text-sm bg-[#090F1D] border border-slate-700 rounded-lg text-slate-100 placeholder:text-slate-500 focus:bg-[#0B1221] focus:border-blue-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-600 hover:bg-blue-500 disabled:opacity-60 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              {loading ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Send className="w-4 h-4" />
              )}
              <span>{loading ? 'Classifying...' : 'Analyze Text'}</span>
            </button>
          </div>
        </form>

        {error && (
          <div
            role="alert"
            className="mt-4 px-4 py-3 text-sm text-red-200 bg-red-950/60 border border-red-500/40 rounded-lg"
          >
            {error}
          </div>
        )}

        {result && resultTone && (
          <div className="mt-4 pt-4 border-t border-slate-800 grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <p className="text-xs font-medium text-slate-400">Predicted Sentiment</p>
              <p
                className={`mt-1 inline-flex items-center px-2.5 py-1 text-sm font-semibold rounded-md border ${resultTone.bgClass} ${resultTone.textClass} ${resultTone.borderClass}`}
              >
                {resultTone.label}
              </p>
            </div>
            <div className="md:col-span-2">
              <p className="text-xs font-medium text-slate-400">
                Preprocessed Tokens (NLTK + Negations Retained)
              </p>
              <p className="mt-1 font-mono text-xs sm:text-sm text-slate-200 bg-[#090F1D] border border-slate-800 rounded-lg px-3 py-2 break-words">
                {result.preprocessed_text}
              </p>
              {result.supports_probabilities && result.probabilities ? (
                <div className="mt-2 flex flex-wrap gap-4 text-xs text-slate-300 tabular-nums">
                  <span className="text-emerald-400">
                    Positive: {(result.probabilities.positive * 100).toFixed(1)}%
                  </span>
                  <span className="text-orange-400">
                    Neutral: {(result.probabilities.neutral * 100).toFixed(1)}%
                  </span>
                  <span className="text-red-400">
                    Negative: {(result.probabilities.negative * 100).toFixed(1)}%
                  </span>
                </div>
              ) : (
                <p className="mt-2 text-xs text-slate-400">{result.probability_note}</p>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
