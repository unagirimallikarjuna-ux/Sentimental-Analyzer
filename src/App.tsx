/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useState } from 'react';
import { Menu } from 'lucide-react';
import { Sidebar } from './components/Sidebar';
import { SentimentDashboard } from './dashboard/SentimentDashboard';
import { DatasetAnalysisPage } from './pages/DatasetAnalysisPage';
import { HistoryPage } from './pages/HistoryPage';
import { ImageAnalysisPage } from './pages/ImageAnalysisPage';
import { ModelInfoPage } from './pages/ModelInfoPage';
import { OverviewPage } from './pages/OverviewPage';
import { fetchAnalysisSummary, fetchHealth } from './services/api';
import type { AnalysisSummary, AppPage } from './types/sentiment';

const PAGE_TITLES: Record<AppPage, string> = {
  overview: 'Overview',
  'image-upload': 'Image Upload & OCR',
  'dataset-upload': 'Dataset Upload & Analysis',
  dashboard: 'Sentiment Dashboard',
  history: 'Prediction History',
  'model-info': 'Model Information',
};

export default function App() {
  const [activePage, setActivePage] = useState<AppPage>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [summary, setSummary] = useState<AnalysisSummary | null>(null);
  const [modelName, setModelName] = useState('Linear SVM (tuned)');
  const [modelOrigin, setModelOrigin] = useState('original');
  const [backendError, setBackendError] = useState<string | null>(null);

  const syncHealth = useCallback(async () => {
    try {
      const h = await fetchHealth();
      if (h.model_name) setModelName(h.model_name);
      if (h.model_origin) setModelOrigin(h.model_origin);
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error
          ? err.message
          : 'Unable to reach the Python NLP backend.',
      );
    }
  }, []);

  useEffect(() => {
    syncHealth();
    fetchAnalysisSummary()
      .then((res) => {
        if (res.has_analysis && res.analysis) {
          setSummary(res.analysis);
        }
      })
      .catch(() => {
        // Ignore initial empty summary fetch errors; health banner reports connectivity
      });
  }, [syncHealth]);

  const handleAnalysisComplete = (newSummary: AnalysisSummary) => {
    setSummary(newSummary);
    setActivePage('dashboard');
  };

  const handleClearAnalysis = () => {
    setSummary(null);
    setActivePage('overview');
  };

  return (
    <div className="min-h-screen flex bg-[#070B14] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        hasDashboardData={Boolean(summary)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0 bg-[radial-gradient(ellipse_at_top_right,_rgba(37,99,235,0.12),_transparent_55%)]">
        <header className="sticky top-0 z-30 bg-[#0B1221]/95 backdrop-blur-sm border-b border-slate-800/90 px-6 py-3.5 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-2 -ml-2 text-slate-300 hover:text-white rounded-lg"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              {activePage === 'overview' ? (
                <span className="font-semibold text-slate-100 truncate">Overview</span>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => setActivePage('overview')}
                    className="text-slate-400 hover:text-slate-200 transition-colors hidden sm:inline whitespace-nowrap shrink-0"
                  >
                    Overview
                  </button>
                  <span className="text-slate-600 hidden sm:inline" aria-hidden="true">
                    /
                  </span>
                  <span className="font-semibold text-slate-100 truncate">
                    {PAGE_TITLES[activePage]}
                  </span>
                </>
              )}
            </div>
          </div>

          <div className="flex items-center gap-4 shrink-0">
            <span className="hidden md:inline text-xs text-slate-400 whitespace-nowrap">
              {modelName} ·{' '}
              {modelOrigin === 'original' ? 'Original Model' : 'Custom Model'}
            </span>
            {activePage !== 'dataset-upload' && (
              <button
                type="button"
                onClick={() => setActivePage('dataset-upload')}
                className="px-3.5 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-500 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                New Dataset Analysis
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-6 lg:p-8 max-w-[1320px] w-full mx-auto">
          {backendError && (
            <div
              role="alert"
              className="mb-6 px-4 py-3 text-sm text-red-200 bg-red-950/60 border border-red-500/40 rounded-xl"
            >
              Backend connection notice: {backendError}
            </div>
          )}

          {activePage === 'overview' && (
            <OverviewPage
              onNavigate={setActivePage}
              activeModelName={modelName}
              activeModelOrigin={modelOrigin}
            />
          )}

          {activePage === 'image-upload' && (
            <ImageAnalysisPage onAnalysisComplete={handleAnalysisComplete} />
          )}

          {activePage === 'dataset-upload' && (
            <DatasetAnalysisPage onAnalysisComplete={handleAnalysisComplete} />
          )}

          {activePage === 'dashboard' && (
            <SentimentDashboard
              summary={summary}
              onClearAnalysis={handleClearAnalysis}
              onNavigate={setActivePage}
            />
          )}

          {activePage === 'history' && (
            <HistoryPage
              onOpenAnalysis={(loaded) => {
                setSummary(loaded);
                setActivePage('dashboard');
              }}
            />
          )}

          {activePage === 'model-info' && (
            <ModelInfoPage onModelChanged={syncHealth} />
          )}
        </main>
      </div>
    </div>
  );
}
