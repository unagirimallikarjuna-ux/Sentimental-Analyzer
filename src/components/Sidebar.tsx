import React from 'react';
import {
  BarChart3,
  Cpu,
  FileSpreadsheet,
  History,
  Image as ImageIcon,
  LayoutDashboard,
  X,
} from 'lucide-react';
import type { AppPage } from '../types/sentiment';

interface SidebarProps {
  activePage: AppPage;
  onNavigate: (page: AppPage) => void;
  hasDashboardData: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{
  id: AppPage;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'image-upload', label: 'Image Analysis', icon: ImageIcon },
  { id: 'dataset-upload', label: 'Dataset Analysis', icon: FileSpreadsheet },
  { id: 'dashboard', label: 'Dashboard', icon: BarChart3 },
  { id: 'history', label: 'Prediction History', icon: History },
  { id: 'model-info', label: 'Model Information', icon: Cpu },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activePage,
  onNavigate,
  hasDashboardData,
  mobileOpen,
  onCloseMobile,
}) => {
  const handleSelect = (page: AppPage) => {
    onNavigate(page);
    onCloseMobile();
  };

  const navContent = (
    <div className="flex h-full flex-col bg-[#0B1221] border-r border-slate-800/90">
      <div className="flex items-center justify-between px-6 py-5 border-b border-slate-800/90">
        <button
          type="button"
          onClick={() => handleSelect('overview')}
          className="text-left text-base font-bold tracking-tight text-slate-100 hover:text-blue-400 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-blue-500 rounded"
        >
          Overview
        </button>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="lg:hidden p-2 text-slate-400 hover:text-slate-100 rounded-lg"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      <nav aria-label="Primary navigation" className="flex-1 px-3 py-5 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleSelect(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`w-full flex items-center justify-between gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-blue-500 ${
                isActive
                  ? 'bg-blue-600/20 text-blue-300 border border-blue-500/30'
                  : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-100 border border-transparent'
              }`}
            >
              <span className="flex items-center gap-3 min-w-0">
                <Icon
                  className={`w-4 h-4 shrink-0 ${
                    isActive ? 'text-blue-400' : 'text-slate-500'
                  }`}
                />
                <span className="truncate">{item.label}</span>
              </span>
              {item.id === 'dashboard' && hasDashboardData && (
                <span className="text-xs font-medium text-emerald-400 tabular-nums shrink-0">
                  Active
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="px-6 py-4 border-t border-slate-800/90 text-xs text-slate-400 space-y-1">
        <p className="font-medium text-slate-200">Twitter US Airline Sentiment</p>
        <p>Linear SVM + TF-IDF · 3 Classes</p>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block w-64 shrink-0 h-screen sticky top-0">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-64 max-w-[80vw] h-full shadow-2xl">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
};
