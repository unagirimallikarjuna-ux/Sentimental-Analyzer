import type { AnalysisRecord, SentimentLabel } from '../types/sentiment';

export type SortField = 'row_index' | 'predicted_sentiment' | 'true_label' | 'original_text';
export type SortDirection = 'asc' | 'desc';

export interface RecordFilterOptions {
  sentimentFilter: 'all' | SentimentLabel;
  searchQuery: string;
  metadataFilterColumn?: string;
  metadataFilterValue?: string;
  sortField: SortField;
  sortDirection: SortDirection;
}

export function filterAndSortRecords(
  records: AnalysisRecord[],
  options: RecordFilterOptions,
): AnalysisRecord[] {
  const query = options.searchQuery.trim().toLowerCase();

  const filtered = records.filter((rec) => {
    if (options.sentimentFilter !== 'all' && rec.predicted_sentiment !== options.sentimentFilter) {
      return false;
    }
    if (
      options.metadataFilterColumn &&
      options.metadataFilterValue &&
      options.metadataFilterValue !== 'all'
    ) {
      const val = String(rec.metadata?.[options.metadataFilterColumn] ?? '');
      if (val !== options.metadataFilterValue) {
        return false;
      }
    }
    if (query) {
      const haystack = `${rec.original_text} ${rec.preprocessed_text} ${rec.predicted_sentiment} ${rec.true_label ?? ''}`.toLowerCase();
      if (!haystack.includes(query)) {
        return false;
      }
    }
    return true;
  });

  const dir = options.sortDirection === 'asc' ? 1 : -1;
  return [...filtered].sort((a, b) => {
    if (options.sortField === 'row_index') {
      return (a.row_index - b.row_index) * dir;
    }
    const valA = String(a[options.sortField] ?? '').toLowerCase();
    const valB = String(b[options.sortField] ?? '').toLowerCase();
    return valA.localeCompare(valB) * dir;
  });
}

export function extractFilterableMetadataFields(
  records: AnalysisRecord[],
): Array<{ field: string; values: string[] }> {
  if (!records.length) return [];
  const candidateKeys = Object.keys(records[0].metadata || {}).filter(
    (k) => k !== 'image_data_url' && k !== 'filename',
  );
  const out: Array<{ field: string; values: string[] }> = [];
  for (const key of candidateKeys) {
    const distinct = Array.from(
      new Set(
        records
          .map((r) => r.metadata?.[key])
          .filter((v): v is string | number => v !== null && v !== undefined && String(v).trim() !== '')
          .map((v) => String(v)),
      ),
    ).sort();
    if (distinct.length >= 2 && distinct.length <= 20) {
      out.push({ field: key, values: distinct });
    }
  }
  return out;
}

export function getSentimentStyles(sentiment: SentimentLabel): {
  label: string;
  textClass: string;
  bgClass: string;
  borderClass: string;
  hex: string;
} {
  if (sentiment === 'positive') {
    return {
      label: 'Positive',
      textClass: 'text-emerald-300',
      bgClass: 'bg-emerald-500/15',
      borderClass: 'border-emerald-500/40',
      hex: '#22C55E',
    };
  }
  if (sentiment === 'negative') {
    return {
      label: 'Negative',
      textClass: 'text-red-300',
      bgClass: 'bg-red-500/15',
      borderClass: 'border-red-500/40',
      hex: '#EF4444',
    };
  }
  return {
    label: 'Neutral',
    textClass: 'text-orange-300',
    bgClass: 'bg-orange-500/15',
    borderClass: 'border-orange-500/40',
    hex: '#F97316',
  };
}

export function validateImageFileClient(file: File): string | null {
  const allowedExts = ['.png', '.jpg', '.jpeg'];
  const lower = file.name.toLowerCase();
  if (!allowedExts.some((ext) => lower.endsWith(ext))) {
    return `"${file.name}" is not a supported image format. Upload PNG, JPG, or JPEG.`;
  }
  if (file.size === 0) {
    return `"${file.name}" is empty (0 bytes).`;
  }
  if (file.size > 10 * 1024 * 1024) {
    return `"${file.name}" exceeds the 10 MB per-image limit.`;
  }
  return null;
}

export function validateDatasetFileClient(file: File): string | null {
  const allowedExts = ['.csv', '.xlsx', '.xls'];
  const lower = file.name.toLowerCase();
  if (!allowedExts.some((ext) => lower.endsWith(ext))) {
    return `"${file.name}" is not supported. Upload a .csv, .xlsx, or .xls file.`;
  }
  if (file.size === 0) {
    return `"${file.name}" is empty (0 bytes).`;
  }
  if (file.size > 25 * 1024 * 1024) {
    return `"${file.name}" exceeds the 25 MB dataset limit.`;
  }
  return null;
}
