export type SentimentLabel = 'positive' | 'negative' | 'neutral';

export type AppPage =
  | 'overview'
  | 'image-upload'
  | 'dataset-upload'
  | 'dashboard'
  | 'history'
  | 'model-info';

export interface AnalysisRecord {
  id: string;
  row_index: number;
  original_text: string;
  preprocessed_text: string;
  predicted_sentiment: SentimentLabel;
  probabilities: Record<SentimentLabel, number> | null;
  true_label: SentimentLabel | null;
  is_correct: boolean | null;
  timestamp: string | null;
  metadata: Record<string, string | number | null | undefined>;
}

export interface DistributionItem {
  sentiment: SentimentLabel;
  count: number;
  percentage: number;
}

export interface WordFrequencyItem {
  word: string;
  count: number;
}

export interface TrendPoint {
  date: string;
  positive: number;
  negative: number;
  neutral: number;
  total: number;
}

export interface PerClassMetric {
  label: SentimentLabel;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface EvaluationMetrics {
  evaluated_count: number;
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  precision_weighted: number;
  recall_weighted: number;
  f1_weighted: number;
  per_class: PerClassMetric[];
  confusion_matrix: {
    labels: SentimentLabel[];
    matrix: number[][];
  };
}

export interface AnalysisSummary {
  analysis_id: string;
  created_at?: string;
  source_type: 'images' | 'records';
  source_name: string;
  status: string;
  errors: string[];
  model_info: {
    model_origin: 'original' | 'custom_trained';
    model_name: string;
    supports_probabilities: boolean;
    probability_note: string;
  };
  validation: {
    total_input_rows: number;
    valid_rows: number;
    skipped_empty_rows: number;
    missing_text_values?: number;
    duplicate_rows: number;
    text_column?: string;
    label_column?: string | null;
    date_column?: string | null;
  };
  kpis: {
    total_processed: number;
    positive_count: number;
    positive_pct: number;
    negative_count: number;
    negative_pct: number;
    neutral_count: number;
    neutral_pct: number;
  };
  distribution: DistributionItem[];
  word_frequencies: Record<SentimentLabel, WordFrequencyItem[]>;
  trends: TrendPoint[] | null;
  evaluation: EvaluationMetrics | null;
  findings: string[];
  records: AnalysisRecord[];
}

export interface DatasetPreview {
  filename: string;
  file_type: string;
  total_rows: number;
  total_columns: number;
  columns: string[];
  suggested_text_column: string | null;
  suggested_label_column: string | null;
  suggested_date_column: string | null;
  missing_by_column: Record<string, number>;
  duplicate_rows: number;
  preview_rows: Record<string, string>[];
}

export interface AnalyzeTextResponse {
  original_text: string;
  preprocessed_text: string;
  predicted_sentiment: SentimentLabel;
  probabilities: Record<SentimentLabel, number> | null;
  model_origin: 'original' | 'custom_trained';
  model_name: string;
  supports_probabilities: boolean;
  probability_note: string;
}

export interface HistoryItem {
  analysis_id: string;
  created_at: string;
  source_type: string;
  source_name: string;
  model_origin: string;
  model_name: string;
  total_processed: number;
  positive_count: number;
  negative_count: number;
  neutral_count: number;
  has_evaluation: number;
  accuracy: number | null;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_origin: string;
  model_name: string;
  ocr: {
    available: boolean;
    engine: string;
    version: string | null;
    error?: string;
  };
}
