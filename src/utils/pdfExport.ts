import { jsPDF } from 'jspdf';
import type { AnalysisSummary } from '../types/sentiment';

export function exportDashboardPdf(summary: AnalysisSummary): void {
  const doc = new jsPDF({ unit: 'pt', format: 'a4' });
  const margin = 44;
  let y = 52;
  const maxWidth = 507;

  const addLine = (text: string, size = 10, bold = false, gap = 16) => {
    doc.setFont('helvetica', bold ? 'bold' : 'normal');
    doc.setFontSize(size);
    const wrapped = doc.splitTextToSize(text, maxWidth);
    for (const line of wrapped) {
      if (y > 770) {
        doc.addPage();
        y = 52;
      }
      doc.text(line, margin, y);
      y += gap;
    }
  };

  addLine('Sentiment Analysis Using NLP — Summary Report', 16, true, 22);
  addLine(
    `Source: ${summary.source_name} (${summary.source_type})  |  Model: ${summary.model_info.model_name} (${summary.model_info.model_origin})`,
    10,
    false,
    18,
  );
  y += 6;

  addLine('Key Performance Summary', 12, true, 18);
  addLine(`Total Processed: ${summary.kpis.total_processed.toLocaleString()}`, 10, false, 15);
  addLine(
    `Positive: ${summary.kpis.positive_count.toLocaleString()} (${summary.kpis.positive_pct.toFixed(1)}%)   |   ` +
      `Negative: ${summary.kpis.negative_count.toLocaleString()} (${summary.kpis.negative_pct.toFixed(1)}%)   |   ` +
      `Neutral: ${summary.kpis.neutral_count.toLocaleString()} (${summary.kpis.neutral_pct.toFixed(1)}%)`,
    10,
    false,
    18,
  );

  if (summary.evaluation) {
    y += 4;
    addLine('Evaluation Against Ground-Truth Labels', 12, true, 18);
    addLine(
      `Evaluated Samples: ${summary.evaluation.evaluated_count.toLocaleString()}  |  ` +
        `Accuracy: ${(summary.evaluation.accuracy * 100).toFixed(2)}%  |  ` +
        `Macro F1: ${summary.evaluation.f1_macro.toFixed(4)}  |  ` +
        `Weighted F1: ${summary.evaluation.f1_weighted.toFixed(4)}`,
      10,
      false,
      16,
    );
    for (const row of summary.evaluation.per_class) {
      addLine(
        `  - ${row.label.toUpperCase()}: Precision ${row.precision.toFixed(4)}, Recall ${row.recall.toFixed(4)}, F1 ${row.f1_score.toFixed(4)} (Support: ${row.support})`,
        9.5,
        false,
        14,
      );
    }
  }

  y += 6;
  addLine('Key Findings', 12, true, 18);
  for (const f of summary.findings) {
    addLine(`• ${f}`, 10, false, 15);
  }

  y += 6;
  addLine('Sample Processed Records (Top 15)', 12, true, 18);
  for (const r of summary.records.slice(0, 15)) {
    const snippet = r.original_text.replace(/\s+/g, ' ').slice(0, 110);
    const labelStr = r.true_label
      ? `Predicted: ${r.predicted_sentiment} | Actual: ${r.true_label}`
      : `Predicted: ${r.predicted_sentiment}`;
    addLine(`#${r.row_index} [${labelStr}] — ${snippet}`, 9, false, 14);
  }

  doc.save(`sentiment_summary_${summary.analysis_id}.pdf`);
}
