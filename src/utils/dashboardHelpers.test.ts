import test from 'node:test';
import assert from 'node:assert/strict';
import {
  extractFilterableMetadataFields,
  filterAndSortRecords,
  validateDatasetFileClient,
  validateImageFileClient,
} from './dashboardHelpers';
import type { AnalysisRecord } from '../types/sentiment';

const SAMPLE_RECORDS: AnalysisRecord[] = [
  {
    id: '1',
    row_index: 1,
    original_text: 'Flight was smooth and friendly thank you',
    preprocessed_text: 'flight smooth friendly thank',
    predicted_sentiment: 'positive',
    probabilities: null,
    true_label: 'positive',
    is_correct: true,
    timestamp: null,
    metadata: { airline: 'JetBlue' },
  },
  {
    id: '2',
    row_index: 2,
    original_text: 'Not happy at all, flight delayed five hours',
    preprocessed_text: 'not happy flight delayed five hour',
    predicted_sentiment: 'negative',
    probabilities: null,
    true_label: 'negative',
    is_correct: true,
    timestamp: null,
    metadata: { airline: 'United' },
  },
  {
    id: '3',
    row_index: 3,
    original_text: 'What time does the flight to Boston leave',
    preprocessed_text: 'time flight boston leave',
    predicted_sentiment: 'neutral',
    probabilities: null,
    true_label: 'neutral',
    is_correct: true,
    timestamp: null,
    metadata: { airline: 'Delta' },
  },
];

test('filterAndSortRecords filters by sentiment, metadata, and search query', () => {
  const onlyNeg = filterAndSortRecords(SAMPLE_RECORDS, {
    sentimentFilter: 'negative',
    searchQuery: '',
    sortField: 'row_index',
    sortDirection: 'asc',
  });
  assert.equal(onlyNeg.length, 1);
  assert.equal(onlyNeg[0].id, '2');

  const searchBoston = filterAndSortRecords(SAMPLE_RECORDS, {
    sentimentFilter: 'all',
    searchQuery: 'boston',
    sortField: 'row_index',
    sortDirection: 'asc',
  });
  assert.equal(searchBoston.length, 1);
  assert.equal(searchBoston[0].predicted_sentiment, 'neutral');

  const byAirline = filterAndSortRecords(SAMPLE_RECORDS, {
    sentimentFilter: 'all',
    searchQuery: '',
    metadataFilterColumn: 'airline',
    metadataFilterValue: 'JetBlue',
    sortField: 'row_index',
    sortDirection: 'asc',
  });
  assert.equal(byAirline.length, 1);
  assert.equal(byAirline[0].id, '1');
});

test('filterAndSortRecords sorts descending by row_index and predicted_sentiment', () => {
  const descRows = filterAndSortRecords(SAMPLE_RECORDS, {
    sentimentFilter: 'all',
    searchQuery: '',
    sortField: 'row_index',
    sortDirection: 'desc',
  });
  assert.deepEqual(
    descRows.map((r) => r.row_index),
    [3, 2, 1],
  );

  const alphaSent = filterAndSortRecords(SAMPLE_RECORDS, {
    sentimentFilter: 'all',
    searchQuery: '',
    sortField: 'predicted_sentiment',
    sortDirection: 'asc',
  });
  assert.deepEqual(
    alphaSent.map((r) => r.predicted_sentiment),
    ['negative', 'neutral', 'positive'],
  );
});

test('extractFilterableMetadataFields returns categorical fields with 2..20 values', () => {
  const fields = extractFilterableMetadataFields(SAMPLE_RECORDS);
  assert.equal(fields.length, 1);
  assert.equal(fields[0].field, 'airline');
  assert.deepEqual(fields[0].values, ['Delta', 'JetBlue', 'United']);
});

test('validateImageFileClient and validateDatasetFileClient enforce extensions and non-empty files', () => {
  const validPng = new File(['abc'], 'photo.png', { type: 'image/png' });
  const badExtImg = new File(['abc'], 'doc.pdf', { type: 'application/pdf' });
  const emptyImg = new File([], 'empty.jpg', { type: 'image/jpeg' });
  assert.equal(validateImageFileClient(validPng), null);
  assert.ok(validateImageFileClient(badExtImg));
  assert.ok(validateImageFileClient(emptyImg));

  const validCsv = new File(['text\nhi'], 'tweets.csv', { type: 'text/csv' });
  const validXlsx = new File(['abc'], 'tweets.xlsx');
  const badExtData = new File(['abc'], 'tweets.json');
  assert.equal(validateDatasetFileClient(validCsv), null);
  assert.equal(validateDatasetFileClient(validXlsx), null);
  assert.ok(validateDatasetFileClient(badExtData));
});
