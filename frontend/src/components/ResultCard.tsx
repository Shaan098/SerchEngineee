import React from 'react';
import { SearchResult } from '../api/client';

interface ResultCardProps {
  result: SearchResult;
  query: string;
  index: number;
}

function highlightSnippet(text: string, query: string): React.ReactNode {
  // Highlight query terms in the snippet
  const terms = query
    .toLowerCase()
    .replace(/['"]/g, '')
    .split(/\s+/)
    .filter(t => t.length > 2);

  if (terms.length === 0) return text;

  const pattern = new RegExp(`(${terms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gi');
  const parts = text.split(pattern);

  return parts.map((part, i) =>
    pattern.test(part)
      ? <mark key={i}>{part}</mark>
      : <span key={i}>{part}</span>
  );
}

function getDomainFromUrl(url: string): string {
  try {
    return new URL(url).hostname.replace('www.', '');
  } catch {
    return url;
  }
}

export function ResultCard({ result, query, index }: ResultCardProps) {
  const domain = getDomainFromUrl(result.url);

  return (
    <article
      className="result-card"
      style={{ animationDelay: `${index * 50}ms` }}
    >
      {/* URL breadcrumb */}
      <div className="result-card__url">
        <img
          className="result-card__favicon"
          src={`https://www.google.com/s2/favicons?domain=${domain}&sz=16`}
          alt=""
          aria-hidden="true"
          onError={(e) => { (e.target as HTMLImageElement).style.display = 'none'; }}
        />
        <span>{domain}</span>
        <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
          <path d="m9 18 6-6-6-6"/>
        </svg>
        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '400px' }}>
          {result.url}
        </span>
      </div>

      {/* Title */}
      <h2 className="result-card__title">
        <a href={result.url} target="_blank" rel="noopener noreferrer" id={`result-${result.doc_id}`}>
          {result.title}
        </a>
      </h2>

      {/* Snippet */}
      <p className="result-card__snippet">
        {highlightSnippet(result.snippet, query)}
      </p>

      {/* BM25 score (shown as debug info — recruiters love this) */}
      <div className="result-card__score">
        BM25 score: {result.score.toFixed(4)} · doc #{result.doc_id}
      </div>
    </article>
  );
}
