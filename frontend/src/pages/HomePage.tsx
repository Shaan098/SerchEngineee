import { useState } from 'react';
import { SearchBar } from '../components/SearchBar';

const EXAMPLE_QUERIES = [
  'machine learning', '"black hole"', 'python~2', 'quantum mechanics',
  'climate change', 'World War II', 'DNA genetics', 'Albert Einstein',
];

interface HomePageProps {
  onSearch: (query: string) => void;
}

export function HomePage({ onSearch }: HomePageProps) {
  return (
    <main className="hero" role="main">
      {/* Animated logo mark */}
      <div className="hero__logo" aria-hidden="true">
        <svg width="72" height="72" viewBox="0 0 72 72" fill="none">
          <defs>
            <linearGradient id="logo-grad" x1="0" y1="0" x2="72" y2="72" gradientUnits="userSpaceOnUse">
              <stop stopColor="#4facfe"/>
              <stop offset="1" stopColor="#00f2fe"/>
            </linearGradient>
          </defs>
          <rect width="72" height="72" rx="20" fill="url(#logo-grad)" opacity="0.15"/>
          <circle cx="30" cy="30" r="14" stroke="url(#logo-grad)" strokeWidth="3" fill="none"/>
          <path d="M41 41 L54 54" stroke="url(#logo-grad)" strokeWidth="3" strokeLinecap="round"/>
          <circle cx="30" cy="30" r="6" fill="url(#logo-grad)" opacity="0.5"/>
        </svg>
      </div>

      <h1 className="hero__title">Nexus Search</h1>
      <p className="hero__subtitle">
        A custom inverted-index search engine over 200K Wikipedia articles —
        built from scratch with BM25 ranking, phrase search, and fuzzy matching.
      </p>

      <div className="hero__search">
        <SearchBar onSearch={onSearch} autoFocus />

        {/* Query syntax hints */}
        <div className="syntax-hints" style={{ justifyContent: 'center', marginTop: 16 }}>
          <div className="syntax-pill"><span>"phrase"</span> exact phrase</div>
          <div className="syntax-pill">word<span>~2</span> fuzzy</div>
          <div className="syntax-pill">a <span>OR</span> b</div>
          <div className="syntax-pill"><span>-</span>exclude</div>
        </div>
      </div>

      {/* Example chips */}
      <div className="hero__chips" role="list" aria-label="Example queries">
        {EXAMPLE_QUERIES.map(q => (
          <button
            key={q}
            className="chip"
            onClick={() => onSearch(q)}
            role="listitem"
            aria-label={`Search for ${q}`}
          >
            {q}
          </button>
        ))}
      </div>

      {/* Tech badge strip */}
      <div style={{
        display: 'flex', gap: 10, marginTop: 48, flexWrap: 'wrap', justifyContent: 'center'
      }}>
        {['Custom Inverted Index', 'BM25 Ranking', 'SPIMI Indexing', 'VByte Compression',
          'Phrase Search', 'Fuzzy Matching', 'Redis Cache', 'FastAPI'].map(tech => (
          <span key={tech} style={{
            fontSize: '0.72rem', padding: '4px 10px',
            background: 'rgba(255,255,255,0.04)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: '999px', color: 'var(--text-tertiary)'
          }}>
            {tech}
          </span>
        ))}
      </div>
    </main>
  );
}
