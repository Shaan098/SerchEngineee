import { useState, useEffect, useCallback } from 'react';
import { search, SearchResponse } from '../api/client';
import { SearchBar } from '../components/SearchBar';
import { ResultCard } from '../components/ResultCard';
import { Pagination } from '../components/Pagination';
import { SkeletonResults } from '../components/Skeleton';

interface ResultsPageProps {
  query: string;
  onSearch: (query: string) => void;
  onHome: () => void;
}

export function ResultsPage({ query, onSearch, onHome }: ResultsPageProps) {
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const PAGE_SIZE = 10;

  const runSearch = useCallback(async (q: string, p: number) => {
    setLoading(true);
    setError(null);
    try {
      const result = await search(q, p, PAGE_SIZE);
      setData(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Search failed. Is the API running?');
      setData(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    setPage(1);
    runSearch(query, 1);
  }, [query, runSearch]);

  const handlePageChange = (p: number) => {
    setPage(p);
    runSearch(query, p);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleNewSearch = (q: string) => {
    setPage(1);
    onSearch(q);
  };

  return (
    <div className="results-page">
      {/* Sticky header */}
      <header className="results-header">
        <div className="results-header__inner">
          <div
            className="results-header__logo"
            onClick={onHome}
            role="link"
            tabIndex={0}
            onKeyDown={e => e.key === 'Enter' && onHome()}
            aria-label="Go to home"
            id="header-logo"
          >
            Nexus
          </div>
          <div className="results-header__search">
            <SearchBar
              initialValue={query}
              onSearch={handleNewSearch}
              compact
            />
          </div>
        </div>
      </header>

      {/* Results content */}
      <div className="container container--wide" style={{ flex: 1, padding: '24px' }}>
        {/* Stats bar */}
        {data && !loading && (
          <div className="stats-bar">
            <span className="stats-bar__count">
              About <strong>{data.total_hits.toLocaleString()}</strong> results
            </span>
            <span className={`badge badge--time`}>
              <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>
              </svg>
              {data.query_time_ms.toFixed(1)} ms
            </span>
            <span className={`badge ${data._cache_hit ? 'badge--cache-hit' : 'badge--cache-miss'}`}>
              {data._cache_hit ? '⚡ Cache hit' : '🔍 Cache miss'}
            </span>
            {data.page > 1 && (
              <span style={{ color: 'var(--text-tertiary)', fontSize: '0.8rem' }}>
                Page {data.page}
              </span>
            )}
          </div>
        )}

        {/* Error state */}
        {error && (
          <div className="empty-state">
            <div className="empty-state__icon">⚠️</div>
            <h2 className="empty-state__title">Something went wrong</h2>
            <p className="empty-state__desc">{error}</p>
            <button
              className="search-bar__btn"
              onClick={() => runSearch(query, page)}
              style={{ margin: '0 auto' }}
              id="retry-btn"
            >
              Retry
            </button>
          </div>
        )}

        {/* Loading skeletons */}
        {loading && <SkeletonResults />}

        {/* Results list */}
        {!loading && !error && data && (
          <>
            {data.results.length > 0 ? (
              <main id="results-main" role="main" aria-label={`Search results for ${query}`}>
                <div className="results-list">
                  {data.results.map((result, i) => (
                    <ResultCard
                      key={result.doc_id}
                      result={result}
                      query={query}
                      index={i}
                    />
                  ))}
                </div>

                <Pagination
                  page={page}
                  totalHits={data.total_hits}
                  pageSize={PAGE_SIZE}
                  onPage={handlePageChange}
                />
              </main>
            ) : (
              <div className="empty-state">
                <div className="empty-state__icon">🔎</div>
                <h2 className="empty-state__title">No results found</h2>
                <p className="empty-state__desc">
                  Try different keywords, remove quotes for non-phrase search, or check the spelling.
                </p>
                <div className="syntax-hints" style={{ justifyContent: 'center' }}>
                  <div className="syntax-pill">Try <span>"exact phrase"</span></div>
                  <div className="syntax-pill">Or <span>fuzzy~2</span></div>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      <footer className="footer">
        Nexus Search · Custom inverted index · BM25 ranking · 200K Wikipedia articles
      </footer>
    </div>
  );
}
