interface PaginationProps {
  page: number;
  totalHits: number;
  pageSize: number;
  onPage: (page: number) => void;
}

export function Pagination({ page, totalHits, pageSize, onPage }: PaginationProps) {
  const totalPages = Math.ceil(totalHits / pageSize);
  if (totalPages <= 1) return null;

  const maxVisible = 7;
  const pages: (number | '…')[] = [];

  if (totalPages <= maxVisible) {
    for (let i = 1; i <= totalPages; i++) pages.push(i);
  } else {
    pages.push(1);
    if (page > 3) pages.push('…');
    for (let i = Math.max(2, page - 1); i <= Math.min(totalPages - 1, page + 1); i++) {
      pages.push(i);
    }
    if (page < totalPages - 2) pages.push('…');
    pages.push(totalPages);
  }

  return (
    <nav className="pagination" aria-label="Search result pages" role="navigation">
      <button
        className="pagination__btn"
        onClick={() => onPage(page - 1)}
        disabled={page === 1}
        aria-label="Previous page"
        id="pagination-prev"
      >
        ←
      </button>

      {pages.map((p, i) =>
        p === '…' ? (
          <span key={`ellipsis-${i}`} style={{ color: 'var(--text-tertiary)', padding: '0 4px' }}>…</span>
        ) : (
          <button
            key={p}
            className={`pagination__btn${page === p ? ' pagination__btn--active' : ''}`}
            onClick={() => onPage(p as number)}
            aria-label={`Page ${p}`}
            aria-current={page === p ? 'page' : undefined}
            id={`pagination-page-${p}`}
          >
            {p}
          </button>
        )
      )}

      <button
        className="pagination__btn"
        onClick={() => onPage(page + 1)}
        disabled={page === totalPages}
        aria-label="Next page"
        id="pagination-next"
      >
        →
      </button>
    </nav>
  );
}
