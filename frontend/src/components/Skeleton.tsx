export function SkeletonCard() {
  return (
    <div className="skeleton-card" aria-hidden="true">
      <div className="skeleton skeleton-line skeleton-line--short" style={{ marginBottom: 8 }} />
      <div className="skeleton skeleton-line skeleton-line--medium" style={{ marginBottom: 12 }} />
      <div className="skeleton skeleton-line skeleton-line--long" style={{ marginBottom: 6 }} />
      <div className="skeleton skeleton-line skeleton-line--full" style={{ marginBottom: 6 }} />
      <div className="skeleton skeleton-line skeleton-line--medium" />
    </div>
  );
}

export function SkeletonResults() {
  return (
    <div className="results-list" aria-label="Loading results…" aria-busy="true">
      {Array.from({ length: 5 }).map((_, i) => (
        <SkeletonCard key={i} />
      ))}
    </div>
  );
}
