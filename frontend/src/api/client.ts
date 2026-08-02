// API client for communicating with the FastAPI backend.
const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';

export interface SearchResult {
  doc_id: number;
  title: string;
  url: string;
  snippet: string;
  score: number;
}

export interface SearchResponse {
  query: string;
  total_hits: number;
  page: number;
  page_size: number;
  query_time_ms: number;
  _cache_hit: boolean;
  results: SearchResult[];
}

export interface SuggestResponse {
  suggestions: string[];
}

export async function search(
  query: string,
  page = 1,
  pageSize = 10,
): Promise<SearchResponse> {
  const params = new URLSearchParams({
    q: query,
    page: String(page),
    page_size: String(pageSize),
  });
  const resp = await fetch(`${API_URL}/search?${params}`);
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`Search failed (${resp.status}): ${text}`);
  }
  return resp.json();
}

export async function suggest(prefix: string): Promise<SuggestResponse> {
  const params = new URLSearchParams({ q: prefix, limit: '5' });
  const resp = await fetch(`${API_URL}/suggest?${params}`);
  if (!resp.ok) return { suggestions: [] };
  return resp.json();
}
