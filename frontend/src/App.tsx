import { useState, useEffect } from 'react';
import { HomePage } from './pages/HomePage';
import { ResultsPage } from './pages/ResultsPage';
import './index.css';

type View = 'home' | 'results';

export default function App() {
  const [view, setView] = useState<View>('home');
  const [query, setQuery] = useState('');

  // Sync to URL search params so the browser back button works
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const q = params.get('q');
    if (q) {
      setQuery(q);
      setView('results');
    }
  }, []);

  const handleSearch = (q: string) => {
    setQuery(q);
    setView('results');
    const url = new URL(window.location.href);
    url.searchParams.set('q', q);
    window.history.pushState({}, '', url.toString());
    document.title = `${q} — Nexus Search`;
  };

  const handleHome = () => {
    setView('home');
    window.history.pushState({}, '', '/');
    document.title = 'Nexus Search — Custom Search Engine';
  };

  // Handle browser back/forward
  useEffect(() => {
    const onPop = () => {
      const params = new URLSearchParams(window.location.search);
      const q = params.get('q');
      if (q) { setQuery(q); setView('results'); }
      else { setView('home'); }
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  if (view === 'results') {
    return <ResultsPage query={query} onSearch={handleSearch} onHome={handleHome} />;
  }

  return <HomePage onSearch={handleSearch} />;
}
