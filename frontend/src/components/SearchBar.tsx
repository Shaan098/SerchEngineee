import React, { useState, useRef, useEffect, useCallback } from 'react';
import { suggest } from '../api/client';

interface SearchBarProps {
  initialValue?: string;
  onSearch: (query: string) => void;
  autoFocus?: boolean;
  compact?: boolean;
}

export function SearchBar({ initialValue = '', onSearch, autoFocus, compact }: SearchBarProps) {
  const [value, setValue] = useState(initialValue);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [showSuggestions, setShowSuggestions] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const inputRef = useRef<HTMLInputElement>(null);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    setValue(initialValue);
  }, [initialValue]);

  useEffect(() => {
    if (autoFocus) inputRef.current?.focus();
  }, [autoFocus]);

  const fetchSuggestions = useCallback(async (q: string) => {
    if (q.trim().length < 2) {
      setSuggestions([]);
      return;
    }
    try {
      const lastWord = q.trim().split(/\s+/).pop() ?? '';
      if (lastWord.length < 2) { setSuggestions([]); return; }
      const resp = await suggest(lastWord);
      setSuggestions(resp.suggestions.slice(0, 5));
    } catch {
      setSuggestions([]);
    }
  }, []);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const v = e.target.value;
    setValue(v);
    setActiveIndex(-1);
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => fetchSuggestions(v), 200);
    setShowSuggestions(true);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIndex(i => Math.min(i + 1, suggestions.length - 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIndex(i => Math.max(i - 1, -1));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (activeIndex >= 0 && suggestions[activeIndex]) {
        selectSuggestion(suggestions[activeIndex]);
      } else {
        submitSearch(value);
      }
    } else if (e.key === 'Escape') {
      setShowSuggestions(false);
      setActiveIndex(-1);
    }
  };

  const selectSuggestion = (sug: string) => {
    const words = value.trim().split(/\s+/);
    words[words.length - 1] = sug;
    const newVal = words.join(' ');
    setValue(newVal);
    setSuggestions([]);
    setShowSuggestions(false);
    inputRef.current?.focus();
  };

  const submitSearch = (q: string) => {
    if (!q.trim()) return;
    setSuggestions([]);
    setShowSuggestions(false);
    onSearch(q.trim());
  };

  return (
    <div className="search-bar-wrapper">
      <div className="search-bar" role="search">
        {/* Search icon */}
        <svg className="search-bar__icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
        </svg>

        <input
          id="search-input"
          ref={inputRef}
          className="search-bar__input"
          type="search"
          value={value}
          placeholder={compact ? 'Search…' : 'Search Wikipedia — try "machine learning" or "quantum"…'}
          autoComplete="off"
          spellCheck={false}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          onBlur={() => setTimeout(() => setShowSuggestions(false), 150)}
          onFocus={() => value.trim().length > 1 && setShowSuggestions(true)}
          aria-label="Search query"
          aria-autocomplete="list"
          aria-haspopup="listbox"
        />

        {value && (
          <button
            className="search-bar__clear"
            onClick={() => { setValue(''); setSuggestions([]); inputRef.current?.focus(); }}
            aria-label="Clear search"
            title="Clear"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
              <path d="M18 6 6 18M6 6l12 12"/>
            </svg>
          </button>
        )}

        <button
          className="search-bar__btn"
          onClick={() => submitSearch(value)}
          aria-label="Search"
          id="search-submit-btn"
        >
          <span>Search</span>
        </button>
      </div>

      {/* Suggestions dropdown */}
      {showSuggestions && suggestions.length > 0 && (
        <ul className="suggestions" role="listbox" aria-label="Search suggestions">
          {suggestions.map((s, i) => (
            <li
              key={s}
              className={`suggestion-item${activeIndex === i ? ' suggestion-item--active' : ''}`}
              role="option"
              aria-selected={activeIndex === i}
              onMouseDown={() => selectSuggestion(s)}
            >
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <path d="M5 12h14M12 5l7 7-7 7"/>
              </svg>
              {s}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
