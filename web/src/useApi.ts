import { useEffect, useRef, useState } from "react";

// Runs `fetcher` whenever `key` changes (after `delay` ms of quiet), cancelling
// the request still in flight.  Pass key = null to stay idle.
export function useApi<T>(key: string | null, fetcher: (s: AbortSignal) => Promise<T>, delay = 250) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  useEffect(() => {
    if (key === null) return;
    const ctrl = new AbortController();
    const t = window.setTimeout(() => {
      setLoading(true);
      setError(null);
      fetcherRef
        .current(ctrl.signal)
        .then((d) => setData(d))
        .catch((e: unknown) => {
          if ((e as Error).name !== "AbortError") setError((e as Error).message);
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setLoading(false);
        });
    }, delay);
    return () => {
      window.clearTimeout(t);
      ctrl.abort();
    };
  }, [key, delay]);

  return { data, error, loading };
}
