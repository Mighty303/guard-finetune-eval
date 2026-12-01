import { useEffect, useState } from 'react';
import BenchmarkPage from './pages/BenchmarkPage';
import TestingPage from './pages/TestingPage';

export default function App() {
  const [benchmark, setBenchmark] = useState(location.hash === '#benchmark');
  const [visitedBenchmark, setVisitedBenchmark] = useState(benchmark);

  useEffect(() => {
    function navigate() {
      const next = location.hash === '#benchmark';
      setBenchmark(next);
      if (next) setVisitedBenchmark(true);
    }
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);

  return <>
    <nav className="page-nav" aria-label="Pages">
      <a href="#testing" aria-current={!benchmark ? 'page' : undefined}>Conversation testing</a>
      <a href="#benchmark" aria-current={benchmark ? 'page' : undefined}>Benchmark</a>
    </nav>
    <div hidden={benchmark}><TestingPage /></div>
    {visitedBenchmark && <div hidden={!benchmark}><BenchmarkPage /></div>}
  </>;
}
