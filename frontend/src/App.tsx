import { useEffect, useState } from 'react';
import BenchmarkPage from './pages/BenchmarkPage';
import TestingPage from './pages/TestingPage';
import RunpodPage from './pages/RunpodPage';

export default function App() {
  const [page, setPage] = useState(location.hash);
  const [visitedBenchmark, setVisitedBenchmark] = useState(location.hash === '#benchmark');
  const [visitedRunpod, setVisitedRunpod] = useState(location.hash === '#runpod');

  useEffect(() => {
    function navigate() {
      setPage(location.hash);
      if (location.hash === '#benchmark') setVisitedBenchmark(true);
      if (location.hash === '#runpod') setVisitedRunpod(true);
    }
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);

  return <>
    <nav className="page-nav" aria-label="Pages">
      <a href="#testing" aria-current={!['#benchmark', '#runpod'].includes(page) ? 'page' : undefined}>Conversation testing</a>
      <a href="#benchmark" aria-current={page === '#benchmark' ? 'page' : undefined}>Benchmark</a>
      <a href="#runpod" aria-current={page === '#runpod' ? 'page' : undefined}>Runpod</a>
    </nav>
    <div hidden={['#benchmark', '#runpod'].includes(page)}><TestingPage /></div>
    {visitedBenchmark && <div hidden={page !== '#benchmark'}><BenchmarkPage /></div>}
    {visitedRunpod && <div hidden={page !== '#runpod'}><RunpodPage /></div>}
  </>;
}
