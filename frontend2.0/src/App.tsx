import { NavLink, Route, Routes, Navigate, useLocation } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  ArrowUpRight,
  BookOpen,
  ChartNoAxesCombined,
  Database,
  Files,
  Layers,
  LayoutDashboard,
  MessageSquare,
  Moon,
  Sun,
  Workflow,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { api } from './api';
import { useUI } from './store';
import { ErrorBox } from './ui';
import { Bases, Documents } from './pages/Documents';
import { Chat, History } from './pages/Chat';
import { Lab } from './pages/Lab';
import { Benchmarks } from './pages/Benchmarks';
import { Performance } from './pages/Performance';
import { Overview } from './pages/Overview';

const groups = [
  {
    label: 'Workspace',
    items: [
      {
        path: '/overview',
        label: 'Overview',
        icon: LayoutDashboard,
        tone: 'violet',
      },
      {
        path: '/bases',
        label: 'Knowledge bases',
        icon: Database,
        tone: 'teal',
      },
      {
        path: '/documents',
        label: 'Documents',
        icon: Files,
        tone: 'amber',
      },
      {
        path: '/chat',
        label: 'Adaptive chat',
        icon: MessageSquare,
        tone: 'violet',
      },
      {
        path: '/history',
        label: 'Conversations',
        icon: BookOpen,
        tone: 'blue',
      },
    ],
  },
  {
    label: 'Engineering',
    items: [
      {
        path: '/lab',
        label: 'Retrieval lab',
        icon: Workflow,
        tone: 'teal',
      },
      {
        path: '/evaluation',
        label: 'Evaluations',
        icon: ChartNoAxesCombined,
        tone: 'rose',
      },
      {
        path: '/performance',
        label: 'Performance',
        icon: Activity,
        tone: 'amber',
      },
    ],
  },
];

export default function App() {
  const { kb, setKb } = useUI();
  const location = useLocation();
  const bases = useQuery({
    queryKey: ['bases'],
    queryFn: api.bases,
  });
  const [theme, setTheme] = useState(() =>
    localStorage.getItem('rag-theme') === 'dark' ? 'dark' : 'light',
  );

  useEffect(() => {
    if (bases.data && !bases.data.some((base) => base.id === kb)) {
      setKb(bases.data[0]?.id || '');
    }
  }, [bases.data, kb, setKb]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('rag-theme', theme);
  }, [theme]);

  const currentPage =
    groups.flatMap((group) => group.items).find((item) => item.path === location.pathname)?.label ||
    'Overview';
  const ThemeIcon = theme === 'dark' ? Sun : Moon;

  return (
    <div className="shell">
      <aside className="sidebar">
        <NavLink to="/overview" className="brand">
          <div className="logo">
            <Layers size={23} strokeWidth={2.4} />
          </div>
          <div>
            RAG Studio<small>Research & engineering</small>
          </div>
        </NavLink>
        <nav aria-label="Main navigation">
          {groups.map((group) => (
            <div className="nav-group" key={group.label}>
              <div className="nav-label">{group.label}</div>
              {group.items.map(({ path, label, icon: Icon, tone }) => (
                <NavLink key={path} to={path}>
                  <Icon className={`nav-icon tone-${tone}`} size={18} />
                  <span>{label}</span>
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="connection">
            <span className={`dot ${bases.isSuccess ? 'online' : ''}`} />
            {bases.isSuccess ? 'Backend connected' : 'Backend not confirmed'}
          </div>
          <small>Local workspace · development</small>
          <a
            className="docs-link"
            href={new URL('/docs', import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').href}
            target="_blank"
            rel="noreferrer"
          >
            API reference <ArrowUpRight size={14} />
          </a>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span> <strong>{currentPage}</strong>
          </div>
          <div className="topbar-actions">
            <select
              aria-label="Knowledge base"
              value={kb}
              onChange={(event) => setKb(event.target.value)}
            >
              <option value="">Select knowledge base</option>
              {bases.data?.map((base) => (
                <option key={base.id} value={base.id}>
                  {base.name}
                </option>
              ))}
            </select>
            <button
              className="icon-button secondary"
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            >
              <ThemeIcon size={18} />
            </button>
          </div>
        </header>
        <main>
          <ErrorBox error={bases.error} />
          <Routes>
            <Route path="/" element={<Navigate to="/overview" replace />} />
            <Route path="/overview" element={<Overview />} />
            <Route path="/bases" element={<Bases />} />
            <Route path="/documents" element={<Documents key={kb} />} />
            <Route path="/chat" element={<Chat key={kb} />} />
            <Route path="/history" element={<History key={kb} />} />
            <Route path="/lab" element={<Lab key={kb} />} />
            <Route path="/evaluation" element={<Benchmarks key={kb} />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="*" element={<Navigate to="/overview" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}
