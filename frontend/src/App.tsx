import {NavLink,Route,Routes,Navigate} from 'react-router-dom';
import {useQuery} from '@tanstack/react-query';
import {Layers,Database,Files,MessageSquare,Workflow,ChartNoAxesCombined,Activity,BookOpen} from 'lucide-react';
import {useEffect} from 'react';
import {api} from './api';
import {useUI} from './store';
import {ErrorBox} from './ui';
import {Bases,Documents} from './pages/Documents';
import {Chat,History} from './pages/Chat';
import {Lab} from './pages/Lab';
import {Benchmarks} from './pages/Benchmarks';
import {Performance} from './pages/Performance';
const nav=[['/bases','Knowledge bases',Database],['/documents','Documents',Files],['/chat','Adaptive chat',MessageSquare],['/history','Conversations',BookOpen],['/lab','Retrieval lab',Workflow],['/evaluation','Evaluations',ChartNoAxesCombined],['/performance','Performance',Activity]] as const;
export default function App(){const {kb,setKb}=useUI();const bases=useQuery({queryKey:['bases'],queryFn:api.bases});useEffect(()=>{if(bases.data&&!bases.data.some(b=>b.id===kb))setKb(bases.data[0]?.id||'');},[bases.data,kb,setKb]);return <div className="shell"><aside><div className="brand"><div className="logo"><Layers size={24}/></div><div>RAG Studio<small>Engineering workspace</small></div></div><div className="nav-label">WORKSPACE</div><nav>{nav.map(([path,label,Icon])=><NavLink key={path} to={path}><Icon size={18}/>{label}</NavLink>)}</nav><div className="sidebar-foot"><span className={'dot '+(bases.isSuccess?'online':'')}/>{bases.isSuccess?'Backend connected':'Backend not confirmed'}<small>Local development · no authentication</small></div></aside><div className="workspace"><div className="topbar"><span>Workspace / Advanced RAG</span><select aria-label="Knowledge base" value={kb} onChange={e=>setKb(e.target.value)}><option value="">Select knowledge base</option>{bases.data?.map(b=><option key={b.id} value={b.id}>{b.name}</option>)}</select></div><main><ErrorBox error={bases.error}/><Routes><Route path="/" element={<Navigate to="/bases" replace/>}/><Route path="/bases" element={<Bases/>}/><Route path="/documents" element={<Documents key={kb}/>}/><Route path="/chat" element={<Chat key={kb}/>}/><Route path="/history" element={<History key={kb}/>}/><Route path="/lab" element={<Lab key={kb}/>}/><Route path="/evaluation" element={<Benchmarks key={kb}/>}/><Route path="/performance" element={<Performance/>}/><Route path="*" element={<Navigate to="/bases" replace/>}/></Routes></main></div></div>}
