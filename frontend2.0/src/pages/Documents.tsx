import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { Database, FileText, Upload, Plus } from 'lucide-react';
import { api } from '../api';
import { useUI } from '../store';
import { Page, ErrorBox, Loading, Empty, Tree } from '../ui';

export function Bases() {
  const qc = useQueryClient();
  const { kb, setKb } = useUI();
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [editing, setEditing] = useState('');
  const bases = useQuery({
    queryKey: ['bases'],
    queryFn: api.bases
  });
  const save = useMutation({
    mutationFn: () => editing ? api.updateBase(editing, name.trim(), description) : api.createBase(name.trim(), description),
    onSuccess: b => {
      setKb(b.id);
      setName('');
      setDescription('');
      setEditing('');
      void qc.invalidateQueries({ queryKey: ['bases'] });
    }
  });
  return <Page title="Knowledge bases" description="Organize documents into isolated searchable collections.">
    <form className="panel form" onSubmit={e => {
      e.preventDefault();
      save.mutate();
    }}>
      <h2>
        {editing ? 'Edit collection' : 'Create collection'}
      </h2>
      <label>Name<input
        required
        maxLength={255}
        value={name}
        onChange={e => setName(e.target.value)}
      /></label>
      <label>Description<textarea value={description} onChange={e => setDescription(e.target.value)} /></label>
      <div className="actions">
        <button disabled={!name.trim() || save.isPending}>
          <Plus size={16} />
          {editing ? 'Save changes' : 'Create knowledge base'}
        </button>
        {editing && <button
          type="button"
          className="secondary"
          onClick={() => {
            setEditing('');
            setName('');
            setDescription('');
          }}
        >Cancel</button>}
      </div>
      <ErrorBox error={save.error} />
    </form>
    {bases.isLoading && <Loading />}
    <div className="cards">
      {bases.data?.map(b => <article className="panel" key={b.id}>
        <Database size={24} />
        <h2>
          {b.name}
        </h2>
        <p>
          {b.description || 'No description'}
        </p>
        <small>
          {b.id}
        </small>
        <div className="actions">
          <button className={kb === b.id ? 'secondary' : ''} onClick={() => setKb(b.id)}>
            {kb === b.id ? 'Selected' : 'Select'}
          </button>
          <button className="secondary" onClick={() => {
            setEditing(b.id);
            setName(b.name);
            setDescription(b.description || '');
          }}>Edit</button>
        </div>
      </article>)}
    </div>
  </Page>;
}

export function Documents() {
  const { kb } = useUI();
  const qc = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [strategy, setStrategy] = useState('recursive');
  const [doc, setDoc] = useState('');
  const [showTree, setShowTree] = useState(false);
  const [fileKey, setFileKey] = useState(0);
  const docs = useQuery({
    queryKey: ['docs', kb],
    queryFn: () => api.docs(kb),
    enabled: !!kb
  });
  const tree = useQuery({
    queryKey: ['tree', kb, doc],
    queryFn: () => api.tree(kb, doc),
    enabled: !!kb && !!doc && showTree,
    retry: false
  });
  const action = useMutation({
    mutationFn: async (a: {
      type: string;
      id?: string;
      force?: boolean;
    }) => {
      if (a.type === 'upload') {
        if (!file)
          throw Error('Select a PDF');
        return api.upload(kb, file);
      }
      if (a.type === 'process')
        return api.process(kb, a.id!, strategy);
      if (a.type === 'delete')
        return api.deleteTree(kb, a.id!);
      return api.buildTree(kb, a.id!, !!a.force);
    },
    onSuccess: (_, a) => {
      if (a.type === 'upload') {
        setFile(null);
        setFileKey(x => x + 1);
      }
      if (a.type === 'tree') {
        setDoc(a.id!);
        setShowTree(true);
      }
      if (a.type === 'delete')
        setShowTree(false);
      void qc.invalidateQueries({ queryKey: ['docs', kb] });
      void qc.invalidateQueries({ queryKey: ['tree', kb] });
    }
  });
  return <Page title="Documents" description="Upload PDFs, build vector indexes and inspect hierarchical PageIndex trees.">
    {!kb ? <Empty>Create or select a knowledge base first.</Empty> : <>
      <div className="panel form">
        <h2>Upload PDF</h2>
        <input
          key={fileKey}
          type="file"
          accept="application/pdf,.pdf"
          onChange={e => setFile(e.target.files?.[0] || null)}
        />
        <button disabled={!file || action.isPending} onClick={() => action.mutate({ type: 'upload' })}><Upload size={16} /> Upload document</button>
        <label>Chunking strategy<select value={strategy} onChange={e => setStrategy(e.target.value)}>
          <option value="recursive">Recursive</option>
          <option value="fixed">Fixed size</option>
        </select></label>
        <ErrorBox error={action.error} />
        {action.isPending && <Loading />}
      </div>
      <ErrorBox error={docs.error} />
      {docs.isLoading && <Loading />}
      <div className="panel table-wrap">
        <table>
          <thead>
            <tr>
              <th>Document</th>
              <th>Status</th>
              <th>Chunks</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {docs.data?.map(d => <tr key={d.id}>
              <td>
                <b>
                  <FileText size={16} />
                  {d.filename}
                </b>
                <small>{(d.file_size / 1024).toFixed(1)} KB · {d.id}</small>
                {d.error_message && <small className="error-text">
                  {d.error_message}
                </small>}
              </td>
              <td>
                <span className={`tag status-${d.status.toLowerCase()}`}>
                  {d.status}
                </span>
              </td>
              <td>
                {d.total_chunks}
              </td>
              <td>
                <div className="actions">
                  <button
                    className="secondary"
                    disabled={action.isPending || ['processing', 'completed'].includes(d.status.toLowerCase())}
                    onClick={() => action.mutate({
                      type: 'process',
                      id: d.id
                    })}
                  >Process</button>
                  <button
                    className="secondary"
                    disabled={action.isPending}
                    onClick={() => action.mutate({
                      type: 'tree',
                      id: d.id
                    })}
                  >Build tree</button>
                  <button className="secondary" onClick={() => {
                    setDoc(d.id);
                    setShowTree(true);
                  }}>View tree</button>
                </div>
              </td>
            </tr>)}
          </tbody>
        </table>
        {docs.data?.length === 0 && <Empty>No documents uploaded.</Empty>}
      </div>
      {showTree && <div className="panel">
        <h2>Document tree</h2>
        <ErrorBox error={tree.error} />
        {tree.isFetching && <Loading />}
        {tree.data && <>
          <div className="actions">
            <span>{tree.data.total_nodes} nodes · depth {tree.data.tree_depth}</span>
            <button
              className="secondary"
              disabled={action.isPending}
              onClick={() => action.mutate({
                type: 'tree',
                id: doc,
                force: true
              })}
            >Rebuild</button>
            <button
              className="secondary"
              disabled={action.isPending}
              onClick={() => {
                if (window.confirm('Delete this tree index?'))
                  action.mutate({
                    type: 'delete',
                    id: doc
                  });
              }}
            >Delete tree</button>
          </div>
          <Tree node={tree.data.tree} />
        </>}
      </div>}
    </>}
  </Page>;
}
