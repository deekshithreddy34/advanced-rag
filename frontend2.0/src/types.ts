export interface KnowledgeBase {
  id: string;
  name: string;
  description: string | null;
  created_at: string;
  user_id: string;
}

export interface DocumentRecord {
  id: string;
  filename: string;
  status: string;
  file_size: number;
  total_chunks: number;
  error_message: string | null;
  created_at: string;
}

export interface Source {
  source_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  content: string;
  cited?: boolean;
  score?: number;
  chunk_id?: string;
  node_ids?: string[];
  metadata?: Record<string, unknown>;
}

export interface TreeNode {
  node_id: string;
  title: string;
  summary: string;
  start_index: number;
  end_index: number;
  nodes: TreeNode[];
}

export interface DocumentIndex {
  id: string;
  tree: TreeNode;
  total_nodes: number;
  tree_depth: number;
}

export interface Answer {
  question: string;
  answer: string;
  model?: string | null;
  strategy?: string;
  actual_strategy?: string;
  selected_strategy?: string;
  executed_strategy?: string;
  insufficient_evidence: boolean;
  citation_ids_valid: boolean;
  sources?: Source[];
  retrieval?: {
    sources?: Source[];
    [key: string]: unknown;
  };
  diagnostics?: Record<string, unknown>;
  routing?: Record<string, unknown>;
  attempts?: unknown[];
  usage?: Record<string, number>;
  metrics?: Record<string, number>;
  total_latency_ms?: number;
  fallback_used?: boolean;
}

export interface RetrievalResult {
  chunk_id: string;
  filename: string;
  page_number: number | null;
  content: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface RetrievalResponse {
  strategy: string;
  latency_ms: number;
  results: RetrievalResult[];
}

export interface Dataset {
  id: string;
  name: string;
  dataset: {
    questions: unknown[];
    description?: string;
  };
}

export interface Metric {
  mean: number;
  sample_count: number;
}

export interface StrategySummary {
  strategy: string;
  successful_questions: number;
  failed_questions: number;
  retrieval_metrics: Record<string, Metric>;
  answer_metrics: Record<string, Metric>;
  average_latency_ms: number | null;
  tracked_total_tokens: number;
}

export interface Run {
  id: string;
  dataset_id: string;
  status: string;
  created_at: string;
  summary: {
    strategies?: StrategySummary[];
    common_successful_question_ids?: string[];
  };
  error_message?: string;
}

export interface BenchmarkResult {
  id: string;
  question: string;
  strategy: string;
  status: string;
  answer: string | null;
  retrieval_metrics: Record<string, unknown>;
  answer_metrics: Record<string, unknown>;
  evidence: Source[];
  diagnostics: Record<string, unknown>;
  error_message?: string;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
}

export interface Message {
  id: string;
  role: string;
  content: string;
  sources?: Source[];
  retrieval_metadata?: Record<string, unknown>;
}
