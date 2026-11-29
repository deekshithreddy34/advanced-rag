import { create } from 'zustand';
import { persist } from 'zustand/middleware';

interface UI {
  kb: string;
  setKb: (id: string) => void;
  strategy: string;
  setStrategy: (s: string) => void;
  topK: number;
  setTopK: (n: number) => void;
}

export const useUI = create<UI>()(
  persist(
    (set) => ({
      kb: '',
      setKb: (kb) => set({ kb }),
      strategy: 'auto',
      setStrategy: (strategy) => set({ strategy }),
      topK: 5,
      setTopK: (topK) => set({ topK }),
    }),
    { name: 'rag-studio-ui' },
  ),
);
