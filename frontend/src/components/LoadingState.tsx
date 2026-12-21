import React from 'react';
import { Loader2 } from 'lucide-react';

interface LoadingStateProps {
  title: string;
  detail?: string;
}

export const LoadingState: React.FC<LoadingStateProps> = ({
  title,
  detail = 'Requesting data from the configured backend provider...',
}) => {
  return (
    <div
      role="status"
      aria-live="polite"
      className="panel-surface p-10 max-w-2xl mx-auto my-6 flex flex-col items-center justify-center text-center gap-3"
    >
      <Loader2 className="w-6 h-6 text-[#38bdf8] animate-spin" aria-hidden="true" />
      <h2 className="text-sm font-semibold text-[#f1f5f9]">{title}</h2>
      <p className="text-xs text-[#94a3b8] max-w-md">{detail}</p>
    </div>
  );
};
