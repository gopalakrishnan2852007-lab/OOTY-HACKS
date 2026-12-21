import React from 'react';
import { AlertTriangle } from 'lucide-react';

interface DemoNoticeProps {
  title: string;
  message: string;
  tone?: 'amber' | 'blue';
}

export const DemoNotice: React.FC<DemoNoticeProps> = ({ title, message, tone = 'amber' }) => {
  const styles =
    tone === 'amber'
      ? 'bg-[#eab308]/[0.07] border-[#eab308]/25 text-[#fde047]'
      : 'bg-[#38bdf8]/[0.07] border-[#38bdf8]/25 text-[#7dd3fc]';

  return (
    <div className={`flex items-start gap-3 px-4 py-3 rounded-lg border text-xs leading-relaxed ${styles}`}>
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
      <div className="min-w-0">
        <span className="font-semibold text-[#f1f5f9]">{title}</span>
        <span className="mx-1.5 text-[#64748b]" aria-hidden="true">·</span>
        <span className="text-[#cbd5e1]">{message}</span>
      </div>
    </div>
  );
};
