import React from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  accent?: 'neutral' | 'fire' | 'safe' | 'warn' | 'env';
  monoValue?: boolean;
}

const ACCENT_VALUE_CLASS: Record<NonNullable<MetricCardProps['accent']>, string> = {
  neutral: 'text-[#f1f5f9]',
  fire: 'text-[#fb923c]',
  safe: 'text-[#34d399]',
  warn: 'text-[#facc15]',
  env: 'text-[#38bdf8]',
};

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  subtext,
  accent = 'neutral',
  monoValue = true,
}) => {
  const displayStr = String(value);
  const isLongText = !monoValue && displayStr.length > 14;
  return (
    <div className="panel-surface p-4 flex flex-col justify-between gap-2 min-w-0">
      <span className="text-xs font-medium text-[#94a3b8] truncate">{label}</span>
      <div
        title={isLongText ? displayStr : undefined}
        className={`font-semibold leading-tight tracking-tight tabular-nums ${
          isLongText ? 'text-base break-words' : 'text-2xl truncate'
        } ${monoValue ? 'font-mono' : ''} ${ACCENT_VALUE_CLASS[accent]}`}
      >
        {value}
      </div>
      {subtext ? (
        <span className="text-xs text-[#64748b] truncate">{subtext}</span>
      ) : null}
    </div>
  );
};
