import React, { useEffect, useRef, useState } from 'react';
import { Bell, CheckCheck, CloudSun, Menu, Server } from 'lucide-react';
import {
  AmbientConditions,
  BackendStatusSnapshot,
  NotificationItem,
  PageId,
  SimulationStatus,
} from '../types';

interface HeaderProps {
  activePage: PageId;
  simStatus: SimulationStatus;
  timeLabel: string;
  seedLabel?: string | number | null;
  ambient: AmbientConditions | null;
  backendStatus: BackendStatusSnapshot;
  notifications: NotificationItem[];
  onMarkAllRead: () => void;
  onOpenMobileNav: () => void;
  onOpenBackendSettings: () => void;
}

const PAGE_TITLES: Record<PageId, string> = {
  overview: 'Overview',
  simulation: 'Live Simulation',
  prediction: 'Prediction & Risk',
  units: 'Firefighting Units',
  performance: 'Performance Analysis',
  dataset: 'Dataset Explorer',
  blackout: 'BLACKOUT Command Center',
};

const STATUS_META: Record<SimulationStatus, { label: string; colorClass: string }> = {
  idle: { label: 'Ready', colorClass: 'text-[#94a3b8]' },
  running: { label: 'Running', colorClass: 'text-[#fb923c]' },
  paused: { label: 'Paused', colorClass: 'text-[#facc15]' },
  completed: { label: 'Completed', colorClass: 'text-[#34d399]' },
};

function getConnectionDisplay(status: BackendStatusSnapshot): {
  label: string;
  colorClass: string;
  borderClass: string;
} {
  if (status.mode === 'demo') {
    return {
      label: 'Demo',
      colorClass: 'text-[#fde047]',
      borderClass: 'border-[#eab308]/35 bg-[#eab308]/10',
    };
  }
  switch (status.connectionState) {
    case 'connected':
      return {
        label: 'Connected',
        colorClass: 'text-[#34d399]',
        borderClass: 'border-[#10b981]/35 bg-[#10b981]/10',
      };
    case 'connecting':
      return {
        label: 'Connecting...',
        colorClass: 'text-[#38bdf8]',
        borderClass: 'border-[#38bdf8]/35 bg-[#38bdf8]/10',
      };
    default:
      return {
        label: 'Disconnected',
        colorClass: 'text-[#f87171]',
        borderClass: 'border-[#dc2626]/35 bg-[#dc2626]/10',
      };
  }
}

export const Header: React.FC<HeaderProps> = ({
  activePage,
  simStatus,
  timeLabel,
  seedLabel,
  ambient,
  backendStatus,
  notifications,
  onMarkAllRead,
  onOpenMobileNav,
  onOpenBackendSettings,
}) => {
  const [notifOpen, setNotifOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement>(null);
  const unreadCount = notifications.filter((n) => !n.read).length;

  useEffect(() => {
    function handleOutside(e: MouseEvent) {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
      }
    }
    if (notifOpen) {
      document.addEventListener('mousedown', handleOutside);
    }
    return () => document.removeEventListener('mousedown', handleOutside);
  }, [notifOpen]);

  const statusInfo = STATUS_META[simStatus];
  const conn = getConnectionDisplay(backendStatus);

  return (
    <header className="h-14 sticky top-0 z-30 bg-[#0e131d]/95 backdrop-blur-sm border-b border-[#232c3d] px-4 lg:px-6 flex items-center justify-between gap-3">
      {/* Left: Mobile toggle + breadcrumb */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileNav}
          className="lg:hidden p-2 -ml-1 rounded-md text-[#94a3b8] hover:text-white hover:bg-[#1a2233] min-h-[40px] min-w-[40px] flex items-center justify-center"
          aria-label="Open navigation menu"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2 text-sm min-w-0">
          <span className="font-display font-semibold text-[#f1f5f9] whitespace-nowrap shrink-0 hidden sm:inline">
            FIRELINE AI
          </span>
          <span className="text-[#475569] hidden sm:inline" aria-hidden="true">/</span>
          <h1 className="font-display font-semibold text-[#cbd5e1] truncate text-[15px]">
            {PAGE_TITLES[activePage]}
          </h1>
        </div>
      </div>

      {/* Right: Backend status toggle + sim telemetry + ambient readout + notifications */}
      <div className="flex items-center gap-2.5 lg:gap-4 shrink-0">
        <div className="hidden md:flex items-center gap-3 text-xs tabular-nums">
          <span className="text-[#94a3b8] whitespace-nowrap">
            Status: <span className={`font-semibold ${statusInfo.colorClass}`}>{statusInfo.label}</span>
          </span>
          <span className="text-[#334155]" aria-hidden="true">|</span>
          <span className="text-[#94a3b8] whitespace-nowrap">
            Time: <span className="font-mono font-medium text-[#f1f5f9]">{timeLabel}</span>
          </span>
          {seedLabel !== undefined && seedLabel !== null && (
            <>
              <span className="hidden 2xl:inline text-[#334155]" aria-hidden="true">|</span>
              <span className="hidden 2xl:inline text-[#94a3b8] whitespace-nowrap">
                Seed: <span className="font-mono font-medium text-[#cbd5e1]">{seedLabel}</span>
              </span>
            </>
          )}
        </div>

        {ambient && (
          <div className="hidden xl:flex items-center gap-2 text-xs text-[#94a3b8] whitespace-nowrap tabular-nums">
            <CloudSun className="w-4 h-4 text-[#38bdf8] shrink-0" aria-hidden="true" />
            <span className="font-mono text-[#e2e8f0]">{ambient.temperatureC.toFixed(1)}°C</span>
            <span className="text-[#475569]" aria-hidden="true">·</span>
            <span className="font-mono text-[#e2e8f0]">{ambient.humidityPct}% RH</span>
            <span className="text-[#475569]" aria-hidden="true">·</span>
            <span className="font-mono text-[#e2e8f0]">
              {ambient.windSpeedKmh} km/h {ambient.windDirectionLabel}
            </span>
          </div>
        )}

        {/* Visible Backend Connection Status Button */}
        <button
          type="button"
          onClick={onOpenBackendSettings}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border text-xs font-medium whitespace-nowrap transition-colors hover:brightness-110 min-h-[36px] ${conn.borderClass} ${conn.colorClass}`}
          title="Configure Demo / Live backend connection"
        >
          <Server className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span className="hidden sm:inline">{conn.label}</span>
          <span className="sm:hidden">{backendStatus.mode === 'demo' ? 'Demo' : 'Live'}</span>
        </button>

        {/* Notifications popover */}
        <div className="relative" ref={popoverRef}>
          <button
            type="button"
            onClick={() => setNotifOpen((prev) => !prev)}
            className="relative p-2 rounded-md text-[#cbd5e1] hover:text-white hover:bg-[#1a2233] transition-colors min-h-[36px] min-w-[36px] flex items-center justify-center border border-[#232c3d] bg-[#111622]"
            aria-label={`Notifications (${unreadCount} unread)`}
            aria-expanded={notifOpen}
          >
            <Bell className="w-4 h-4" />
            {unreadCount > 0 && (
              <span className="absolute -top-1 -right-1 min-w-[16px] h-[16px] px-1 rounded-full bg-[#ea580c] text-white text-[10px] font-mono font-semibold flex items-center justify-center">
                {unreadCount}
              </span>
            )}
          </button>

          {notifOpen && (
            <div className="absolute right-0 mt-2 w-[320px] sm:w-[360px] bg-[#111622] border border-[#323f56] rounded-lg shadow-2xl overflow-hidden z-50">
              <div className="flex items-center justify-between px-4 py-3 border-b border-[#232c3d]">
                <span className="text-xs font-semibold text-[#f1f5f9]">
                  Alerts &amp; Events ({unreadCount} unread)
                </span>
                <button
                  type="button"
                  onClick={onMarkAllRead}
                  disabled={unreadCount === 0}
                  className="flex items-center gap-1 text-xs text-[#38bdf8] hover:text-[#7dd3fc] disabled:text-[#475569] disabled:cursor-not-allowed whitespace-nowrap"
                >
                  <CheckCheck className="w-3.5 h-3.5" />
                  Mark read
                </button>
              </div>
              <div className="max-h-[300px] overflow-y-auto divide-y divide-[#1e2636]">
                {notifications.length === 0 ? (
                  <p className="px-4 py-6 text-xs text-[#64748b] text-center">No simulation alerts yet.</p>
                ) : (
                  notifications.map((n) => (
                    <div
                      key={n.id}
                      className={`px-4 py-3 text-xs ${n.read ? 'opacity-70' : 'bg-[#161e2e]'}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-[#e6ebf5] truncate">{n.title}</span>
                        <span className="font-mono text-[11px] text-[#64748b] shrink-0">{n.timeLabel}</span>
                      </div>
                      <p className="mt-1 text-[#94a3b8] leading-relaxed">{n.detail}</p>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
