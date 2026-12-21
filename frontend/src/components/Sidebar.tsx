import React from 'react';
import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Database,
  Flame,
  LayoutDashboard,
  Radar,
  ShieldAlert,
  Truck,
  X,
} from 'lucide-react';
import { BackendStatusSnapshot, PageId } from '../types';

interface SidebarProps {
  activePage: PageId;
  onSelectPage: (page: PageId) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  backendStatus: BackendStatusSnapshot;
  onOpenBackendSettings: () => void;
}

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: React.FC<{ className?: string }> }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'simulation', label: 'Live Simulation', icon: Flame },
  { id: 'prediction', label: 'Prediction & Risk', icon: Radar },
  { id: 'units', label: 'Firefighting Units', icon: Truck },
  { id: 'performance', label: 'Performance Analysis', icon: BarChart3 },
  { id: 'dataset', label: 'Dataset Explorer', icon: Database },
  { id: 'blackout', label: 'BLACKOUT Command Center', icon: ShieldAlert },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activePage,
  onSelectPage,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  backendStatus,
  onOpenBackendSettings,
}) => {
  const handleSelect = (id: PageId) => {
    onSelectPage(id);
    onCloseMobile();
  };

  const statusTitle =
    backendStatus.mode === 'demo'
      ? 'Status: Demo'
      : backendStatus.connectionState === 'connected'
      ? 'Status: Connected'
      : backendStatus.connectionState === 'connecting'
      ? 'Status: Connecting'
      : 'Status: Disconnected';

  const statusColor =
    backendStatus.mode === 'demo'
      ? 'text-[#fde047]'
      : backendStatus.connectionState === 'connected'
      ? 'text-[#34d399]'
      : backendStatus.connectionState === 'connecting'
      ? 'text-[#38bdf8]'
      : 'text-[#f87171]';

  const statusSub =
    backendStatus.mode === 'demo'
      ? 'OOTY HACKS 2026 · Offline fixtures'
      : `${backendStatus.configuredEndpointCount}/${backendStatus.totalEndpointCount} endpoints configured`;

  const navContent = (isCollapsed: boolean) => (
    <div className="flex flex-col h-full bg-[#0e131d] border-r border-[#232c3d]">
      {/* Brand mark */}
      <div className={`h-14 flex items-center border-b border-[#232c3d] shrink-0 ${isCollapsed ? 'justify-center px-2' : 'justify-between px-4'}`}>
        <button
          type="button"
          onClick={() => handleSelect('overview')}
          className="flex items-center gap-2.5 text-left min-w-0 focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#38bdf8] rounded-md"
          title="FIRELINE AI"
        >
          <span className="w-7 h-7 rounded-md bg-[#ea580c] flex items-center justify-center shrink-0">
            <Flame className="w-4 h-4 text-white" aria-hidden="true" />
          </span>
          {!isCollapsed && (
            <span className="font-display font-bold text-[15px] tracking-tight text-[#f1f5f9] whitespace-nowrap truncate">
              FIRELINE AI
            </span>
          )}
        </button>

        {/* Close button only shown inside mobile slide-over */}
        <button
          type="button"
          onClick={onCloseMobile}
          className="lg:hidden p-1.5 rounded-md text-[#94a3b8] hover:text-white hover:bg-[#1a2233]"
          aria-label="Close navigation"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Primary navigation */}
      <nav className="flex-1 py-4 px-2.5 space-y-1 overflow-y-auto" aria-label="Main navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleSelect(item.id)}
              title={isCollapsed ? item.label : undefined}
              className={`w-full flex items-center gap-3 rounded-md text-[13px] font-medium transition-colors duration-150 whitespace-nowrap min-h-[40px] ${
                isCollapsed ? 'justify-center px-2' : 'px-3'
              } ${
                active
                  ? 'bg-[#1c2537] text-[#f8fafc] border border-[#323f56]'
                  : 'text-[#94a3b8] hover:text-[#e6ebf5] hover:bg-[#151c2a] border border-transparent'
              }`}
              aria-current={active ? 'page' : undefined}
            >
              <Icon
                className={`w-4 h-4 shrink-0 ${
                  active ? 'text-[#fb923c]' : 'text-[#64748b]'
                }`}
              />
              {!isCollapsed && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}
      </nav>

      {/* Bottom info & collapse toggle */}
      <div className="border-t border-[#232c3d] p-3 shrink-0 space-y-2.5">
        {!isCollapsed && (
          <button
            type="button"
            onClick={onOpenBackendSettings}
            className="w-full text-left px-2.5 py-2 rounded-md bg-[#111622] hover:bg-[#161e2e] border border-[#232c3d] text-[11px] leading-relaxed text-[#94a3b8] transition-colors"
          >
            <div className={`flex items-center gap-1.5 font-medium ${statusColor}`}>
              <Activity className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>{statusTitle}</span>
            </div>
            <p className="mt-1 text-[#64748b]">{statusSub}</p>
          </button>
        )}
        <button
          type="button"
          onClick={onToggleCollapse}
          className={`hidden lg:flex w-full items-center gap-2 px-2.5 py-2 rounded-md text-xs font-medium text-[#94a3b8] hover:text-[#f1f5f9] hover:bg-[#151c2a] transition-colors ${
            isCollapsed ? 'justify-center' : 'justify-between'
          }`}
          aria-label={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {!isCollapsed && <span>Collapse panel</span>}
          {isCollapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop fixed sidebar */}
      <aside
        className={`hidden lg:block shrink-0 transition-[width] duration-200 h-screen sticky top-0 ${
          collapsed ? 'w-[68px]' : 'w-[244px]'
        }`}
      >
        {navContent(collapsed)}
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-[264px] max-w-[82vw] h-full shadow-2xl">
            {navContent(false)}
          </aside>
        </div>
      )}
    </>
  );
};
