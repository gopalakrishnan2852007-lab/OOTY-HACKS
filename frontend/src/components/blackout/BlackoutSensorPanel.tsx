import React from 'react';
import { BlackoutScenarioCheckpointResponse } from '../../types';

interface BlackoutSensorPanelProps {
  data: BlackoutScenarioCheckpointResponse;
}

export const BlackoutSensorPanel: React.FC<BlackoutSensorPanelProps> = ({ data }) => {
  const { sensor_intelligence: si, provenance_counts: prov } = data;

  return (
    <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-[#f1f5f9]">Sensor Intelligence</h3>
        <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-[#1a2232] text-[#38bdf8]">
          Causal T ≤ {data.checkpoint_step}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs">
        <div className="bg-[#0b1120] border border-[#1f2937] rounded-lg p-2.5">
          <div className="text-[#94a3b8]">Thermal Packets</div>
          <div className="text-base font-mono font-bold text-[#f1f5f9]">
            {si.causal_thermal_packets !== null ? si.causal_thermal_packets : 'Unavailable'}
          </div>
        </div>
        <div className="bg-[#0b1120] border border-[#1f2937] rounded-lg p-2.5">
          <div className="text-[#94a3b8]">Weather Packets</div>
          <div className="text-base font-mono font-bold text-[#f1f5f9]">
            {si.causal_weather_packets !== null ? si.causal_weather_packets : 'Unavailable'}
          </div>
        </div>
        <div className="bg-[#0b1120] border border-[#1f2937] rounded-lg p-2.5">
          <div className="text-[#94a3b8]">Cells Without Direct Thermal Observations</div>
          <div className="text-base font-mono font-bold text-[#facc15]">
            {si.unobserved_cells !== null ? `${si.unobserved_cells} / 4096` : 'Unavailable'}
          </div>
          <div className="text-[10px] text-[#64748b] mt-0.5">
            {si.directly_observed_cells != null
              ? `${si.directly_observed_cells} directly observed · 4096 reconstructed`
              : 'Direct coverage unavailable'}
          </div>
        </div>
        <div className="bg-[#0b1120] border border-[#1f2937] rounded-lg p-2.5">
          <div className="text-[#94a3b8]">Mean Unc (30m)</div>
          <div className="text-base font-mono font-bold text-[#e2e8f0]">
            {si.mean_uncertainty_30m.toFixed(4)}
          </div>
        </div>
        <div className="bg-[#0b1120] border border-[#1f2937] rounded-lg p-2.5">
          <div className="text-[#94a3b8]">Mean Unc (60m)</div>
          <div className="text-base font-mono font-bold text-[#e2e8f0]">
            {si.mean_uncertainty_60m.toFixed(4)}
          </div>
        </div>
        <div className="bg-[#0b1120] border border-[#1f2937] rounded-lg p-2.5">
          <div className="text-[#94a3b8]">Weather Field</div>
          <div className="text-xs font-mono font-semibold text-[#34d399] truncate" title={si.weather_method ?? 'Unavailable'}>
            {si.weather_method ?? 'Unavailable'}
          </div>
        </div>
      </div>

      <div>
        <div className="text-[11px] uppercase tracking-wider text-[#94a3b8] font-semibold mb-1.5">
          Sensor / Reconstruction Provenance
        </div>
        {si.sensor_provenance_counts ? (
          <div className="flex flex-wrap gap-2">
            {Object.entries(si.sensor_provenance_counts).map(([k, v]) => (
              <span
                key={k}
                className="text-xs font-mono px-2.5 py-1 rounded bg-[#1a2232] border border-[#2d3748] text-[#cbd5e1]"
              >
                {k}: <strong className="text-[#f1f5f9]">{v}</strong>
              </span>
            ))}
          </div>
        ) : (
          <div className="text-xs text-[#64748b]">
            Unavailable (original organiser archive not mounted).
          </div>
        )}
      </div>
      {Object.keys(prov).length > 0 && (
        <div className="text-[11px] text-[#64748b] font-mono">
          Forecast model provenance:{' '}
          {Object.entries(prov)
            .map(([k, v]) => `${k}=${v}`)
            .join(', ')}
        </div>
      )}
    </div>
  );
};
