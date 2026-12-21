# Assets

This directory holds shared, non-code media assets for **FIRELINE AI (OOTY HACKS 2026)**.

## Intended Contents

- Branding materials (logos, icons, color references)
- Wireframes and UI mockups
- Architecture and flow diagrams exported for pitch decks
- Demo recordings and presentation visuals

## Existing Verified Visual Evidence

Live application verification screenshots (`12` PNG files captured in Google Chrome `159.0.8154.108` at `1440 × 900`) and raw verification telemetry are stored in [../reports/screenshots/](../reports/screenshots/):

- `01_connection_settings_live.png` — Live Mode Connection Settings & `/health` status
- `02_overview_live_idle.png` — Live Overview (connected, zero mock data)
- `03_live_simulation_completed.png` — `predictive_interception_v2_3` completed run & WS match verification
- `04_live_simulation_conventional.png` — `conventional_nearest` completed run & unit trails
- `05_firefighting_units_live.png` — Real unit positions, capacities, suppressed counts, movement history
- `06_prediction_risk_live.png` — Physics-only frontier labeling (`p_ml = null`)
- `07_performance_analysis_live.png` — 3-strategy comparison chart (`0 ha`, `1 ha`, `95 ha` at `T+03:00`)
- `08_dataset_explorer_env.png` — Dynamic `/analyze` on `synthetic/environment.csv` (`15` cols)
- `08b_dataset_explorer_training.png` — Dynamic `/analyze` on `synthetic/fire_training.csv` (`28` cols)
- `09_simulation_error_banner.png` — Non-burnable `[0, 21]` error handling (`SIMULATION_INPUT_ERROR`)
- `10_backend_disconnected.png` — Unreachable backend state (`LIVE MODE · MOCK DATA DISABLED`)
- `11_demo_mode_overview.png` — Offline Demo Mode operating independently
- `verification_telemetry.json` — Portable-path verification metadata & console/network audit

## Organization & Attribution Notes

- Use lowercase, hyphen-separated filenames for any new media added here.
- All current screenshots and diagrams are original project outputs created during OOTY HACKS 2026; no external third-party stock media is used.
