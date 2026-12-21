import { PerformanceStrategyPoint, StrategySummary } from '../types';

/**
 * Demonstration comparison series ONLY.
 * Real benchmark results must come from the Python simulation backend once evaluated.
 */
export const DEMO_PERFORMANCE_SERIES: PerformanceStrategyPoint[] = [
  { step: 0, timeLabel: 'T+00:00', uncontrolledBurnedHa: 8, conventionalBurnedHa: 8, firelineBurnedHa: 8, uncontrolledActiveCells: 14, conventionalActiveCells: 14, firelineActiveCells: 14 },
  { step: 2, timeLabel: 'T+00:20', uncontrolledBurnedHa: 24, conventionalBurnedHa: 22, firelineBurnedHa: 20, uncontrolledActiveCells: 31, conventionalActiveCells: 27, firelineActiveCells: 23 },
  { step: 4, timeLabel: 'T+00:40', uncontrolledBurnedHa: 51, conventionalBurnedHa: 43, firelineBurnedHa: 35, uncontrolledActiveCells: 52, conventionalActiveCells: 40, firelineActiveCells: 29 },
  { step: 6, timeLabel: 'T+01:00', uncontrolledBurnedHa: 88, conventionalBurnedHa: 69, firelineBurnedHa: 50, uncontrolledActiveCells: 74, conventionalActiveCells: 49, firelineActiveCells: 31 },
  { step: 8, timeLabel: 'T+01:20', uncontrolledBurnedHa: 134, conventionalBurnedHa: 96, firelineBurnedHa: 63, uncontrolledActiveCells: 96, conventionalActiveCells: 55, firelineActiveCells: 26 },
  { step: 10, timeLabel: 'T+01:40', uncontrolledBurnedHa: 186, conventionalBurnedHa: 122, firelineBurnedHa: 74, uncontrolledActiveCells: 112, conventionalActiveCells: 51, firelineActiveCells: 20 },
  { step: 12, timeLabel: 'T+02:00', uncontrolledBurnedHa: 245, conventionalBurnedHa: 145, firelineBurnedHa: 82, uncontrolledActiveCells: 126, conventionalActiveCells: 44, firelineActiveCells: 14 },
  { step: 14, timeLabel: 'T+02:20', uncontrolledBurnedHa: 310, conventionalBurnedHa: 165, firelineBurnedHa: 88, uncontrolledActiveCells: 134, conventionalActiveCells: 36, firelineActiveCells: 9 },
  { step: 16, timeLabel: 'T+02:40', uncontrolledBurnedHa: 378, conventionalBurnedHa: 182, firelineBurnedHa: 92, uncontrolledActiveCells: 138, conventionalActiveCells: 28, firelineActiveCells: 5 },
  { step: 18, timeLabel: 'T+03:00', uncontrolledBurnedHa: 442, conventionalBurnedHa: 196, firelineBurnedHa: 95, uncontrolledActiveCells: 132, conventionalActiveCells: 21, firelineActiveCells: 2 },
  { step: 20, timeLabel: 'T+03:20', uncontrolledBurnedHa: 504, conventionalBurnedHa: 207, firelineBurnedHa: 96, uncontrolledActiveCells: 124, conventionalActiveCells: 14, firelineActiveCells: 0 },
  { step: 22, timeLabel: 'T+03:40', uncontrolledBurnedHa: 559, conventionalBurnedHa: 214, firelineBurnedHa: 96, uncontrolledActiveCells: 112, conventionalActiveCells: 9, firelineActiveCells: 0 },
  { step: 24, timeLabel: 'T+04:00', uncontrolledBurnedHa: 612, conventionalBurnedHa: 220, firelineBurnedHa: 96, uncontrolledActiveCells: 98, conventionalActiveCells: 6, firelineActiveCells: 0 },
];

export const DEMO_STRATEGY_SUMMARIES: StrategySummary[] = [
  {
    id: 'uncontrolled',
    name: 'No intervention',
    shortLabel: 'No intervention',
    burnedAreaHa: 612,
    burnedFractionPct: 14.9,
    activeBurningFinalCells: 98,
    containedCells: 0,
    containmentTimeMin: null,
    containmentRatePct: 0,
    resourceConsumptionKL: 0,
    unitTravelDistanceKm: 0,
    meanResponseTimeMin: null,
    suppressionEvents: 0,
    description: 'Demo placeholder for fire progression with zero firefighting intervention.',
  },
  {
    id: 'conventional',
    name: 'Conventional nearest-fire',
    shortLabel: 'Nearest-fire',
    burnedAreaHa: 220,
    burnedFractionPct: 5.4,
    activeBurningFinalCells: 6,
    containedCells: 72,
    containmentTimeMin: 240,
    containmentRatePct: 92.3,
    resourceConsumptionKL: 54.0,
    unitTravelDistanceKm: 28.6,
    meanResponseTimeMin: 28,
    suppressionEvents: 38,
    description: 'Demo placeholder for reactive dispatch to the closest burning cell.',
  },
  {
    id: 'fireline',
    name: 'Predictive interception',
    shortLabel: 'Predictive intercept',
    burnedAreaHa: 96,
    burnedFractionPct: 2.3,
    activeBurningFinalCells: 0,
    containedCells: 84,
    containmentTimeMin: 200,
    containmentRatePct: 100.0,
    resourceConsumptionKL: 41.5,
    unitTravelDistanceKm: 23.4,
    meanResponseTimeMin: 19,
    suppressionEvents: 31,
    description: 'Demo placeholder curve only — NOT a measured or trained ML benchmark result.',
  },
];
