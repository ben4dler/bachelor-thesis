/**
 * BunDLe-Net Fast JavaScript Plotting Library (Canvas 2D + WebGL, zero dependencies).
 *
 * Public ES Module entry point mirroring all plotting functions from `plot.py`.
 */

export {
  SEABORN_DEEP,
  SEABORN_PASTEL,
  categoryColors,
  buildCategoryLUT,
  getRdBuReversedLUT,
  getViridisLUT,
  normalizeTensor,
  concatenateEpochs,
  quickselectInPlace,
  quantileInPlace,
  absPercentile,
  decimateSeriesMinMax,
} from './core.js';

export { plotLoss } from './plot_loss.js';

export {
  plottingNeuronalBehavioural,
  plotLatentTimeseries,
} from './plot_heatmaps.js';

export {
  buildTrajectoryBuffers,
  computeMeanTrajectories,
  plotPs_,
  plotPhaseSpace,
  plotMeanTrajectories,
  rotatingPlot,
} from './plot_phase_space.js';

export {
  selectRecurrencePoints,
  computeUpperSquaredDistances,
  thresholdRecurrence,
  computeRecurrence,
  plotRecurrence,
} from './plot_recurrence.js';
