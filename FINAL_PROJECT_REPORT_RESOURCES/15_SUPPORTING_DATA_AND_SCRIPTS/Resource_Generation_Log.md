# Resource Generation Log

This script reads original project data, source and saved artifacts. It never calls fit, fit_resample, training entry points or tuning workflows. Metrics are recalculated from saved score arrays and original thresholds. The only preprocessing visualization calls the saved clipping transform. Existing Git differences are preserved. Additional application captures and inference tests are logged separately. All plots use a white background, editable SVG text and 300-DPI PNG exports.
