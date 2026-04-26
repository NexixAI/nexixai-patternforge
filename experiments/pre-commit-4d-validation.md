# Pre-Commitment: 4D+ Modeler Validation

Written before seeing results.
Date: 2026-04-17

## Hypothesis

The geometric modeler's scoring function (execution-memory alignment +
neighbor locality + secondary alignment) generalizes to 4D. The modeler's
predicted ranking of orderings matches measured performance.

## What confirms

- Modeler's top pick is the fastest measured ordering
- Modeler's bottom pick is the slowest measured ordering
- Measured latency is monotonic with predicted rank across 5 sampled orderings
- The effect size is comparable to 3D (1.5-1.7x best vs worst)

## What weakens but does not kill

- Top and bottom match but middle orderings are out of order
- Effect size is smaller than 3D (e.g., <1.2x best vs worst)
- Scoring function gets the extremes right but mid-rank is noise

If this happens: scoring function needs refinement for higher
dimensions but the core insight (execution-memory alignment) holds.

## What falsifies

- Modeler's top pick is NOT the fastest (some other ordering wins)
- No correlation between predicted rank and measured performance
- All orderings perform the same (layout doesn't matter in 4D)

If this happens: the scoring function doesn't generalize. Investigate
why. The 3D result may have been specific to 3D geometry rather than
a general principle.
