# Ricci/R2 Experiment Log

Last updated: 2026-06-25

## Key Results

| Experiment | Main idea | Best val acc@1 | Final val acc@1 | Notes |
|---|---|---:|---:|---|
| `r2_extra_no_ricci_384_seed123` | R2/GRPO-style baseline without Ricci shaping | 0.640625 @ step256 | 0.6328125 @ step384 | Strongest current baseline; keep step256 and step384 checkpoints. |
| `r2_frontier_expansion_geo_adv_384_seed123` | Direct additive geometric frontier advantage | 0.421875 @ step320 | 0.3359375 @ step384 | Geometry affected policy, but reward was too permissive and encouraged long/off-manifold movement. |
| `r2_geo_trust_region_384_seed123` | Geometric trust region: reward only effective progress toward success manifold, penalize off-drift/curvature/length | **0.59375 @ step384** | **0.59375 @ step384** | Best Ricci/RFPO variant so far; monotonic recovery through late training. Keep step384 checkpoint for pass@k. |
| `r2_geo_trust_geodesic_budget_384_seed123` | Stronger fixed geodesic budget penalties | 0.4765625 @ step192 | 0.0 @ step384 | Too harsh; collapsed late. Logs are enough, no checkpoint needed. |
| `r2_ricci_bad_off_penalty_384_seed123` | Penalize low-quality off-manifold samples | 0.609375 @ step320 | 0.59375 @ step384 | Competitive but less principled; can keep logs only unless comparing exact ckpt behavior. |
| `r2_ricci_policy_scheduler_384_seed123` | Ricci as exploration scheduler | 0.5234375 final | 0.5234375 | Did not beat baseline. |
| `r2_novelty_ricci_late_guard_384_seed123` | Novelty + late Ricci guard | 0.578125 @ step320 | 0.515625 @ step384 | Some signal, but unstable. |
| `r2_ricci_contrastive_384_seed123` | Contrastive Ricci frontier/off weighting | 0.5625 @ step384 | 0.5625 | Did not beat baseline. |

## Current Interpretation

The latest trust-region result changes the conclusion: Ricci is no longer just a diagnostic. When we use it as a graph-geometric trust region, it produces a real positive training trajectory. The method still trails the no-Ricci baseline on val acc@1, but it closes much of the gap and gives a methodologically meaningful signal.

The failure of the geodesic-budget variant is also informative. Hard fixed path-budget penalties can destroy learning after mid-training. This suggests the next improvement should not be a stronger static penalty; it should be adaptive and state-dependent.

## Checkpoint Retention Plan

Keep:

- `outputs/r2_extra_no_ricci_384_seed123/global_step_256`
- `outputs/r2_extra_no_ricci_384_seed123/global_step_384`
- `outputs/r2_geo_trust_region_384_seed123/global_step_384`

Delete intermediate/failed checkpoints while retaining logs and response logs.

## Next Optimization Ideas

1. Adaptive trust-region schedule.
   Start with weak geometric constraints, then increase off-drift/length/curvature penalties only after task score or success-bank density improves. The geodesic-budget collapse shows fixed strong penalties are risky.

2. Signed task-geometry coupling.
   Use geometry as advantage only when it agrees with task progress: positive task score or improving group-relative quality should unlock stronger positive `A_geo`; otherwise geometry should only block off-manifold drift, not push policy by itself.

3. Frontier curriculum by bank reliability.
   Early success bank is sparse/noisy. Use a reliability score based on success-bank size, core density, and curvature-band stability. Before reliability is high, use Ricci mainly as a diagnostic/trust gate; after reliability rises, allow stronger frontier expansion.

4. Separate exploration generation from policy update.
   Keep high-temperature exploration to discover trajectories, but update only on geometry-valid segments or samples whose step trajectory has positive effective progress. This keeps innovation without rewarding arbitrary long samples.

5. Pass@k evaluation for the trust-region checkpoint.
   The acc@1 does not fully test the exploration hypothesis. The next important comparison is pass@k/avg@k against `r2_extra_no_ricci_384_seed123`, especially at k = 16, 32, 64, 128.
