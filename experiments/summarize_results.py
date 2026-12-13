"""Regenerate the measured Markdown report exclusively from saved artifacts."""
import argparse
import json
from pathlib import Path
import pandas as pd


def mean_sd(values, scale=1., digits=3):
    values = values.dropna() * scale
    if len(values) > 1:
        return f'{values.mean():.{digits}f} ± {values.std():.{digits}f}'
    return f'{values.iloc[0]:.{digits}f}' if len(values) else '—'


def summarize(root: Path):
    report = json.loads((root / 'default' / 'report.json').read_text())
    m, hw, c = report['metrics'], report['hardware'], report['config']
    manifest_path = root / 'suite_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    seed_text = ', '.join(map(str, manifest.get('seeds', []))) or 'see raw trials'
    lines = ['# Measured results', '',
        'This report is generated from completed training artifacts. No values are fabricated.', '',
        '## Longer inverse demonstration', '',
        f"CPU: **{hw['cpu']}**, {hw['logical_cores']} logical cores; {hw['platform']}; "
        f"Python {hw['python']}; PyTorch {hw['torch']}; {c['precision']}; {c['threads']} training thread(s).", '',
        f"Configuration: true α={c['true_alpha']}, initial α={c['initial_alpha']}, "
        f"{c['observations']} observations, σ={c['noise']}, {c['collocation']} collocation, "
        f"{c['boundary']} boundary and {c['initial']} initial points; seed {c['seed']}; "
        f"{c['adam_iterations']} Adam and at most {c['lbfgs_iterations']} L-BFGS iterations.", '',
        '| Method | Field relative L2 (%) | Estimated α | Relative α error (%) | Runtime (s) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for title, values, timing in [('Inverse PINN', m, 'training_seconds'),
                                 ('Analytical least squares', report['least_squares'], 'estimation_seconds'),
                                 ('Finite differences, known α', report['finite_difference'], 'solve_seconds')]:
        alpha = f"{values['alpha']:.6f}" if 'alpha' in values else 'known'
        error = f"{values['alpha_relative_error']*100:.4f}" if 'alpha_relative_error' in values else '—'
        lines.append(f"| {title} | {values['relative_l2']*100:.5f} | {alpha} | {error} | {values[timing]:.5f} |")
    lines += ['', f"PINN RMSE={m['rmse']:.7f}; maximum absolute error={m['max_absolute_error']:.7f}; "
              f"unseen PDE residual MSE={m['pde_residual_mse']:.4g}; boundary MSE={m['boundary_mse']:.4g}; "
              f"initial MSE={m['initial_mse']:.4g}. Warmed-up 10,201-point inference: "
              f"{m['inference_seconds']*1000:.3f} ms. {m['optimizer_steps']} optimizer steps, "
              f"{m['objective_evaluations']} backward objective evaluations.", '',
              'Finite differences know true α. Least squares knows the closed-form expression. '
              'Both conventional methods outperform this PINN in field accuracy and measured runtime.', '',
              '## Scientific suite', '',
              f"Suite mode: {manifest.get('mode', 'see configuration CSVs')}; seeds: {seed_text}. "
              'The saved suite uses matched configurations; point counts, threads and optimizer budgets '
              'are recorded in the raw trials. Values below are mean ± sample '
              'standard deviation across completed seeds. These are fixed-budget comparisons; '
              'two trials give limited statistical evidence. Runtime includes logging and startup '
              'overhead, which is larger for the first training run of a process.', '']
    studies = [('optimizer_comparison', 'strategy', 'Optimizer comparison'),
               ('noise_sensitivity', 'noise', 'Measurement noise'),
               ('data_efficiency', 'observations', 'Observation count'),
               ('diffusivity_recovery', 'true_alpha', 'True diffusivity'),
               ('supervised_comparison', 'problem', 'Physics versus supervised learning')]
    folders = set()
    for filename, column, title in studies:
        path = root / f'{filename}.csv'
        lines += [f'### {title}', '']
        if not path.exists():
            lines += ['Not executed.', '']
            continue
        frame = pd.read_csv(path)
        folders.update(frame.run)
        lines += [f'| {column} | Trials | Field relative L2 (%) | Relative α error (%) | Training (s) | Objective evaluations |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |']
        for value, group in frame.groupby(column):
            alpha = mean_sd(group.alpha_relative_error, 100) if 'alpha_relative_error' in group else '—'
            lines.append(f'| {value} | {len(group)} | {mean_sd(group.relative_l2, 100)} | '
                         f'{alpha} | {mean_sd(group.training_seconds)} | {mean_sd(group.objective_evaluations, digits=1)} |')
        if filename == 'noise_sensitivity':
            lines += ['', '| Noise σ | Least-squares relative α error (%) |', '| --- | ---: |']
            for value, group in frame.groupby(column):
                lines.append(f'| {value} | {mean_sd(group.least_squares_alpha_relative_error, 100)} |')
        lines += ['', f'[Raw completed trials]({filename}.csv); [seed summaries]({filename}_summary.csv).', '']
    lines += [f'**{len(folders)} unique training configurations** were completed and reused across the studies.', '',
              'Adam alone is deliberately reported at the short quick budget, even when poorly converged. '
              'More observations do not guarantee monotonically lower error at a fixed optimizer budget. '
              'The supervised control has no physical estimation procedure, so its α error is omitted.', '',
              '## CPU scaling', '']
    benchmark_path = root / 'cpu_benchmark' / 'summary.csv'
    if benchmark_path.exists():
        frame = pd.read_csv(benchmark_path)
        metadata = json.loads((benchmark_path.parent / 'metadata.json').read_text())
        lines += [f"{metadata['warmup']} warm-up updates, followed by {metadata['iterations']} timed Adam "
                  f"updates per repeat, {metadata['repeats']} sequential repeats. "
                  'One-factor-at-a-time sweeps; float32, depth three. Timing includes objective, backward, '
                  'update and history recording. Speedup is defined only against the matching one-thread baseline.', '',
                  '| Threads | Collocation | Width | Iteration (ms, mean ± SD) | Iterations/s | Speedup |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for _, row in frame.iterrows():
            speedup = f'{row.speedup_vs_one_thread:.3f}×' if pd.notna(row.speedup_vs_one_thread) else '—'
            lines.append(f'| {int(row.threads)} | {int(row.collocation)} | {int(row.width)} | '
                         f'{row.seconds_per_iteration*1000:.3f} ± {row.iteration_std*1000:.3f} | '
                         f'{row.iterations_per_second:.2f} | {speedup} |')
        matched = frame[(frame.collocation == 1000) & (frame.width == 32)]
        best = matched.loc[matched.seconds_per_iteration.idxmin()]
        lines += ['', f"The fastest measured thread count for the default workload was {int(best.threads)}. "
                  'One thread was used for saved training trials based on the initial benchmark. More collocation points and '
                  'larger widths increase per-step work. These short benchmarks do not measure converged '
                  'solution accuracy. See [metadata](cpu_benchmark/metadata.json) and '
                  '[raw repeats](cpu_benchmark/trials.csv).', '']
    forward_path = root / 'forward' / 'report.json'
    if forward_path.exists():
        forward = json.loads(forward_path.read_text())
        fm = forward['metrics']
        lines += ['## Saved forward demonstration', '',
                  f"The known-diffusivity forward model trained in {fm['training_seconds']:.2f} s "
                  f"with field relative L2 error {fm['relative_l2']*100:.4f}% and RMSE {fm['rmse']:.6f}. "
                  'It uses only PDE, initial and boundary losses, with observation loss disabled. '
                  'Its complete configuration and errors are in [the forward report](forward/report.json).', '']
    lines += ['## Validation and execution scope', '']
    validation = root / 'validation.json'
    if validation.exists():
        v = json.loads(validation.read_text())
        lines += [f"Local validation: **{v['tests_passed']} tests passed, {v['tests_failed']} failed**; "
                  f"Ruff: {v['lint']}. Dashboard tab rendering and slider changes are included in the tests. "
                  'GitHub Actions results are separate from these local outcomes.', '']
    lines += ['Completed: the longer default inverse demonstration; quick two-seed optimizer, noise, '
              'data-efficiency, diffusivity-recovery and supervised studies; CPU thread/collocation/width '
              'benchmarks. Full-budget multi-seed sensitivity sweeps have **not** been run. No real '
              'sensor data or arbitrary-diffusivity generalization is claimed.', '',
              '## Reproduction', '', '```bash',
              'python -m src.train --config configs/default.json --threads 1 --output results/default',
              'python -m experiments.run_all --mode quick --threads 1 --seeds 42 43',
              'python -m experiments.export_figures', 'python -m pytest -q', 'python -m ruff check .',
              'python -m experiments.summarize_results', 'streamlit run app.py', '```', '',
              'Trial caching avoids redundant training; use `--force` with experiment commands to rerun. '
              'Different CPUs, package versions and desktop load can change timings and numerical trajectories.', '']
    (root / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results'))
    summarize(parser.parse_args().root)
