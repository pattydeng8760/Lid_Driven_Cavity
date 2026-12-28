"""Compare saved unit-square cavity profiles with Ghia et al. (1982), Tables I and II.

https://doi.org/10.1016/0021-9991(82)90058-4
Re = 1000 columns from the following transcriptions, in u, v order:
https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219
https://gist.github.com/ivan-pi/caa6c6737d36a9140fbcf2ea59c78b3c
"""
import csv
from shutil import copyfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import numpy as np
from matplotlib.figure import Figure


def compare_centerlines(run_solver=False):
    """Reuse saved steady profiles or solve the benchmark on first use."""
    root = Path(__file__).resolve().parent
    directory = root / 'reference'
    directory.mkdir(exist_ok=True)
    for name in ('steady.toml', 'ghia_re1000.csv'):
        if not (directory / name).exists():
            copyfile(root / 'benchmarks' / 'ghia_re1000' / name, directory / name)

    case = tomllib.loads((directory / 'steady.toml').read_text())
    results = root / case['output']['directory']
    if case['numerics']['coupling'] not in ('simple', 'simplec'):
        raise ValueError('Use a steady SIMPLE or SIMPLEC case')
    saved = [results / name for name in ('history.csv', 'u.csv', 'v.csv')]
    if run_solver or not any(path.exists() for path in saved):
        from run_cavity import run

        case['output']['directory'] = str(results)
        run(case)
    elif not all(path.exists() for path in saved):
        raise FileNotFoundError('Incomplete steady results. Run compare_centerlines.py --run to rebuild them.')
    history = np.loadtxt(results / 'history.csv', delimiter=',', skiprows=1, ndmin=2)
    residuals = history[-1, 1:5]
    if not np.all(residuals < case['numerics']['tolerance']):
        raise ValueError('Steady solution has not converged')
    lid = case['walls']['lid_velocity']
    fluid = case['fluid']
    Re = fluid['density'] * lid / fluid['dynamic_viscosity']
    if not np.isclose(Re, 1000, rtol=1e-10):
        raise ValueError(f'Ghia data require Re = 1000, got {Re:g}')

    from cavity_core.post import plot_residuals

    plot_residuals(results)
    benchmark = np.genfromtxt(directory / 'ghia_re1000.csv', delimiter=',',
                              names=True, dtype=None, encoding='utf8')
    fig = Figure(figsize=(10, 5), layout='constrained')
    axes = fig.subplots(1, 2)
    label = f"Steady {case['numerics']['coupling'].upper()} ({case['mesh']['nx']} × {case['mesh']['ny']})"
    fig.suptitle(rf'Lid-driven cavity   |   $\mathrm{{Re}} = {Re:g}$   |   {label}', fontsize=15)
    rows = []
    for ax, component, coordinate in zip(axes, 'uv', 'yx'):
        position, velocity = np.loadtxt(results / f'{component}.csv', delimiter=',',
                                        skiprows=1, unpack=True)
        if (not np.isfinite([position, velocity]).all() or np.any(np.diff(position) <= 0)
                or position[0] != 0 or position[-1] != 1):
            raise ValueError(f'Invalid centerline in {component}.csv')
        if component == 'u' and not np.isclose(velocity[-1], lid):
            raise ValueError('Saved lid speed differs from case settings')
        ratio = velocity / lid
        data = benchmark[benchmark['component'] == component]
        points = data['coordinate']
        reference = data['velocity_ratio']
        model = np.interp(points, position, ratio)
        error = model - reference
        rows.extend(zip([component] * len(points), points, reference, model, error))

        # Exclude prescribed wall velocities from the error statistics.
        interior = error[(points > 0) & (points < 1)]
        rms = np.sqrt(np.mean(interior**2))
        peak = np.max(np.abs(interior))
        print(f'{component}: interior RMSE = {rms:.6f}, max absolute error = {peak:.6f}')
        ax.set_title(f'${component}$ at ${"x" if component == "u" else "y"}/L = 0.5$'
                     f'   |   Interior RMSE {rms:.4f}')
        ax.plot(position, ratio, color='#15638c', lw=2, label=label)
        ax.scatter(points, reference, facecolors='white', edgecolors='#c44719',
                   zorder=3, label='Ghia et al. (1982), steady')
        ax.set(xlabel=f'${coordinate}/L$', ylabel=rf'${component}/U_{{\mathrm{{lid}}}}$', xlim=(0, 1))
        ax.grid(alpha=0.22)
        ax.legend()
    with (directory / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['component', 'coordinate', 'ghia_ratio', 'solver_ratio', 'solver_minus_ghia'])
        writer.writerows(rows)
    fig.savefig(directory / 'centerlines.png', dpi=200)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Solve the steady case before plotting')
    compare_centerlines(run_solver=parser.parse_args().run)
