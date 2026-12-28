"""Stream physical-time snapshots to three looping GIFs without storing PNGs."""
from contextlib import contextmanager, ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from .post import magnitude_label, pressure_label


@contextmanager
def animation(runner):
    """
    Open case-specific GIFs and publish it after the last physical step.

    Parameters:
    -----------
    runner : LidDrivenCavity
        Prepared mesh, field arrays (nx, ny) and physical scales.

    Yields:
    -------
    Callable accepting step number and physical time [s], or None when disabled.
    """
    options = runner.case['output']
    if not runner.transient or not options.get('gif',options.get('plots',True)):
        yield None
        return

    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image, GifImagePlugin

    folder = runner.directory/'animations'
    folder.mkdir(exist_ok=True)
    names = ('velocity','streamlines','pressure')
    delay = round(100/options.get('gif_fps',20))*10  # GIF frame delay [ms]
    m = runner.mesh
    x = (np.arange(m.nx)+.5)*m.dx
    y = (np.arange(m.ny)+.5)*m.dy
    i = slice(None,None,max(1,m.nx//22))
    j = slice(None,None,max(1,m.ny//22))
    # Cache only cell data on disk so every frame uses the same physical scale.
    with TemporaryDirectory(dir=folder) as work:
        frames = []
        speed_limit = pressure_limit = 0.0

        def snapshot(step, time_s):
            """Record dimensionless fields and update extrema across saved steps."""
            nonlocal speed_limit, pressure_limit
            u = runner.fields.u.T / runner.lid
            v = runner.fields.v.T / runner.lid
            pressure = runner.fields.p.T / (runner.rho * runner.lid**2)
            speed_limit = max(speed_limit, np.hypot(u, v).max())
            pressure_limit = max(pressure_limit, np.abs(pressure).max())
            path = Path(work)/f'{len(frames)}.npy'
            np.save(path, [u, v, pressure])
            frames.append((step, time_s, path))

        yield snapshot
        if not frames:
            return
        speed_limit = speed_limit or 1.0
        pressure_limit = pressure_limit or 1.0
        fig = Figure(figsize=(7,6),dpi=110)
        canvas = FigureCanvasAgg(fig)
        fig.subplots_adjust(top=.86)
        paths = [Path(work)/f'{name}.gif' for name in names]
        with ExitStack() as stack:
            streams = [stack.enter_context(path.open('wb')) for path in paths]
            for count, (step, time_s, path) in enumerate(frames):
                u, v, pressure = np.load(path)
                path.unlink()
                speed = np.hypot(u, v)
                for name,stream in zip(names,streams):
                    fig.clear()
                    ax = fig.subplots()
                    ax.set(xlabel='$x/L$',ylabel='$y/L$',aspect='equal')
                    ax.set_title(f'{name.capitalize()}    $\\mathrm{{Re}} = {runner.re:g}$\n'
                                 f'Step {step} / {runner.case["time"]["steps"]}     $t = {time_s:.10g}\\,\\mathrm{{s}}$')
                    # Anchor the diverging pressure palette at gauge zero.
                    if name == 'pressure':
                        values, low, high, cmap, label = pressure,-pressure_limit,pressure_limit,'RdBu_r',pressure_label
                    else:
                        values, low, high, cmap, label = speed,0,speed_limit,'viridis',magnitude_label
                    field = ax.imshow(values,extent=(0,1,0,1),origin='lower',
                                      interpolation='nearest',vmin=low,vmax=high,cmap=cmap)
                    fig.colorbar(field,ax=ax,label=label)
                    if name == 'velocity':
                        ax.quiver(x[i],y[j],u[j,i],v[j,i],color='white',scale=12)
                    elif name == 'streamlines' and speed.max() > 0:
                        ax.streamplot(x,y,u,v,color='white',density=1.25,linewidth=.65)
                    canvas.draw()

                    # Encode one palette at a time to bound memory for long runs.
                    frame = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB').quantize(256)
                    if count == 0:
                        header,_ = GifImagePlugin.getheader(frame,info=dict(loop=0))
                        stream.writelines(header)
                    stream.writelines(GifImagePlugin.getdata(frame,duration=delay,include_color_table=count>0))
            for stream in streams:
                stream.write(b';')  # GIF trailer
        # Publish only after all three encoders have finished successfully.
        for path in paths:
            path.replace(folder/path.name)
            runner.log.info('----> Saved %d frames at %g fps to %s',len(frames),1000/delay,folder/path.name)
