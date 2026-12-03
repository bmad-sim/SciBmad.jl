# Installation
:::{note}
SciBmad runs on Windows, macOS, and Linux, in Julia or in Python. This documentation has a
version for each language, and the installation is different for each: choose your language
with the "Julia | Python" switch at the top right of every page.
:::

:::{only} python
SciBmad is used from Python with the package `scibmad`. Install it with conda or with pip, not
both (they install the same package).

With [conda](https://conda-forge.org/download/) (recommended):

```
conda install -c scibmad-forge -c conda-forge pyscibmad
```

Or with pip:

```
pip install pyscibmad
```

Then, in Python:

```python
import scibmad as sb

sb.info()  # starts SciBmad and shows which version runs
```

SciBmad is written in the [Julia programming language](https://julialang.org/), and `scibmad`
runs it for you: you do not need to install Julia or know it. Conda installs everything SciBmad
needs, already compiled, so that SciBmad starts in a few seconds. With pip, the first use of
SciBmad downloads the same files (up to about 1 GB, once for your user).

These files exist for Linux, macOS and Windows on Intel and AMD processors (x86-64), and for Linux
and macOS on ARM processors such as Apple silicon. On other computers, the first use of SciBmad
installs Julia and SciBmad and compiles them, which takes a long time and needs a lot of memory.
:::

:::{only} julia
SciBmad is written in the [Julia programming language](https://julialang.org/), and we recommend using Julia for the best experience. If you are new to Julia, these
resources might be helpful:

- [MATLAB-Python-Julia Cheat Sheet](https://cheatsheets.quantecon.org/)
- [Julia wikibook](https://en.wikibooks.org/wiki/Introducing_Julia)
- [ThinkJulia (for those new to programming)](https://benlauwens.github.io/ThinkJulia.jl/latest/book.html)

A SciBmad distribution is a precompiled Julia executable that comes with SciBmad as well as a large number of other useful packages, including those for plotting, optimization, automatic differentiation, statistics, etc. Because it is precompiled, it is ready-to-go out of the box.

The latest SciBmad distribution can be installed with [Conda](https://conda-forge.org/download/), using the command

```
conda install -c scibmad-forge scibmad 
```

Once installed, simply run `scibmad`, which will open the Julia executable:

```console
$ scibmad
               _
   _       _ _(_)_     |  Documentation: https://docs.julialang.org
  (_)     | (_) (_)    |
   _ _   _| |_  __ _   |  Type "?" for help, "]?" for Pkg help.
  | | | | | | |/ _` |  |
  | | |_| | | | (_| |  |  Version 1.12.7 (2026-08-15)
 _/ |\__'_|_|_|\__'_|  |  Official https://julialang.org release
|__/                   |

julia> 
```

:::{note}
If you already have Julia installed on your machine: the executable `scibmad` is its own Julia distribution, different from running your own `julia` executable. SciBmad can also be installed through the General registry in your own `julia` executable if you prefer, however in this case Julia will have to precompile SciBmad which takes some time.
:::

To see the full list of packages included in the SciBmad distribution, run `versions(all=true);` in the `scibmad` Julia.

To exit, run `exit()`, or enter Ctrl + D.
:::

## Updating SciBmad

:::{only} julia
SciBmad can be updated using the usual machinery of `conda`:

```
conda update -c scibmad-forge scibmad
```
:::
:::{only} python
Update SciBmad the way you installed it, with conda:

```
conda update -c scibmad-forge -c conda-forge pyscibmad
```

or with pip:

```
pip install -U pyscibmad
```
:::

## Jupyter Kernel Installation

:::{only} python
SciBmad works in Jupyter notebooks with the usual Python kernel: there is nothing extra to
install. What SciBmad prints, for example the progress of `dynamic_aperture`, appears in the
notebook.
:::

:::{only} julia
[JupyterLab](https://jupyterlab.readthedocs.io/en/stable/index.html) is a widely used computational notebook authoring and editing environment, and may be a helpful companion when using SciBmad. Installation instructions for JupyterLab can be found [here](https://jupyterlab.readthedocs.io/en/stable/getting_started/installation.html). 

To install a Jupyter kernel for the SciBmad distribution, open Julia using `scibmad` and run
```julia
using IJulia
installkernel("SciBmad Distribution", "--threads=auto", displayname="SciBmad Distribution", specname="scibmad-distribution",)
```

Then when Jupyter is opened, the SciBmad Distribution kernel will appear as an option.
:::

## Adding Other Packages

:::{only} julia
Initially you will not need this, but at some point you may want to use a package that is not included in the SciBmad distribution. This can be done by adding packages within Julia. For example, to add the `Cxx.jl` package,

```julia
import Pkg; Pkg.add("Cxx")
```

You can suggest packages to be included in the SciBmad distribution by submitting an issue on Github [here](https://github.com/bmad-sim/SciBmad-Distribution/issues).
:::
:::{only} python
Other Python packages are installed as usual. Rarely, you may want a package written in Julia,
for example the optimization package Optim. `sb.julia.package` installs it the first time, and
loads it:

```python
optim = sb.julia.package("Optim", install=True)  # its functions are then optim.LBFGS() etc.
```
:::

## Adding GPU Support

SciBmad supports GPU parallelization on the following hardware:

- [NVIDIA CUDA](https://github.com/JuliaGPU/CUDA.jl)
- [AMD ROCm](https://github.com/JuliaGPU/AMDGPU.jl)
- [Intel oneAPI](https://github.com/JuliaGPU/oneAPI.jl)
- [Apple Metal](https://github.com/JuliaGPU/Metal.jl)

:::{only} julia
For GPU parallelization in SciBmad, the corresponding GPU package must be added. For example, to use SciBmad with NVIDIA CUDA, add the `CUDA` package:

```julia
import Pkg; Pkg.add("CUDA")
```
:::
:::{only} python
`sb.device("cuda")` (or `"amdgpu"`, `"oneapi"`, `"metal"`) gives the GPU, and its `asarray`
copies a NumPy array to it (see [GPU Parallelization](#gpuparallel)). The first use of a kind of
GPU installs what SciBmad needs for it, which takes a few minutes, once. To install it
beforehand, for example when building a container, run `python -m scibmad gpu cuda`.
:::

## Plotting

:::{only} julia
The SciBmad distribution includes the CairoMakie and GLMakie packages from the [Makie](https://docs.makie.org/stable/) ecosystem, and [Plots](https://docs.juliaplots.org/stable/). Our personal preference is Makie.
:::
:::{only} python
The results of `twiss` and `track` can be plotted with [Matplotlib](https://matplotlib.org/):
their columns work like NumPy arrays, e.g. `plt.plot(tw.s, tw.beta1)`.
:::

## Julia and Python

:::{only} julia
SciBmad can also be used from Python, with the Python package `scibmad` (`pip install
pyscibmad`), which runs Julia inside Python. Every example in this documentation is also shown
in Python: switch with the "Julia | Python" button at the top of the page.
:::
:::{only} python
Normally `scibmad` takes care of Julia by itself. If you also work in Julia, for example on
your own versions of the SciBmad packages, you can tell `scibmad` which Julia to run: give its
executable and a Julia project in which SciBmad and PythonCall are installed:

```
python -m scibmad config --julia /path/to/julia --project /path/to/project
```

This is stored for your user (`python -m scibmad config --reset` goes back to the default). The
environment variables `SCIBMAD_JULIA` and `SCIBMAD_PROJECT` do the same for one session, and so
does `sb.init(julia=..., project=...)` before the first use of SciBmad in a script, which also
sets the number of Julia threads (`threads=`). `python -m scibmad info` shows what is used.

With pip, the files that `scibmad` downloads are kept in `~/.local/share/scibmad-dist` (in
`$XDG_DATA_HOME/scibmad-dist` if that is set, on Windows in `%LOCALAPPDATA%\scibmad-dist`), one
directory per version of SciBmad. `python -m scibmad config --distributions DIR` keeps them
elsewhere, and `python -m scibmad config --download no` turns the download off
(`SCIBMAD_DOWNLOAD=no` for one session). On a cluster whose compute nodes cannot reach the
internet, run `python -m scibmad install` once on a node that can, such as a login node.
:::

## Next Steps

Once SciBmad is installed, head to the [Quickstart Guide](quickstart.md).