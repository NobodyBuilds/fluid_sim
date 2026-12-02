# CUDA SPH Fluid Simulation

A real-time Smoothed Particle Hydrodynamics (SPH) fluid simulator built with **CUDA C++ and OpenGL**. The simulation compute pipeline runs on the GPU, with CUDA–OpenGL interoperability for rendering.

This project started as an exploration of GPU-based fluid simulation and was developed with AI assistance. It is also a work in progress: the current focus is understanding, profiling, and improving the CUDA implementation.

## Demo

The screenshots and video below show the current application.

<img width="1143" height="718" alt="SPH fluid simulation screenshot" src="https://github.com/user-attachments/assets/87ae0b64-3852-49b6-8082-248042bac6e2" />

<img width="1415" height="855" alt="SPH fluid simulation screenshot" src="https://github.com/user-attachments/assets/113b5f8b-bd6e-4f1c-a6e7-ee63b04a315e" />

<img width="962" height="557" alt="SPH fluid simulation screenshot" src="https://github.com/user-attachments/assets/ba1fb0e1-7871-4bcd-a73f-1bf38b4e87ee" />

[Watch the simulation demo](https://github.com/user-attachments/assets/be4634b1-8d69-4e34-8910-7fedd0038dc0)

## Current capabilities

- GPU-based WCSPH simulation.
- Interactive controls for simulation and rendering parameters.
- Three rendering modes:
  1. Native particles, with velocity-based or selectable particle colors.
  2. Screen-space fluid rendering.
  3. Ray-marched fluid rendering.
- A simulated/frame-by-frame mode for running larger simulations outside real time.
- Adjustable fluid boundaries and floor settings.
- Wave generation controls.
- Dynamic sky and movable sun.
- Runtime particle emission with buffer reallocation support.
- Debug overlay with per-particle density, pressure, and neighbor information.

The project has been used with particle counts from around 10,000 to 200,000+ at interactive frame rates, depending on hardware and settings. It can also run simulations of up to around one million particles in non-real-time mode. These are project observations, not standardized benchmark results.

## Simulation model

The current simulation uses a force-based Weakly Compressible SPH (WCSPH) pipeline. The documented techniques include:

- Tait equation of state for pressure.
- XSPH velocity smoothing.
- Viscosity for damping.
- Velocity Verlet integration.

The simulation is computed on the GPU using CUDA.

## Requirements

- Windows (currently the supported platform).
- NVIDIA GPU with CUDA support.
- CUDA Toolkit.
- Visual Studio / MSVC toolchain.
- GLFW, GLAD, and Dear ImGui dependencies.

## Building

The project currently uses a batch-file-based CUDA build rather than CMake.

### 1. Build the CUDA compute library

Open `build_cuda.bat` and check that the source paths and GPU architecture (`sm_*`) setting match your environment. Run the batch file to compile the CUDA code into `compute.lib`.

### 2. Build the application

Build the remaining C++ application with MSVC and link it against:

- `compute.lib`
- CUDA Runtime
- GLFW
- GLAD
- Dear ImGui

The exact project configuration and dependency paths may need to be adjusted for your local setup.

## Controls

| Input | Action |
| --- | --- |
| Left mouse button + drag | Rotate camera |
| Mouse wheel | Zoom |
| W / A / S / D | Move camera |
| Q / E | Move camera up / down |
| Space | Pause / resume simulation |
| K | Restart simulation |
| H | Toggle UI visibility |
| X | Toggle debug overlay |

## Debug overlay

Press `X` to toggle the debug overlay. It exposes simulation information such as:

- Neighbor count.
- Estimated density.
- Pressure.

These values can help investigate particle clumping and pressure spikes.

## Project direction

The next stage of this project is focused on CUDA performance engineering:

- Establishing repeatable performance baselines.
- Profiling kernels and memory behavior.
- Identifying bottlenecks before changing the implementation.
- Measuring and documenting optimizations.

Performance improvements will be reported with the hardware, workload, and measurement method stated alongside the results.

## Development note

AI tools were used during development, including for implementation assistance. The repository is being developed further with an emphasis on understanding the existing algorithms and independently profiling and optimizing the CUDA workload.
