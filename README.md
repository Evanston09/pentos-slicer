# Pentos Slicer

Pentos Slicer runs in your browser and generates G-code for Pentos, a five-axis
Ender 3 V2 retrofit with a tilting, rotating bed. Slice a model into sections
that print at different angles, or use guide surfaces to print curved layers.
You can try both workflows without connecting a printer.

[Quickstart](#quickstart) · [Use your own model](#use-your-own-model) · [Build the printer](#build-the-printer)

## Quickstart

Install **Python 3.13+** and [uv](https://docs.astral.sh/uv/), then run these
commands in a terminal.

```bash
git clone https://github.com/Evanston09/pentos-slicer.git
cd pentos-slicer
uv sync --locked
uv run python main.py
```

Open the address printed in the terminal, usually <http://localhost:8080>.
To generate G-code, install PrusaSlicer and make sure `prusa-slicer` is on your
PATH. You can still open and edit projects without PrusaSlicer.

1. Click **Upload Model/Scene** and open [the elbow sample](samples/support_tube_90deg_edge.pentos)
   from the `samples/` folder. It already has a cutting plane at the bend. If
   the model is out of frame, scroll down in the 3D view to zoom out.
2. Click **Slice**. The preview shows both sections and a graph of how the bed
   moves. Turn on **Simulation** and drag the slider to step through the print.
3. Click **Download G-code** to save the result. Use **Back to Setup** to make changes.

![Pentos setup with the elbow sample, an angled cutting plane, and the Slice button](docs/images/pentos-slicer-setup.jpg)

*The cutting plane divides the elbow into two sections.*

![Pentos preview with two colored toolpaths, the bed angle graph, and the Download G-code button](docs/images/pentos-slicer-preview.jpg)

*The bed angle changes when printing moves to the second section. The screenshot shows extrusion paths with **Travel** turned off.*

## Use your own model

Upload an STL, 3MF, OBJ, or PLY file. Use the **Model** panel to position it on
the bed, then choose a slicing mode.

- **Multiplanar** prints each section with the bed held at a fixed angle. Use
  **Add Plane** or **Auto Planes** to split the model. **Show Overhangs**
  highlights areas the current setup leaves unsupported.
- **Nonplanar** uses two or more guide surfaces to shape curved layers. Start
  with the [curved-top sample](samples/flat_base_curved_top.pentos).

Use **Filament** to choose PLA or PETG and set temperatures. Use **Print
Settings** to set layer heights, perimeters, and infill. To make a conventional
flat print with supports, choose **Multiplanar**, remove any cutting planes, and
enable **Generate Supports**. **Export Scene** saves your setup and print
settings as a reusable `.pentos` project. Download your project and G-code before
closing the browser tab to keep them.

## Build the printer

The Pentos retrofit adds a **90 × 90 mm heated bed** to an **Ender 3 V2**. The
bed tilts on the **A axis** and rotates on the **B axis**.

- Find the four printable parts, CAD files, and magnet installation instructions
  in the hardware repository. [Hardware guide](https://github.com/Evanston09/pentos/tree/main/hardware) · [Full STEP assembly](https://github.com/Evanston09/pentos/blob/main/hardware/Pentos.step)
- Check the parts and quantities in the [bill of materials (CSV)](https://github.com/Evanston09/pentos/blob/main/hardware/bom.csv).
- Follow the [illustrated assembly manual (PDF)](https://github.com/Evanston09/pentos/blob/main/hardware/pentos-assembly-manual.pdf).
- Use the [prototype Klipper configuration](https://github.com/Evanston09/pentos/blob/main/klipper_configs/printer.cfg)
  as a starting point for your build.

### Configure your machine

In the slicer's **Machine** panel, use **Export Machine Config** to get a JSON
profile you can edit. Set the build volume, bed center, rotation pivot, and
rotary motion settings for your hardware, then use **Import Machine Config**.
The bed center and pivot use machine coordinates. The slicer remembers the
active profile in your browser.

> [!WARNING]
> Pentos is research software. Confirm the profile matches your printer and
> review the G-code for collisions, unreachable moves, and uneven layer thickness
> before printing. Simulation shows the motion of the ideal printer model.

## Run with Docker

The Docker image includes Python, the project dependencies, and PrusaSlicer.
Run these commands from the slicer checkout and open <http://localhost:8080>.

```bash
docker build -t pentos-slicer .
docker run --rm -p 8080:8080 pentos-slicer
```

## Technical notes

<details>
<summary>Slicing, profiles, and development</summary>

- **Multiplanar** slices each section separately in PrusaSlicer. Pentos applies
  the machine offsets and inserts a 15 mm relative Z lift before rotary
  transitions. **A/B Transition Test** generates a short program for
  checking those transitions.
- **Nonplanar** requires a closed mesh that can be tetrahedralized. Place guides
  in order from bottom to top, with overlapping footprints and clearance
  between adjacent surfaces. **Visualize Scalar Field** previews the field on
  the model. The first two layers stay flat and the next four blend into the
  curved toolpath. The guide-fit error in the G-code is measured in flattened
  millimeters. [Nonplanar design notes](docs/nonplanar-slicing-concept.md)
- [pentos_config.ini](pentos_config.ini) provides the baseline PrusaSlicer
  settings. Each slice applies the current UI settings to a temporary copy.
  The machine JSON profile configures coordinates and motion limits.
- Each browser connection gets a temporary workspace that is removed after
  disconnect and any active slice. `MAX_CONCURRENT_SLICES` defaults to 2 and
  `MAX_UPLOAD_SIZE_MB` defaults to 50. Both accept positive integers.
- Use `./dev/reload.sh` to restart the server when Python files change. Run
  `uv run ruff format --check .`, `uv run ruff check .`, and `uv run pytest`
  before submitting code changes.

</details>

## License

Pentos Slicer is licensed under the [GNU General Public License v3.0](LICENSE).
