# Contributing to ES-FA

Thank you for your interest in contributing. ES-FA spans Python training and reference models, synthesizable Verilog RTL, a C99 cycle-accurate engine and a .NET 9 HAL, so contributions can come from any of those layers.

Issues and pull requests are welcome: bug fixes, reproducibility reports,
new baselines, documentation and accessibility improvements.

## Development setup

```bash
git clone https://github.com/yagneshkumarkoduru/ES-FA-SNN-Accelerator.git
cd ES-FA-SNN-Accelerator
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest
```

Optional toolchains, depending on the layer you change: Icarus Verilog
(`iverilog`, `vvp`), a C99 compiler (`gcc`), the .NET 9 SDK, and Vivado/xsim
for the FPGA validation flow.

## Running the tests

These are the checks CI runs (Python 3.12):

```bash
python -m compileall implementations/ iterations/ experiments/ p1_training/ tests/
python -m pytest -q tests
gcc -O3 -std=c99 implementations/v2_c99_cycle_accurate_engine/spike_attention.c -o implementations/v2_c99_cycle_accurate_engine/spike_attn_bench
./implementations/v2_c99_cycle_accurate_engine/spike_attn_bench
dotnet build implementations/v3_csharp_net9_hal_sd_flashattention/ESFA.Net9.csproj -c Release
python implementations/v3_csharp_net9_hal_sd_flashattention/sd_flashattention_engine.py
```

If you touch RTL, also run the testbench:

```bash
iverilog -o esfa_sim implementations/v1_synthesizable_rtl_verilog/*.v
vvp esfa_sim
```

## Regenerating results

Reproduction commands for each layer are in README section 6. Hardware
validation runs write to `results/hardware_validation/<model-id>/<mode>/<run-id>/`;
commit the run directory that backs any number you report.

## Evidence rules

These rules apply to every number in the README, [EVIDENCE.md](EVIDENCE.md), docs, figures
and paper drafts. A pull request that adds or changes a number without them
will not be merged.

1. **Committed artifact.** The number must come from a file committed to the
   repository (JSON, CSV or log under `results/` or `output/`), written by a committed script.
   Do not type numbers into docs by hand; regenerate them.
2. **Seed, command and environment.** Record the seed(s), the exact command
   line and the environment (OS, language and key package versions, CPU, GPU,
   board or toolchain) in the artifact or right next to it.
3. **One evidence label.** Label each result as exactly one of:

| Label | Use it when the number comes from |
| --- | --- |
| **measured** | a run on real data, real hardware, a GPU, a QPU or open-source CAD tools |
| **simulation** | a physics, cycle or cost model; not hardware |
| **model** | an analytical, op-count or synthesis estimate |
| **synthetic** | synthetic benchmark data or synthetic streams |

4. **Keep negative results.** If a change makes a number worse, or shows a
   claim does not hold, report it and update the docs. Add the new artifact
   next to the old one instead of deleting history.
5. **Report spread.** When several seeds or runs exist, report mean and
   spread, and say how many runs.
6. **No private data.** Artifacts must not contain secrets, tokens, absolute
   local paths (such as `C:\Users\...` or `/home/...`) or personal data.

## Style

- Python: PEP 8, type hints on new functions, docstrings on public functions.
- Verilog: keep RTL synthesizable and vendor-neutral; add or update a
  testbench for every module you change.
- C: C99, no compiler-specific extensions; keep the engine cycle-accurate
  against the Python reference.
- C#: follow the existing .NET conventions in the project.
- Match the style of the file you are editing.

## Accessibility (docs and figures)

Follow [ACCESSIBILITY.md](https://github.com/yagneshkumarkoduru/.github/blob/main/ACCESSIBILITY.md). In short:

- every image in Markdown gets alt text that states what the figure shows and
  its main takeaway, not just its title;
- plots use a colour-blind-safe palette and never carry information by colour
  alone (also vary line style, marker or direct labels);
- figure text, including ticks and legends, stays readable (about 10 pt or
  more at display size);
- numbers go in Markdown tables rather than images of tables where possible;
- headings stay hierarchical (one `#` title, then `##`, `###`).

## Proposing changes

1. For anything larger than a typo or small fix, open an issue first (bug
   report, feature request or reproducibility report) so the approach can be
   agreed before you spend time on it.
2. Fork the repository and create a branch from `main`
   (for example `fix/short-description` or `exp/short-description`).
3. Keep each pull request focused on one change. Use clear commit messages in
   the imperative mood ("Add seed sweep for ...").
4. Run the tests above and make sure CI passes.
5. Open the pull request and fill in the template, including the evidence
   table for any number you add or change.
6. Be patient: this is a one-person project and review is best effort.

## Code of Conduct and security

Everyone taking part is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately as
described in [SECURITY.md](SECURITY.md), never in a public issue.

## License

By contributing you agree that your contribution is licensed under the
MIT License that covers this repository (see [LICENSE](LICENSE)).
