"""Convert case02 SVG figures to PNG previews."""
import subprocess, sys
from pathlib import Path

svgs = [
    "outputs/figures/case02_mismatch.svg",
    "outputs/figures/case02_response_family.svg",
    "outputs/figures/case02_emulator_error_map_nsim_16_32_64_128.svg",
    "outputs/figures/case02_jacobian_uncertainty_map_nsim_16_32_64_128.svg",
]

base = Path(__file__).parent
for s in svgs:
    src = base / s
    dst = src.with_suffix(".preview.png")
    try:
        import matplotlib.pyplot as plt
        import matplotlib.image as mpimg
        # Use inkscape if available
        result = subprocess.run(
            ["inkscape", "--export-type=png", f"--export-filename={dst}", str(src)],
            capture_output=True, timeout=30
        )
        if result.returncode == 0:
            print(f"inkscape ok: {dst.name}")
            continue
    except Exception:
        pass
    # Fallback: use matplotlib SVG renderer via svglib
    try:
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPM
        drawing = svg2rlg(str(src))
        renderPM.drawToFile(drawing, str(dst), fmt="PNG", dpi=150)
        print(f"svglib ok: {dst.name}")
    except Exception as e:
        print(f"failed {src.name}: {e}")
