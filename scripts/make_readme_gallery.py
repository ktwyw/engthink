"""Gallery of README.md: one figure from each lecture, taken from the executed notebooks.

The figures are not redrawn here: they are copied out of the notebooks, so the gallery always
shows what the lectures show.  Output: docs/images/gallery_NN.png, and the figure of the solutions
to Lecture 15 that compares the traffic model with its exact flow law, docs/images/checks_15.png.

Run from the repository root:  python scripts/make_readme_gallery.py
"""
import base64
import glob
import json
import os

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# lecture number -> which figure of the notebook to use (0 = first)
choice = {0: 2, 1: 0, 2: 0, 3: 2, 4: 1, 5: 0, 6: 2, 7: 1, 8: 2, 9: 0, 10: 3, 11: 3, 12: 2, 13: 1, 14: 0, 15: 0, 16: 1, 17: 2}


def figures(pattern):
    path = glob.glob(os.path.join(root, pattern))[0]
    notebook = json.load(open(path, encoding="utf-8"))
    return [output["data"]["image/png"] for cell in notebook["cells"] for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})]


os.makedirs(os.path.join(root, "docs", "images"), exist_ok=True)
for lecture, index in choice.items():
    images = figures(os.path.join("notebooks", "*", f"{lecture:02d}_*.ipynb"))
    out = os.path.join(root, "docs", "images", f"gallery_{lecture:02d}.png")
    with open(out, "wb") as handle:
        handle.write(base64.b64decode(images[index]))
    print(f"lecture {lecture:02d}: figure {index + 1} of {len(images)} -> {os.path.normpath(out)}")

with open(os.path.join(root, "docs", "images", "checks_15.png"), "wb") as handle:
    handle.write(base64.b64decode(figures(os.path.join("solutions", "*", "15_solutions.ipynb"))[0]))
print("solutions 15: first figure -> docs/images/checks_15.png")
