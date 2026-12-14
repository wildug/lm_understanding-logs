"""Colour-vision check of a palette: OKLab distance x 100 of every pair of colours under normal vision and under
simulated protanopia, deuteranopia and tritanopia (Machado, Oliveira and Fernandes 2009, severity 1).

python cvd_check.py name=#rrggbb name=#rrggbb ...      prints every pair and its smallest distance
"""
import sys
import numpy as np

M = {"protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
     "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
     "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])


def linear(hexcolor):
    c = np.array([int(hexcolor[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    return M2 @ np.cbrt(M1 @ rgb)


def distances(a, b):
    """OKLab distance x 100 under normal vision, protanopia, deuteranopia, tritanopia."""
    A, B = linear(a), linear(b)
    out = [100 * np.linalg.norm(oklab(A) - oklab(B))]
    for k in ("protan", "deutan", "tritan"):
        out.append(100 * np.linalg.norm(oklab(np.clip(np.array(M[k]) @ A, 0, 1)) - oklab(np.clip(np.array(M[k]) @ B, 0, 1))))
    return out


def table(colors):
    names, rows = list(colors), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows.append((min(distances(colors[a], colors[b])), a, b, distances(colors[a], colors[b])))
    return sorted(rows)


if __name__ == "__main__":
    cols = dict(a.split("=") for a in sys.argv[1:])
    print("smallest distance | pair | normal protan deutan tritan")
    for m, a, b, d in table(cols):
        print(f"{m:5.1f}  {a} - {b}:  " + " ".join(f"{x:5.1f}" for x in d))
