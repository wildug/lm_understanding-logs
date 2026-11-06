"""Synthetic filled shapes on the 12 x 12 grid of Experiment 2, for the shape classifier (classifier.py).

Experiment 2's training data are released only as a description: one filled white shape (circle, square or
triangle) per 12 x 12 image on black, of random size and position, pixel values in [-1, 1]. Its generator is not
released, so this one renders each shape by area coverage: every pixel is split into 8 x 8 sub-pixels, the share
inside the shape is the coverage c, and the pixel value is -1 + 2 c (soft, anti-aliased edges, as in the released
samples, ../../exp2_diffusion/eval/samples/). Coordinates are continuous: x is the column axis and y the row axis,
pixel (row r, column c) covers [c, c + 1] x [r, r + 1].

Two uses:
  - training images for the classifier: broad ranges of size, position and edge softness, plus noise and dimmer
    foregrounds, so that the classifier does not depend on details of the unknown generator (random_batch);
  - a bank of clean templates (template_bank), against which the invalid rule measures how close an image is to an
    ideal shape of its class.
Circles: radius r. Squares: axis-aligned, side s (a square, not a rectangle). Triangles: any triangle with a side
parallel to an image edge (apex up, down, left or right; base, height and apex offset vary), which covers the apex-up
triangles of Experiment 2's triangle model.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

SS = 8                                         # sub-pixels per pixel side
_g = (np.arange(12 * SS) + 0.5) / SS           # sub-pixel centres
YY, XX = np.meshgrid(_g, _g, indexing="ij")    # YY = row coordinate, XX = column coordinate
CLASSES = ("circle", "square", "triangle")


def _coverage(inside):
    return inside.reshape(12, SS, 12, SS).mean(axis=(1, 3))


def circle(cx, cy, r):
    return _coverage((XX - cx) ** 2 + (YY - cy) ** 2 <= r * r)


def square(cx, cy, s):
    return _coverage((np.abs(XX - cx) <= s / 2) & (np.abs(YY - cy) <= s / 2))


def triangle(cx, cy, base, height, offset, orient):
    """Apex-up triangle in a base x height box centred at (cx, cy) (base at the bottom, apex at offset * base from the
    base's centre), then turned: orient 0 up, 1 down, 2 left, 3 right."""
    u, v = XX - cx, YY - cy                    # u along the base, v along the height (down = +)
    if orient == 1:
        v = -v
    elif orient == 2:
        u, v = YY - cy, XX - cx
    elif orient == 3:
        u, v = YY - cy, -(XX - cx)
    ax, ay = offset * base, -height / 2        # apex
    bl, br = (-base / 2, height / 2), (base / 2, height / 2)

    def side(p, q):                            # >= 0 on the inner side of edge p -> q
        return (q[0] - p[0]) * (v - p[1]) - (q[1] - p[1]) * (u - p[0])
    a, b, c = (ax, ay), br, bl
    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return _coverage(inside)


def to_image(cov, blur=0.0, fg=1.0):
    if blur > 0:
        cov = gaussian_filter(cov, blur, mode="constant")
    return (-1.0 + (1.0 + fg) * cov).ravel()


def random_shape(kind, rng):
    if kind == "circle":
        r = rng.uniform(1.3, 5.8)
        m = 0.8 * r
        return circle(rng.uniform(m, 12 - m), rng.uniform(m, 12 - m), r)
    if kind == "square":
        s = rng.uniform(2.0, 10.5)
        m = 0.4 * s
        return square(rng.uniform(m, 12 - m), rng.uniform(m, 12 - m), s)
    base, height = rng.uniform(2.5, 11.0), rng.uniform(2.5, 10.0)
    off = rng.uniform(-0.5, 0.5)
    orient = int(rng.integers(4)) if rng.random() < 0.5 else 0
    w, h = (base, height) if orient < 2 else (height, base)
    return triangle(rng.uniform(0.4 * w, 12 - 0.4 * w), rng.uniform(0.4 * h, 12 - 0.4 * h), base, height, off, orient)


def random_batch(n, rng):
    """n training images per class with labels 0 circle, 1 square, 2 triangle: random edge blur (0 to 0.7 pixels),
    foreground value 0.5 to 1, Gaussian pixel noise (sd 0 to 0.1), clipped to [-1, 1]."""
    X, y = [], []
    for k, kind in enumerate(CLASSES):
        for _ in range(n):
            img = to_image(random_shape(kind, rng), rng.uniform(0, 0.7), rng.uniform(0.5, 1.0))
            img = img + rng.normal(0, rng.uniform(0, 0.1), 144)
            X.append(np.clip(img, -1, 1))
            y.append(k)
    return np.array(X, np.float32), np.array(y, np.int64)


def template_bank(rng, n_triangles=150_000, blur=0.35):
    """Clean templates (foreground +1, edge blur 0.35 pixels): circles with radius 1.25..6 (step 0.125) and squares
    with side 2..11 (step 0.25), centres on a 0.25-pixel grid with the shape at least 80 % inside the image, and
    n_triangles random triangles (as random_shape). Returns (templates n x 144 float32, class index per template)."""
    T, lab = [], []
    centres = np.arange(0.0, 12.01, 0.25)
    for r in np.arange(1.25, 6.001, 0.125):
        full = np.pi * r * r
        for cy in centres:
            for cx in centres:
                cov = circle(cx, cy, r)
                if cov.sum() >= 0.8 * full:
                    T.append(to_image(cov, blur)); lab.append(0)
    for s in np.arange(2.0, 11.001, 0.25):
        for cy in centres:
            for cx in centres:
                cov = square(cx, cy, s)
                if cov.sum() >= 0.8 * s * s:
                    T.append(to_image(cov, blur)); lab.append(1)
    k = 0
    while k < n_triangles:
        cov = random_shape("triangle", rng)
        if cov.sum() >= 1.5:
            T.append(to_image(cov, blur)); lab.append(2)
            k += 1
    return np.array(T, np.float32), np.array(lab, np.int64)
