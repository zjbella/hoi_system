"""Display the requested object-frame hand regions and measured PhysX contacts.

The rings in both projections are the 8 cm tolerances used in the offline
3-D hit test. A dot is a link-to-table mean patch with > 1 N filtered force.
No geometric near-misses are plotted as touches. One bar per tracked link.
"""

import numpy as np
import trimesh
from renderer import mono, regular, table

left, right = "#62E2CA", "#FFB56D"


class ContactPanel:
    height = 194

    def __init__(self):
        self.boxes = np.asarray(
            [x.bounds for x in trimesh.load_mesh(table).split(only_watertight=False)]
        )
        assert self.boxes.shape == (5, 2, 3)
        self.series = []

    def append(self, lanes):
        """Each lane is (trace arrays, column, requested center or None)."""
        self.series.append(lanes)

    def __call__(self, d, x, y, k, l, t):
        z, idx, centers = self.series[k][l]
        patch = None
        if t:
            f = z["force"][t - 1, idx].reshape(2, 6).astype(float)
            if "patch" in z:
                patch = z["patch"][t - 1, idx].reshape(2, 6, 3).astype(float)
        else:
            f = np.zeros((2, 6))
        d.line((x + 12, y, x + 467, y), fill="#2F4360", width=2)
        for v, (col, title) in enumerate(((1, "XY  /  top"), (2, "XZ  /  side"))):
            ox, oy = x + 83 + v * 149, y + 94 - 46 * v

            def point(p, ox=ox, oy=oy, col=col):
                return (round(ox + 260 * p[0]), round(oy - 260 * p[col]))

            d.text((ox, y + 6), title, font=regular, fill="#BDCADA", anchor="ma")
            for lo, hi in self.boxes:
                a, b = point(lo)
                c, e = point(hi)
                d.rectangle((a, e, c, b), fill="#263A51", outline="#98A6B9", width=1)
            for hand, color in enumerate((left, right)):
                if centers is not None:
                    a, b = point(centers[hand])
                    d.ellipse((a - 21, b - 21, a + 21, b + 21), outline=color, width=2)
                    d.line((a - 3, b, a + 3, b), fill=color)
                    d.line((a, b - 3, a, b + 3), fill=color)
                if patch is None:
                    continue
                for i, p in enumerate(patch[hand]):
                    if f[hand, i] > 1 and np.isfinite(p).all():
                        a, b = point(p)
                        d.ellipse(
                            (a - 4, b - 4, a + 4, b + 4), fill=color, outline="#051B29"
                        )
        text = (
            "Ring = request   /   dot = patch >1 N"
            if centers is not None
            else "Dots = table contacts > 1 N"
        )
        if "patch" not in z:
            text = "Rings = requests, no patch data"
        d.text((x + 14, y + 163), text, font=regular, fill="#DEE8F6")
        d.text((x + 317, y + 6), "Link load (N)", font=regular, fill="#BDCADA")
        for hand, color in enumerate((left, right)):
            yy = y + 52 + hand * 64
            for i, value in enumerate(f[hand]):
                u = x + 318 + i * 24
                top = yy + 25
                d.rectangle((u, yy, u + 17, top), fill="#20364F")
                if value > 1:
                    d.rectangle(
                        (u, top - round(25 * min(value, 25) / 25), u + 17, top),
                        fill=color,
                    )
            label = "L" if hand == 0 else "R"
            d.text(
                (x + 317, yy - 20),
                f"{label}   max {np.max(f[hand]):4.0f}",
                font=mono,
                fill=color,
            )
        d.text((x + 316, y + 163), "T1 T2 I  M  R  P", font=regular, fill="#DCE6F5")


def contact_trace(meta):
    return {k: meta[k] for k in ("force", "patch") if k in meta}
