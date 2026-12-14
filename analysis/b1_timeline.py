"""Render report/b1/timeline.svg from the checked-in numeric request rows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_b1 import DATA, column, p95, read


def render(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 375" role="img">',
           '<title>Completion P95 in successive 20-second bins of scheduled arrivals</title>',
           '<desc>One static reference is shared between panels. Forward and reverse pairs '
           'show the final version generally completing faster than backlog routing.</desc>',
           '<rect width="1100" height="375" rx="14" fill="#f8fafc"/>',
           '<g font-family="Arial, sans-serif" fill="#172b46">']
    colors = ("#91714a", "#4360b2", "#047765")

    def label(x, y, s, size=15, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{weight}">{s}</text>')

    def y_pos(t):
        return round(312 - (t - 11) * 60, 2)

    label(26, 36, "Completion P95  /  seconds", 20, weight=700)
    for x, color, s in zip((495, 695, 893), colors, ("Static A5", "Backlog B", "Final M+J+R")):
        dash = ' stroke-dasharray="6 4"' if color == colors[0] else ""
        svg.append(f'<path d="M{x} 30h36" stroke="{color}" stroke-width="3"{dash}/>')
        label(x+46, 36, s, 16)
    for left, title, baseline, final in ((64, "01    B → Final", "B1", "Final1"),
                                         (611, "02    Final → B", "B2", "Final2")):
        def x_pos(t):
            return round(left + t * 449 / 620, 2)

        label(left, 79, title, 17, weight=700)
        for i in range(7):
            tick = 11 + i / 2
            y = y_pos(tick)
            svg.append(f'<path d="M{left} {y}h449" stroke="#d6dfe8"/>')
            label(left-11, y+5, f"{tick:.1f}", 14, "end")
        for t in (0, 120, 240, 360, 480, 620):
            label(x_pos(t), 334, t, 14, "middle")
        for run, color in zip(("A5", baseline, final), colors):
            times = column(rows, run, "elapsed")
            points = []
            for i in range(0, len(times), 150):
                t = p95(times[i:i+150]) / 1e6
                points.append(f"{x_pos(i//150*20+10)},{y_pos(t)}")
            dash = ' stroke-dasharray="6 4"' if run == "A5" else ""
            svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
                       f'stroke-width="2.7" stroke-linejoin="round"{dash}/>')
    label(550, 363, "Seconds from scoring start   /   150 requests per point", 15, "middle")
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (DATA / "timeline.svg").write_bytes(render(read("long")).encode("utf-8"))
