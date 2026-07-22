"""dataviz 스킬 reference palette 값을 그대로 가져와 InSight 대시보드 전용으로 고정.
차트마다 색을 새로 고르지 않고 여기 정의된 슬롯만 재사용한다."""

CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#1baf7a",  # 2 aqua
    "#eda100",  # 3 yellow
    "#008300",  # 4 green
    "#4a3aa7",  # 5 violet
    "#e34948",  # 6 red
    "#e87ba4",  # 7 magenta
    "#eb6834",  # 8 orange
]

SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"]

STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID_LINE = "rgba(137,135,129,0.25)"
FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def base_layout(title: str | None = None, height: int | None = None, multi_legend: bool = False) -> dict:
    """multi_legend=True: 범례에 트레이스가 여러 개라 한 줄에 다 안 들어갈 때,
    제목과 겹치지 않도록 범례를 제목 아래 별도 줄로 내린다."""
    if multi_legend:
        legend = dict(orientation="h", xref="container", yref="container", xanchor="left", x=0, yanchor="top", y=0.9)
        margin_t = 76
    else:
        legend = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        margin_t = 44
    layout = dict(
        template="plotly_white",
        colorway=CATEGORICAL,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=13, color=INK_SECONDARY),
        margin=dict(l=10, r=10, t=margin_t if title else 16, b=10),
        legend=legend,
        hoverlabel=dict(bgcolor="white", font_family=FONT_FAMILY),
    )
    if title:
        layout["title"] = dict(
            text=title, font=dict(size=15, color=INK_PRIMARY), x=0, xanchor="left", y=0.98, yanchor="top",
        )
    if height:
        layout["height"] = height
    return layout


def status_badge(label: str, status: str) -> str:
    color = STATUS.get(status, INK_MUTED)
    icon = {"good": "✓", "warning": "⚠", "serious": "⚠", "critical": "✕"}.get(status, "•")
    return (
        f'<span style="display:inline-flex;align-items:center;gap:4px;'
        f'padding:2px 10px;border-radius:999px;background:{color}1a;'
        f'color:{color};font-weight:600;font-size:12.5px;border:1px solid {color}55;">'
        f'{icon} {label}</span>'
    )
