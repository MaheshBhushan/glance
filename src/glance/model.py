"""The data that passes between the engines and the renderer. Coordinates are image pixels."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def scaled(self, by: float) -> "Box":
        return Box(self.x0 * by, self.y0 * by, self.x1 * by, self.y1 * by)

    def overlap(self, other: "Box") -> float:
        """Intersection over union, 0..1."""
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        if w <= 0 or h <= 0:
            return 0.0
        return w * h / (self.area + other.area - w * h)


@dataclass(frozen=True, slots=True)
class Line:
    """One recognized run of text."""

    text: str
    box: Box
    score: float
    angle: float = 0.0  # clockwise slope of the baseline, in radians


@dataclass(slots=True)
class Thing:
    """One located object."""

    label: str
    box: Box


@dataclass(frozen=True, slots=True)
class Segment:
    """One straight border, horizontal or vertical."""

    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, slots=True)
class Area:
    """One region filled with a single colour."""

    color: str
    box: Box


@dataclass(slots=True)
class Glance:
    source: str
    width: int
    height: int
    lines: list[Line] = field(default_factory=list)
    caption: str = ""
    things: list[Thing] = field(default_factory=list)
    colors: list[tuple[str, float]] = field(default_factory=list)
    borders: list[Segment] = field(default_factory=list)
    areas: list[Area] = field(default_factory=list)
    text_colors: list[str] = field(default_factory=list)  # one per line, such as "white on blue"
    screen: str = ""
