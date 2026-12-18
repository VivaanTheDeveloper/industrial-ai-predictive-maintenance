"""Bearing defect frequencies.

Each time a rolling element passes a defect it strikes it, so a defect produces impacts at a rate
fixed by bearing geometry and shaft speed. Finding that rate in the signal names the faulty part.
"""

from dataclasses import dataclass
from math import cos, radians

from pdm.config import BearingConfig


@dataclass(frozen=True)
class DefectFrequencies:
    """Frequencies in Hz at one shaft speed.

    Attributes:
        shaft: Shaft rotation.
        bpfi: Ball pass frequency, inner race.
        bpfo: Ball pass frequency, outer race.
        bsf: Ball spin frequency. A ball defect touches both races on each spin, so twice this
            frequency is often the stronger peak.
        ftf: Fundamental train frequency, the speed of the cage.
    """

    shaft: float
    bpfi: float
    bpfo: float
    bsf: float
    ftf: float


def defect_frequencies(rpm: float, bearing: BearingConfig) -> DefectFrequencies:
    """Scale a bearing's defect ratios by shaft speed."""
    shaft = rpm / 60
    return DefectFrequencies(
        shaft=shaft,
        bpfi=bearing.bpfi * shaft,
        bpfo=bearing.bpfo * shaft,
        bsf=bearing.bsf * shaft,
        ftf=bearing.ftf * shaft,
    )


def ratios_from_geometry(
    n_balls: int, ball_diameter: float, pitch_diameter: float, contact_angle_deg: float = 0.0
) -> BearingConfig:
    """Compute defect ratios from geometry, assuming the balls roll without slipping.

    Real balls slip a little, so measured peaks sit slightly off these values. That is why feature
    extraction searches a tolerance band instead of a single frequency.

    Args:
        n_balls: Number of rolling elements.
        ball_diameter: Ball diameter, in the same unit as ``pitch_diameter``.
        pitch_diameter: Diameter of the circle through the ball centres.
        contact_angle_deg: Contact angle; 0 for a radially loaded deep-groove bearing.

    Returns:
        Ratios to shaft frequency.
    """
    ratio = ball_diameter / pitch_diameter * cos(radians(contact_angle_deg))
    return BearingConfig(
        bpfi=n_balls / 2 * (1 + ratio),
        bpfo=n_balls / 2 * (1 - ratio),
        bsf=pitch_diameter / (2 * ball_diameter) * (1 - ratio**2),
        ftf=(1 - ratio) / 2,
    )
