"""Known-map route on the original road bitmap (metres, screen y downward).

The white-lane image contains several near-parallel sections. A periodic spline
through manually traced route points gives a direction and distance along a
single loop, rather than rewarding arbitrary movement within the white area.
The route is map information, not an expert policy or an invisible target.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.interpolate import CubicSpline

# Coordinates were traced on a 800x460 view of the original 1600x920 bitmap.
# Travel from the left-hand straight toward the upper-left corner.
WAYPOINTS = np.array([
    (55,280),(55,180),(55,100),(75,58),(120,34),(210,33),(290,50),
    (360,79),(435,90),(510,69),(586,58),(684,60),(721,78),(731,130),
    (735,230),(745,300),(726,352),(675,366),(634,327),(620,282),
    (608,255),(589,244),(540,243),(518,260),(507,330),(500,367),
    (470,386),(414,388),(375,365),(363,320),(343,259),(311,203),
    (272,163),(230,142),(176,137),(150,153),(151,195),(158,224),
    (190,247),(221,260),(239,290),(236,345),(218,383),(184,390),
    (112,389),(64,370),(55,326)
], dtype=np.float64)


def wrap_angle(angle):
    """Signed angle (radians) wrapped at +-pi."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Projection:
    s: float                  # wrapped arclength, metres
    point: np.ndarray         # projected xy in metres
    heading: float            # CCW radians, x right/y up
    lateral: float            # signed lateral displacement (+ left), metres


class TrackGeometry:
    def __init__(self, ppu=40.0):
        points = np.vstack((WAYPOINTS, WAYPOINTS[0])) * (2.0 / ppu)
        t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        spline = CubicSpline(t, points, bc_type='periodic')
        # Fine sampling, then parameterise segments by actual arc lengths.
        self.points = spline(np.linspace(0, t[-1], int(t[-1]/.12)+1, endpoint=False))
        self.vectors = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.length2 = self.lengths ** 2
        self.unit = self.vectors / self.lengths[:, None]
        self.starts = np.r_[0., np.cumsum(self.lengths)[:-1]]
        self.length = float(np.sum(self.lengths))
        self.headings = np.arctan2(-self.unit[:, 1], self.unit[:, 0])

    def signed_delta(self, new_s, previous_s):
        """Shortest signed difference, correct through wrap around start."""
        return (new_s - previous_s + self.length / 2) % self.length - self.length / 2

    def point_at(self, s):
        s = float(s) % self.length
        i = min(np.searchsorted(self.starts, s, side='right') - 1, len(self.points)-1)
        d = (s - self.starts[i]) / self.lengths[i]
        return self.points[i] + d*self.vectors[i], float(self.headings[i])

    def project(self, position, previous_s=None):
        p = np.asarray(position, dtype=np.float64)
        # Restrict projection to neighboring route segments after initial
        # acquisition. This prevents jumps across physically adjacent lanes.
        if previous_s is None:
            ix = np.arange(len(self.points))
        else:
            d = (self.starts - previous_s + self.length/2) % self.length - self.length/2
            ix = np.flatnonzero(np.abs(d) <= 5.0)
        v = p - self.points[ix]
        frac = np.clip(np.sum(v*self.vectors[ix], axis=1)/self.length2[ix], 0, 1)
        closest = self.points[ix] + self.vectors[ix]*frac[:,None]
        errors = p - closest
        j = int(np.argmin(np.sum(errors**2, axis=1)))
        i = int(ix[j])
        # Screen y is inverted. Left of the direction (x,y) is (+y,-x).
        lateral = float(errors[j,0]*self.unit[i,1] - errors[j,1]*self.unit[i,0])
        return Projection(float((self.starts[i]+frac[j]*self.lengths[i]) % self.length),
                          closest[j], float(self.headings[i]), lateral)

    def validate_mask(self, mask, ppu):
        """True when every sampled centre is in the image's drivable mask."""
        x, y = np.round(self.points * ppu).astype(int).T
        h,w = mask.shape
        return bool(np.all((x>=0)&(x<w)&(y>=0)&(y<h)) and np.all(mask[y,x]))
