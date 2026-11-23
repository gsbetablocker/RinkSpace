"""A smooth right-tangent correction for selected articulated joint tracks."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class JointRotationDetail:
    joints: np.ndarray
    seconds: np.ndarray
    vectors: np.ndarray

    def __post_init__(self):
        joints = np.asarray(self.joints)
        seconds = np.asarray(self.seconds, dtype=float)
        vectors = np.asarray(self.vectors, dtype=float)
        if (joints.ndim != 1 or not len(joints) or not np.issubdtype(joints.dtype, np.integer)
                or np.any(joints < 1) or len(np.unique(joints)) != len(joints)
                or seconds.ndim != 1 or len(seconds) < 2 or np.any(np.diff(seconds) <= 0)
                or vectors.shape != (len(seconds), len(joints), 3)
                or not np.isfinite(seconds).all() or not np.isfinite(vectors).all()):
            raise ValueError("Invalid joint rotation detail")
        for name, array in (('joints', joints), ('seconds', seconds), ('vectors', vectors)):
            copy = array.copy()
            copy.setflags(write=False)
            object.__setattr__(self, name, copy)
        object.__setattr__(self, '_spline', CubicSpline(seconds, vectors, axis=0, bc_type='natural', extrapolate=False))

    def apply(self, rotation, times, blocks=None):
        times = np.atleast_1d(times)
        if times.min() < self.seconds[0] or times.max() > self.seconds[-1]:
            raise ValueError("Joint rotation detail outside its source clock")
        vectors = self._spline(times)
        delta = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*vectors.shape[:-1], 3, 3)
        rotation[:, self.joints] = rotation[:, self.joints] @ delta
        if blocks is not None:
            blocks[:, :, self.joints] = delta.swapaxes(-1, -2)[:, None] @ blocks[:, :, self.joints]

    def packet(self):
        return dict(detail_joints=self.joints, detail_seconds=self.seconds, detail_vectors=self.vectors)

    @classmethod
    def from_packet(cls, saved):
        return cls(saved['detail_joints'], saved['detail_seconds'], saved['detail_vectors'])
