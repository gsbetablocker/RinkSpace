"""Optional actual local SMPL-X face rotations, not offsets from a face mean."""
import numpy as np

SCHEMA = 'rinkspace.native55-face.v1'


def explicit_face(packet):
    if 'quality_face_schema' in packet and str(packet['quality_face_schema']) != SCHEMA:
        raise ValueError('Unsupported quality_face_schema')
    return 'quality_face_schema' in packet or 'jaw_photo_sha256' in packet


def validate_face(value, n):
    a = np.asarray(value)
    if (a.shape != (n, 3, 3, 3) or a.dtype.kind != 'f' or not np.isfinite(a).all()
            or not np.allclose(a.swapaxes(-1, -2) @ a, np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(np.linalg.det(a), 1., atol=1e-6, rtol=0)):
        raise ValueError('Expected finite SO(3) face rotations for joints 22,23,24')
    return a


def player_face_fields(packet, local):
    if not explicit_face(packet):
        return {}
    return dict(quality_face_schema=SCHEMA, face_local_R_mid=validate_face(local[:,22:25], len(local)))


def saved_face(saved, n):
    if 'face_local_R_mid' not in saved:
        if explicit_face(saved):
            raise ValueError('Explicit face pose missing face_local_R_mid')
        return None
    explicit_face(saved)  # reject an unrecognized convention
    return validate_face(saved['face_local_R_mid'], n)