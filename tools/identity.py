"""Verify the local development publisher before starting a locally built core."""
import hashlib, json
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from inspectcore import m
from signing import sig_msg

publisher, = json.loads(Path('config/development-publisher.json').read_text())
assert publisher['namespace']=='local-development' and publisher['development']
raw = bytes(publisher['public_key'])
assert hashlib.sha256(raw).digest()==m.signer
pub = Ed25519PublicKey.from_public_bytes(raw)
pub.verify(m.core_signature, sig_msg(m, 1, 0, m.core_body))
deploy, = m.deployments
pub.verify(deploy.signature, sig_msg(m, 2, 0, deploy.body))
assert sorted(r.rank for r in m.ranks)==[0,1]
for rank in m.ranks:
    pub.verify(rank.signature, sig_msg(m, 3, rank.rank, rank.body))
print(m.signer.hex())
