#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 -B - <<'PYVERIFY'
from pathlib import Path
from hashlib import sha256
p = Path(".").resolve()
rows = Path("CHECKSUMS.tsv").read_text().splitlines()
assert rows[0] == "sha256\tbytes\tpath"
for r in rows[1:]:
    h,n,rel = r.split("\t")
    f = p / rel
    assert f.resolve().is_relative_to(p) and f.is_file(), rel
    z=f.read_bytes()
    assert len(z)==int(n) and sha256(z).hexdigest()==h, rel
print(f"PASS: {len(rows)-1} package file identities")
PYVERIFY
for path in check_bn_constants.py sigreg_constants_certificate.py \
  shared_bn_counterexample_certificate.py shared_bn_full_rank_certificate.py \
  recheck_shared_bn_fourth.py; do
  echo "=== $path"; python3 -B "$path"
done
(
  cd spectral_audit
  sha256sum -c SHA256SUMS.txt
  node sigreg_rank_certificate.mjs | diff - sigreg_rank_certificate_final_stdout.json
  node spectral_regression.mjs | diff - spectral_regression_stdout.json
  echo "PASS: both active spectral replay outputs byte-for-byte"
)
(cd lean && sha256sum -c MANIFEST.sha256)
python3 -B dynamics_deep/audit_delivery.py --root dynamics_deep
python3 -B root_dynamics/white_trace_flow_replay.py --check root_dynamics/white_trace_flow_results.json
echo "PASS: quick certificate and stored data evidence audit"

