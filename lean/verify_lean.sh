#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLCHAIN_BIN="${LEAN4_BIN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin}"
if [[ -d "$TOOLCHAIN_BIN" ]]; then
  export PATH="$TOOLCHAIN_BIN:$PATH"
fi
export OMP_NUM_THREADS=1
export LEAN_NUM_THREADS=1

MODE="full"
if [[ "${1:-}" == "--sample" ]]; then
  MODE="sample"
fi

cd "$SCRIPT_DIR"

echo "=== Forbidden-token scan (excluding comments) ==="
python3 - <<'PY' "$SCRIPT_DIR"
import re, sys
from pathlib import Path

root = Path(sys.argv[1])
files = sorted(root.glob("*.lean")) + sorted((root / "QldpcCert").glob("*.lean"))
for lf in files:
    text = re.sub(r"/-.*?-/", " ", lf.read_text(), flags=re.S)
    text = re.sub(r"--.*", " ", text)
    hits = re.findall(r"\b(?:sorry|admit|native_decide|unsafe|implemented_by|extern|axiom)\b", text)
    if hits:
        print(f"FORBIDDEN_TOKEN_FOUND in {lf.name}: {hits}")
        sys.exit(1)
print(f"OK clean ({len(files)} Lean files)")
PY

RUN_ONE_CORE=()
if command -v taskset >/dev/null 2>&1; then
  FIRST_CPU="$(taskset -pc $$ 2>/dev/null | sed -n 's/.*: *\([0-9]*\).*/\1/p')"
  if [[ -n "${FIRST_CPU:-}" ]]; then
    RUN_ONE_CORE=(taskset -c "$FIRST_CPU")
  fi
fi

if [[ "$MODE" == "sample" ]]; then
  SAMPLE_MODS=(
    "Code_n075_k039_d08"
    "Code_n089_k047_d09"
    "Code_n099_k051_d10"
    "Code_n251_k192_d10"
    "Code_n253_k194_d10"
    "Code_n082_k031_d11"
    "Code_n074_k020_d12"
    "Code_n109_k050_d12"
  )
  echo "=== Single-core lake build (Core + ${#SAMPLE_MODS[@]} sample modules across d=8..12) ==="
  "${RUN_ONE_CORE[@]}" lake build QldpcCert.Core
  for mod in "${SAMPLE_MODS[@]}"; do
    "${RUN_ONE_CORE[@]}" lake build "QldpcCert.$mod"
  done

  echo "=== Axiom check (Core + ${#SAMPLE_MODS[@]} sample modules) ==="
  {
    echo "import QldpcCert.Core"
    for mod in "${SAMPLE_MODS[@]}"; do
      echo "import QldpcCert.$mod"
    done
    echo "#print axioms QldpcCert.not_in_span_of_dual_anticomm"
    echo "#print axioms QldpcCert.rref_row_nonzero_of_unit_pivot"
    echo "#print axioms QldpcCert.expurgation_soundness"
    echo "#print axioms QldpcCert.mitm_zero_iff_eq"
    echo "#print axioms QldpcCert.code72_css_cap"
    echo "#print axioms QldpcCert.record_cell_valid"
    for mod in "${SAMPLE_MODS[@]}"; do
      echo "#print axioms QldpcCert.$mod.valid_and_witness"
      echo "#print axioms QldpcCert.$mod.beats_prior"
    done
  } > CheckSample.lean.tmp
  "${RUN_ONE_CORE[@]}" lake env lean CheckSample.lean.tmp > CheckAxioms.out.tmp
  EXPECTED_THMS=$((6 + 2 * ${#SAMPLE_MODS[@]}))
else
  echo "=== Sequential single-core lake build (Core + all 100 Code_* modules) ==="
  "${RUN_ONE_CORE[@]}" lake build QldpcCert.Core
  MOD_COUNT=0
  for f in QldpcCert/Code_*.lean; do
    mod="$(basename "$f" .lean)"
    "${RUN_ONE_CORE[@]}" lake build "QldpcCert.$mod"
    MOD_COUNT=$((MOD_COUNT + 1))
  done
  "${RUN_ONE_CORE[@]}" lake build QldpcCert

  echo "=== Axiom check (CheckAxioms.lean) ==="
  "${RUN_ONE_CORE[@]}" lake env lean CheckAxioms.lean > CheckAxioms.out.tmp
  EXPECTED_THMS=206
fi

python3 - <<'PY' CheckAxioms.out.tmp "$EXPECTED_THMS"
import re, sys
from pathlib import Path

lines = [l for l in Path(sys.argv[1]).read_text().splitlines() if "depends on axioms:" in l or "does not depend on any axioms" in l]
expected = int(sys.argv[2])
allowed = {"propext", "Classical.choice", "Quot.sound"}
for l in lines:
    m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", l)
    if m:
        used = {t.strip() for t in m.group(1).split(",") if t.strip()}
        if not used.issubset(allowed):
            print(f"DISALLOWED_AXIOMS: {l}")
            sys.exit(1)
if len(lines) != expected:
    print(f"EXPECTED {expected} axiom lines, got {len(lines)}")
    sys.exit(1)
print(f"OK axioms ({len(lines)} theorems checked, standard axioms only)")
PY
rm -f CheckAxioms.out.tmp CheckSample.lean.tmp

echo "=== leanchecker -v ==="
if [[ "$MODE" == "sample" ]]; then
  "${RUN_ONE_CORE[@]}" lake env leanchecker -v QldpcCert.Core
  for mod in "${SAMPLE_MODS[@]}"; do
    "${RUN_ONE_CORE[@]}" lake env leanchecker -v "QldpcCert.$mod"
  done
  echo "LEAN_SAMPLE_PASS modules=$((1 + ${#SAMPLE_MODS[@]})) code_modules=${#SAMPLE_MODS[@]} theorems=$EXPECTED_THMS"
else
  "${RUN_ONE_CORE[@]}" lake env leanchecker -v QldpcCert
  echo "LEAN_ALL_PASS modules=$((MOD_COUNT + 1)) code_modules=$MOD_COUNT theorems=206"
fi
