#!/usr/bin/env bash
# Validate a gnina:arm64-cuda13-sm120 image on the GPU, using GNINA's own test data from the image's checkout.
# Usage: scripts/validate.sh [image]        (default image: gnina:arm64-cuda13-sm120)
# Prints results; exits non-zero if any upstream test or the upstream regression assertion fails.
# It does NOT time anything: this recipe publishes no performance figures.
set -uo pipefail
IMAGE="${1:-gnina:arm64-cuda13-sm120}"
NAME="gnina-validate-$$"
trap 'docker kill "$NAME" >/dev/null 2>&1; exit 143' TERM INT HUP
docker run --rm --name "$NAME" --gpus all --memory 40g --memory-swap 40g "$IMAGE" bash -c '
set -uo pipefail
fail=0
G=/usr/local/bin/gnina; T=/opt/gnina/test/gnina
echo "== gnina --version"; $G --version | head -3
echo "== device code embedded in the binary (cuobjdump --list-elf)"
cuobjdump --list-elf $G 2>/dev/null | sed -E "s/.*\.(sm_[0-9]+a?)\..*/\1/" | sort | uniq -c
echo "== torch view of the GPU"
python3 -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"available\", torch.cuda.is_available(), torch.cuda.get_device_name(0), \"capability\", torch.cuda.get_device_capability(0))"
echo "== upstream regression assertion (requires Affinity < -8 and CNNaffinity > 5)"
cd $T
out=$($G -r data/noelem_rec.pdb -l data/noelem.sdf --score_only 2>/dev/null); echo "$out" | grep -E "^(Affinity|CNNaffinity)"
python3 -c "
import re,sys; t=sys.stdin.read()
a=float(re.search(r\"Affinity:\s+(-?[\d.]+)\",t).group(1)); c=float(re.search(r\"CNNaffinity:\s+(-?[\d.]+)\",t).group(1))
print(\"regression\", \"PASS\" if a < -8 and c > 5 else \"FAIL\"); sys.exit(0 if a < -8 and c > 5 else 1)" <<< "$out" || fail=1
echo "== GPU vs CPU scoring (same inputs; --no_gpu forces the CPU path)"
for args in "-r data/noelem_rec.pdb -l data/noelem.sdf" "-r data/10gs_rec.pdb -l data/10gs_lig.sdf"; do
  echo "-- $args"
  echo -n "GPU: "; $G $args --score_only 2>/dev/null | grep -E "^(Affinity|CNNscore|CNNaffinity)" | tr "\n" " "; echo
  echo -n "CPU: "; $G $args --score_only --no_gpu 2>/dev/null | grep -E "^(Affinity|CNNscore|CNNaffinity)" | tr "\n" " "; echo
done
echo "== upstream python test suites"
rm -rf /tmp/t && cp -r $T /tmp/t && cd /tmp/t
for t in test_gnina.py test_min.py test_cnn.py test_flex.py; do
  timeout 2400 python3 -I $t $G > /tmp/${t%.py}.out 2>&1; rc=$?; echo "$t rc=$rc"; [ $rc = 0 ] || { fail=1; tail -5 /tmp/${t%.py}.out; }
done
echo "== redocking GNINA test complexes (--seed 0); RMSD of each pose vs the crystal ligand (obrms, heavy atoms)"
cd /tmp
for c in "184l_rec.pdb 184l_lig.sdf 16" "3rod_rec.pdb 3rod_lig.pdb 8" "10gs_rec.pdb 10gs_lig.sdf 8"; do
  set -- $c
  $G -r $T/data/$1 -l $T/data/$2 --autobox_ligand $T/data/$2 --seed 0 --exhaustiveness $3 -o /tmp/${1%_rec.pdb}.sdf > /tmp/${1%_rec.pdb}.log 2>&1
  echo "-- ${1%_rec.pdb} (exhaustiveness $3): top-pose RMSD $(obrms -f $T/data/$2 /tmp/${1%_rec.pdb}.sdf 2>/dev/null | head -1 | awk "{print \$NF}") A; best of all poses $(obrms -f $T/data/$2 /tmp/${1%_rec.pdb}.sdf 2>/dev/null | awk "{print \$NF}" | sort -g | head -1) A"
done
[ $fail = 0 ] && echo "VALIDATION PASSED" || echo "VALIDATION FAILED"; exit $fail'
