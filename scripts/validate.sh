#!/usr/bin/env bash
# Validate a gnina:arm64-cuda13-sm120 image on the GPU, using GNINA's own test data from the image's checkout.
# Usage: scripts/validate.sh [image]        (default image: gnina:arm64-cuda13-sm120)
# Prints results; exits non-zero if any upstream test or the upstream regression assertion fails.
# It does NOT time anything: this recipe publishes no performance figures.
set -uo pipefail
IMAGE="${1:-gnina:arm64-cuda13-sm120}"
NAME="gnina-validate-$$"
trap 'docker kill "$NAME" >/dev/null 2>&1; exit 143' TERM INT HUP
# EXPECT_ARCH is passed INTO the container. Without this it is unreachable: the body runs inside `bash -c` in a
# fresh container, so a variable set in the caller's shell never arrives, the in-container ${EXPECT_ARCH:-sm_120}
# always took its default, and the override documented for readers targeting another chip DID NOTHING.
# Found 2026-12-02 by asking DARWIN's referent question of my own claim that the assertion "fires": what I had
# actually run was a hand-copied reimplementation of the section, not this file -- and this file could not have
# accepted the variable the test depended on.
docker run --rm --name "$NAME" --gpus all --memory 40g --memory-swap 40g \
  -e EXPECT_ARCH="${EXPECT_ARCH:-sm_120}" "$IMAGE" bash -c '
set -uo pipefail
fail=0
G=/usr/local/bin/gnina; T=/opt/gnina/test/gnina
echo "== gnina --version"; $G --version | head -3
echo "== device code in EVERY binary WE build that the hot path enters (cuobjdump --list-elf)"
# Not just the gnina executable. The hot path enters THREE binaries carrying device code: gnina itself,
# libmolgrid.so (also ours), and the vendored libtorch_cuda.so, which belongs to upstream PyTorch and not
# to us. Checking only the executable certified A binary rather than THE ones that matter: the claim this
# script supports is about code WE compiled, so it must cover every object we compile. Both ours are sm_120.
# Capture first, filter second: cuobjdump piped straight into sed would print NOTHING if cuobjdump failed,
# which reads as "no device code" -- a failure in the direction that appears to refute our central claim.
OURS="$G"
for extra in /usr/local/lib/libmolgrid.so /usr/local/lib/libmolgrid.so.* ; do
  [ -f "$extra" ] && OURS="$OURS $extra"
done
for obj in $OURS; do
  elf=$(cuobjdump --list-elf "$obj" 2>&1); erc=$?
  if [ $erc = 0 ]; then
    archs=$(printf "%s\n" "$elf" | sed -nE "s/.*\.(sm_[0-9]+a?)\..*/\1/p" | sort | uniq -c | tr -s " " | tr "\n" " ")
    if [ -n "$archs" ]; then
      echo "   $(basename "$obj"): $archs"
      # ASSERT the expected architecture, do not merely display what is there. MEDAWAR 2026-12-02: a check that
      # cannot reach the case it was built for is not a weak check, it is a check of SOMETHING ELSE, and the
      # motivating case is still unguarded. This check exists because our two patches had to get
      # CMAKE_CUDA_ARCHITECTURES through to nvcc -- and if that had silently failed, the build would carry
      # nvcc default device code instead. The old version printed the arch list and failed only when there was
      # NO device code at all, so the exact failure it was built for WOULD HAVE PASSED with a list nobody
      # asserted on. EXPECT_ARCH is overridable for a reader targeting a different chip.
      case "$archs" in
        *"${EXPECT_ARCH:-sm_120}"*) : ;;
        *) echo "      FAIL: expected ${EXPECT_ARCH:-sm_120} in $(basename "$obj") and it is NOT THERE."
           echo "      That is the failure this check exists for: the arch flags did not reach nvcc."; fail=1 ;;
      esac
    else echo "   $(basename "$obj"): NO DEVICE CODE FOUND -- unexpected for this build"; fail=1; fi
  else
    echo "   cuobjdump FAILED on $obj (rc=$erc); device-code check did not run:"; printf "%s\n" "$elf" | head -3; fail=1
  fi
done
# Report the vendored PyTorch library separately: it belongs to upstream, so its arch list is context, not
# our claim, and it must not be mixed into a sentence about what our patches achieved.
TLIB=$(ldd "$G" 2>/dev/null | awk "/libtorch_cuda/{print \$3}" | head -1)
if [ -n "${TLIB:-}" ] && [ -f "$TLIB" ]; then
  telf=$(cuobjdump --list-elf "$TLIB" 2>&1); trc=$?
  if [ $trc = 0 ]; then
    echo "   (vendored, NOT ours) libtorch_cuda.so: $(printf "%s\n" "$telf" | sed -nE "s/.*\.(sm_[0-9]+a?)\..*/\1/p" | sort -u | tr "\n" " ")"
  fi
fi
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
  g=$($G $args --score_only 2>/dev/null); grc=$?
  c=$($G $args --score_only --no_gpu 2>/dev/null); crc=$?
  [ $grc = 0 ] && [ $crc = 0 ] || { echo "   scoring FAILED (gpu rc=$grc, cpu rc=$crc)"; fail=1; }
  echo -n "GPU: "; printf "%s\n" "$g" | grep -E "^(Affinity|CNNscore|CNNaffinity)" | tr "\n" " "; echo
  echo -n "CPU: "; printf "%s\n" "$c" | grep -E "^(Affinity|CNNscore|CNNaffinity)" | tr "\n" " "; echo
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
  grc=$?; [ $grc = 0 ] || { echo "-- ${1%_rec.pdb}: DOCKING FAILED rc=$grc"; tail -3 /tmp/${1%_rec.pdb}.log; fail=1; continue; }
  # Capture first, parse second. A failed obrms used to store an empty string and print "RMSD  A", which reads
  # as a formatting quirk rather than as a measurement that did not happen. These are the published numbers.
  rms=$(obrms -f $T/data/$2 /tmp/${1%_rec.pdb}.sdf 2>&1); orc=$?
  [ $orc = 0 ] || { echo "-- ${1%_rec.pdb}: obrms FAILED rc=$orc"; printf "%s\n" "$rms" | head -2; fail=1; continue; }
  top=$(printf "%s\n" "$rms" | head -1 | awk "{print \$NF}")
  best=$(printf "%s\n" "$rms" | awk "{print \$NF}" | sort -g | head -1)
  case "$top" in ""|*[!0-9.]*) echo "-- ${1%_rec.pdb}: obrms gave no numeric RMSD"; fail=1; continue ;; esac
  echo "-- ${1%_rec.pdb} (exhaustiveness $3): top-pose RMSD $top A; best of all poses $best A"
done
[ $fail = 0 ] && echo "VALIDATION PASSED" || echo "VALIDATION FAILED"; exit $fail'
