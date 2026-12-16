#!/usr/bin/env bash
# Run PINCH, TABI and Chameleon with the paper's setting: gutter 2, 64 scale factors.
#   ./run.sh example                      the synthetic instance in examples/ (no download needed)
#   ./run.sh one <charts.txt|.json> <W>   one chart set into a W x W atlas; packings go to out/
#   ./run.sh bench <list> <data dir>      every instance of a list (bench/bench80.txt) at half the texture
#                                         size, two alternating passes -> out/bench.raw and a summary
# Times: PINCH = "time" + "input"; TABI, Chameleon = "total". example and one print the best of 3 or 5 repeats;
# bench follows the paper's rule: the median of 20 runs (2 processes x 11 repeats, the first one dropped).
# The first run on a GPU newer than the build's -arch is slow once (the driver compiles the kernels).
set -euo pipefail
usage() { sed -n 2,8p "$0" >&2; exit 2; }
abs() { [ -e "$1" ] || { echo "run.sh: no such file or directory: $1" >&2; exit 1; }; realpath "$1"; }
cmd=${1:-}; a1=""; a2=""
case $cmd in
  example) ;;
  one)   [ $# -eq 3 ] || usage; a1=$(abs "$2"); a2=$3 ;;
  bench) [ $# -eq 3 ] || usage; a1=$(abs "$2"); a2=$(abs "$3") ;;
  *) usage ;;
esac
cd "$(dirname "$0")"
P=bin/pinch; T=bin/tabi_gpu
[ -x $P ] && [ -x $T ] || { echo "run ./build.sh first" >&2; exit 2; }
mkdir -p out
totxt() {   # a .json chart set ({"charts": [[[x, y], ...], ...]}) as the packers' text input; sets $in
  case $1 in
    *.json) in="out/$(basename "$1" .json).txt"; python3 tools/json2txt.py "$1" "$in" ;;
    *) in=$1 ;;
  esac
}
pack() {   # pack <label> <command...>: the binary's last line, or stop with a hint
  local label=$1 line; shift
  line=$("$@" 2>&1 | tail -1) || true
  case $line in
    *"best "*"/64"*) echo "$line" ;;
    *) echo "run.sh: $label failed: $line" >&2; echo "run.sh: is an NVIDIA GPU visible (nvidia-smi)?" >&2; exit 1 ;;
  esac
}
warm() { PAIR_GPU=1 $P "$1" /dev/null "$2" 2 64 5 > /dev/null 2>&1 || true; $T "$1" /dev/null "$2" 2 64 full 256 1 > /dev/null 2>&1 || true; }
one() {
  local w=$2 b m in; totxt "$1"; b=$(basename "$in" .txt)
  for m in pinch tabi chameleon; do rm -f "out/${b}_$m.json" "out/${b}_$m.png"; done
  warm "$in" "$w"
  local l   # a failed pack stops the script here (an exit inside "echo $(...)" would not)
  l=$(pack PINCH env PAIR_GPU=1 PAIR_REPEAT=3 $P "$in" "out/${b}_pinch.json" "$w" 2 64 5); echo "PINCH      $l"
  l=$(pack TABI $T "$in" "out/${b}_tabi.json" "$w" 2 64 full 256 5); echo "TABI       $l"
  l=$(pack Chameleon $T "$in" "out/${b}_chameleon.json" "$w" 2 64 chameleon 256 5); echo "Chameleon  $l"
  if python3 -c "import numpy, shapely, PIL, matplotlib" 2> /dev/null; then
    for m in PINCH TABI Chameleon; do
      echo "check $(python3 tools/validate.py tabi "out/${b}_${m,,}.json" "out/${b}_${m,,}.png" "$m" | tail -1)"
    done
    echo "pictures: out/${b}_{pinch,tabi,chameleon}.png"
  else
    echo "(texel-grid check skipped: pip install -r env/requirements.txt)"
  fi
}
case $cmd in
  example) one examples/synthetic_600.txt 512 ;;
  one) one "$a1" "$a2" ;;
  bench)
    raw=out/bench.raw; : > $raw; first=1
    while read -r f n a src; do [ -f "$a2/$f" ] || { echo "run.sh: missing $a2/$f" >&2; exit 1; }; done < "$a1"
    for pass in 1 2; do
      while read -r f n a src; do
        totxt "$a2/$f"; b=$(basename "$in" .txt); w=$((a / 2))
        [ $first = 1 ] && { warm "$in" "$w"; first=0; }
        echo "pass$pass pinch $b $n $w $(PAIR_GPU=1 PAIR_TIMES=1 PAIR_REPEAT=11 $P "$in" /dev/null "$w" 2 64 5 2>&1 | grep -E "^times |best [0-9]+/" | tr "\n" " ")" >> $raw
        echo "pass$pass tabi $b $n $w $(TABI_TIMES=1 $T "$in" /dev/null "$w" 2 64 full 256 11 2>&1 | grep -E "^times |best [0-9]+/" | tr "\n" " ")" >> $raw
      done < "$a1"
    done
    python3 tools/summary.py $raw ;;
esac
