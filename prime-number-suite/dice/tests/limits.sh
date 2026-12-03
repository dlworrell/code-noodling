#!/bin/sh
# SL-1: non-numeric, out-of-range and oversized --faces, --count and spec
# sizes exit with status 2 instead of aborting or exhausting memory.
. "$(dirname "$0")/common.sh"

expect2() {
  status=0
  "$DICE_CPU" "$@" >/dev/null 2>&1 || status=$?
  [ "$status" -eq 2 ] || fail "dice_cpu $* exited with status $status, expected 2"
}

for value in abc "" 6x 1.5 0x10 99999999999 -1 0 1 1048577 inf NaN; do
  expect2 --faces "$value" --count 1
done
for value in abc "" 5x 0 -3 10000001 2147483648 9223372036854775807; do
  expect2 --count "$value"
done
expect2 --spec 1d1048577 --count 1
expect2 --spec 1d1000000000 --count 1
expect2 --spec 1001d6 --count 1
expect2 --spec 1000d6 --count 100001

out=$("$DICE_CPU" --faces 1048576 --count 3) || fail "--faces 1048576 (the maximum) failed"
out=$("$DICE_CPU" --spec 1000d6 --count 2) || fail "1000d6 (the dice maximum) failed"

echo "PASS: limits"
