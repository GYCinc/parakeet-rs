#!/usr/bin/env bash
# cosmic-dict audit — read-only checks with the toolchain that is already installed.
# No clippy, no installs, no network: every cargo invocation is --offline.
#
# Exit codes: 0 = clean, 1 = regression.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

fail=0
say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# Baselines: these numbers may only go down. Raise only with a written reason.
PROD_UNWRAP_BASELINE=4
IGNORED_RESULT_BASELINE=49

say "tests (daemon, offline)"
if test_out=$(cargo test --offline 2>&1); then
    printf '%s\n' "$test_out" | grep -E '^test result:' || true
else
    printf '%s\n' "$test_out" | tail -5
    echo "FAIL: cargo test"
    fail=1
fi

say "release build (offline)"
if build_out=$(cargo build --release --offline 2>&1); then
    warnings=$(printf '%s\n' "$build_out" | grep -c '^warning:')
    echo "warnings: $warnings"
    [ "$warnings" -eq 0 ] || { echo "FAIL: build warnings"; fail=1; }
else
    printf '%s\n' "$build_out" | tail -5
    echo "FAIL: cargo build --release"
    fail=1
fi

say "panics reachable in production code (unwrap/expect outside #[cfg(test)])"
prod_report=$(python3 - <<'PY'
import glob
total = 0
print(f"{'file':<16}{'unwrap':>8}{'expect':>8}")
for f in sorted(glob.glob('src/*.rs')):
    s = open(f).read()
    i = s.find('#[cfg(test)]')
    prod = s if i < 0 else s[:i]
    u, e = prod.count('.unwrap()'), prod.count('.expect(')
    total += u + e
    print(f"{f[4:]:<16}{u:>8}{e:>8}")
print(f"{'TOTAL':<16}{total:>8}")
PY
)
printf '%s\n' "$prod_report"
prod_total=$(printf '%s\n' "$prod_report" | awk '/^TOTAL/{print $2}')
if [ "${prod_total:-999}" -le "$PROD_UNWRAP_BASELINE" ]; then
    echo "ok: $prod_total <= $PROD_UNWRAP_BASELINE"
else
    echo "FAIL: $prod_total > $PROD_UNWRAP_BASELINE (new panic site)"
    fail=1
fi

say "ignored results (let _ =) in production code"
ignored=$(python3 - <<'PY'
import glob
n = 0
for f in sorted(glob.glob('src/*.rs')):
    s = open(f).read()
    i = s.find('#[cfg(test)]')
    n += (s if i < 0 else s[:i]).count('let _ =')
print(n)
PY
)
echo "ignored results: $ignored (baseline $IGNORED_RESULT_BASELINE)"
if [ "$ignored" -le "$IGNORED_RESULT_BASELINE" ]; then
    echo "ok: not growing"
else
    echo "FAIL: ignored-result count grew"
    fail=1
fi

say "unsafe inventory (production)"
python3 - <<'PY'
import glob
for f in sorted(glob.glob('src/*.rs')):
    s = open(f).read()
    i = s.find('#[cfg(test)]')
    n = (s if i < 0 else s[:i]).count('unsafe ')
    if n:
        print(f"{f[4:]:<16}{n}")
PY

say "suppressed lints / leftover markers"
grep -rn '#\[allow' src/ || echo "  (none)"
grep -rnE 'TODO|FIXME|HACK|XXX' src/ || echo "  (no markers)"

say "duplicate dependency versions"
cargo tree --offline -d 2>/dev/null | grep -E '^[a-z]' || echo "  (none)"

say "dependency policy greps"
for n in ort parakeet-rs wayland-server; do
    printf '%-16s %s\n' "$n" "$(grep -c "name = \"$n\"" Cargo.lock)"
done

say "test map"
for f in src/*.rs; do
    printf '%-16s tests=%s\n' "$(basename "$f")" "$(grep -c '#\[test\]' "$f")"
done

say "runtime"
if systemctl --user is-active --quiet cosmic-dict.service; then
    echo "service: active"
    pid=$(systemctl --user show cosmic-dict.service -p MainPID --value)
    if [ -n "$pid" ] && [ -r "/proc/$pid/status" ]; then
        grep -E '^(VmHWM|VmRSS|RssAnon|RssFile|Threads)' "/proc/$pid/status"
    fi
    ~/.local/bin/cosmic-dict status || { echo "FAIL: daemon status"; fail=1; }
else
    echo "service: not active (skipped status)"
fi

say "applet"
if pkg-config --exists xkbcommon 2>/dev/null; then
    if (cd applet && cargo build --release --offline >/dev/null 2>&1); then
        echo "applet: builds"
    else
        echo "FAIL: applet build (run in applet/ for the error)"
        fail=1
    fi
else
    echo "applet: skipped (libxkbcommon.pc missing; daemon does not need it)"
fi

printf '\n'
if [ "$fail" -eq 0 ]; then
    echo "AUDIT: clean"
else
    echo "AUDIT: FAILURES PRESENT"
fi
exit "$fail"
