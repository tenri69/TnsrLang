#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== 1. Compiling TnsrLang (-Wall -Wextra -Wpedantic) ==="
clang++ -std=c++17 -O3 -Wall -Wextra -Wpedantic src/*.cpp -o tnsrlang

echo "=== 2. Running Core, v1.2 Language & NN Debugger Tests ==="
./tnsrlang tests/test.tnsr
./tnsrlang tests/test_v12_features.tnsr
./tnsrlang tests/test_bug_dying_relu.tnsr
./tnsrlang --debug-nn tests/test_bug_exploding_nan.tnsr
./tnsrlang --debug-nn tests/test_bug_vanishing.tnsr

echo "=== 3. Verifying AssertHealthy catches NaN injection ==="
set +e
NAN_OUT=$(./tnsrlang --debug-nn tests/test_bug_nan_assert.tnsr 2>&1)
NAN_EXIT=$?
set -e
if [ "$NAN_EXIT" -eq 0 ]; then
    echo "FAIL: test_bug_nan_assert.tnsr should have exited non-zero on NaN!"
    exit 1
fi
echo "$NAN_OUT" | grep -q "NN DEBUGGER ASSERTION FAILED"
echo "PASS: AssertHealthy intercepted NaN corruption and exited safely."

echo "=== 4. Running Examples ==="
./tnsrlang examples/demo_xor.tnsr
./tnsrlang --debug-nn examples/demo_iris.tnsr
./tnsrlang examples/demo_regression.tnsr
./tnsrlang examples/demo_debugger.tnsr
./tnsrlang examples/demo_mnist.tnsr

echo "=== All TnsrLang tests and examples passed! ==="
