<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#analyser-extensions
 * References: none
 */

/*
 * Input for the static-analyser gate (PHPStan level max, Psalm error level 1). The file is
 * analysed only, never executed: the spike array rejects the shift and bitwise operators.
 * It uses every operator the analyser extensions describe, with an NDArray, an int and a
 * float on each side. It compares no NDArray for equality: comparisons are not part of the
 * analysable API.
 */

declare(strict_types=1);

namespace NumPowerSample;

use NumPower\NDArray;

use function NumPower\Debug\liveObjects;

/**
 * Every binary operator with an NDArray, an int and a float on either side.
 *
 * @return list<NDArray>
 */
function binary_operators(NDArray $a, NDArray $b, int $i, float $f): array
{
    return [
        $a + $b, $a + $i, $a + $f, $i + $a, $f + $a,
        $a - $b, $a - $i, $a - $f, $i - $a, $f - $a,
        $a * $b, $a * $i, $a * $f, $i * $a, $f * $a,
        $a / $b, $a / $i, $a / $f, $i / $a, $f / $a,
        $a % $b, $a % $i, $a % $f, $i % $a, $f % $a,
        $a ** $b, $a ** $i, $a ** $f, $i ** $a, $f ** $a,
        $a << $b, $a << $i, $a << $f, $i << $a, $f << $a,
        $a >> $b, $a >> $i, $a >> $f, $i >> $a, $f >> $a,
        $a & $b, $a & $i, $a & $f, $i & $a, $f & $a,
        $a | $b, $a | $i, $a | $f, $i | $a, $f | $a,
        $a ^ $b, $a ^ $i, $a ^ $f, $i ^ $a, $f ^ $a,
    ];
}

/**
 * The same operators when one operand is typed NDArray|int|float.
 *
 * @return list<NDArray>
 */
function mixed_operand(NDArray $a, NDArray|int|float $x): array
{
    return [
        $a + $x, $x + $a,
        $a - $x, $x - $a,
        $a * $x, $x * $a,
        $a / $x, $x / $a,
        $a % $x, $x % $a,
        $a ** $x, $x ** $a,
        $a << $x, $x << $a,
        $a >> $x, $x >> $a,
        $a & $x, $x & $a,
        $a | $x, $x | $a,
        $a ^ $x, $x ^ $a,
    ];
}

/** Every compound assignment, with an NDArray, an int and a float on the right. */
function compound_assignments(NDArray $a, NDArray $b, int $i, float $f): NDArray
{
    $a += $b;
    $a -= $i;
    $a *= $f;
    $a /= $b;
    $a %= $i;
    $a **= $f;
    $a <<= $i;
    $a >>= $b;
    $a &= $i;
    $a |= $b;
    $a ^= $f;

    return $a;
}

/** Compound assignment with an int or a float on the left rebinds the variable to an NDArray. */
function scalar_compound_assignments(NDArray $a, int $i, float $f): NDArray
{
    $left = $i;
    $left += $a;
    $left -= $a;
    $left *= $a;

    $right = $f;
    $right /= $a;
    $right **= $a;

    return $left + $right;
}

/** Reading an array through the standard interfaces. */
function reads(NDArray $a): int
{
    $total = count($a);
    $total += count($a->toArray());

    $text = (string) $a;
    $total += strlen($text);

    $total += is_float($a[0]) ? 1 : 0;
    $total += isset($a[1]) ? 1 : 0;

    /**
     * @var int $key
     * @var float $element
     */
    foreach ($a as $key => $element) {
        $total += $key + (int) $element;
    }

    $first = $a->toArray()[0] ?? 0.0;
    $total += (int) $first;

    return $total + liveObjects();
}
