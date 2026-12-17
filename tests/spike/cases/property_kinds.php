<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * Compound assignment on a readonly property, an asymmetric-visibility property (8.4+) and a hooked property
 * (8.4+), next to an ordinary typed property. For each: did do_operation run, which opline did it see, did the
 * array that it was given change, and what did the engine throw. Open check S15.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('property_kinds');

final class PropertyKinds
{
    public NDArray $typed;
    public readonly NDArray $ro;

    public function __construct(NDArray $value)
    {
        $this->typed = $value;
        $this->ro = clone $value;
    }
}

if (PHP_VERSION_ID >= 80400) {
    require __DIR__ . '/property_kinds_84.php';
}

/**
 * Run $operation (which compound-assigns one property) and describe what happened. $watch is the NDArray that the
 * property held before: its values are compared afterwards to tell an in-place update from a new array.
 *
 * @return array<string, mixed>
 */
function property_kinds_run(callable $operation, NDArray $watch): array
{
    $before = $watch->toArray();
    \NumPower\Spike\probeReset();
    $error = null;
    try {
        $operation();
    } catch (\Throwable $e) {
        $error = get_class($e) . ': ' . $e->getMessage();
    }
    $log = \NumPower\Spike\probeLog();
    $row = [];
    foreach ($log as $record) {
        $row[] = [
            'op' => $record['op'],
            'ex_opcode' => $record['ex_opcode'],
            'ex_extended_value' => $record['ex_extended_value'],
            'opline_current' => $record['opline_current'],
            'result_is_slot' => $record['result_is_slot'],
        ];
    }
    return [
        'ran' => count($log),
        'records' => $row,
        'op1_mutated' => $watch->toArray() !== $before,
        'exception' => $error,
    ];
}

/** Every scenario for one operator; the result is printed once, cold and once hot. */
function property_kinds_all(): array
{
    $g = new NDArray([10.0, 20.0]);
    $out = [];

    $o = new PropertyKinds(new NDArray([1.0, 2.0]));
    $out['typed'] = property_kinds_run(function () use ($o, $g): void {
        $o->typed += $g;
    }, $o->typed);
    $out['readonly'] = property_kinds_run(function () use ($o, $g): void {
        $o->ro += $g;
    }, $o->ro);

    if (PHP_VERSION_ID >= 80400) {
        $k = new PropertyKinds84(new NDArray([1.0, 2.0]));
        $out['asymmetric_outside'] = property_kinds_run(function () use ($k, $g): void {
            $k->asym += $g;
        }, $k->asym);
        $out['asymmetric_inside'] = property_kinds_run(function () use ($k, $g): void {
            $k->bump($g);
        }, $k->asym);
        $out['hooked_get_set'] = property_kinds_run(function () use ($k, $g): void {
            $k->hooked += $g;
        }, $k->peek());
        $out['hooked_set_only'] = property_kinds_run(function () use ($k, $g): void {
            $k->setonly += $g;
        }, $k->peekSetOnly());
    }
    return $out;
}

$cold = property_kinds_all();
$hot = [];
for ($i = 0; $i < SP_ITER; $i++) {
    $hot = property_kinds_all();
}
sp_data('property_kinds:cold', $cold);
sp_data('property_kinds:hot', $hot);

sp_finish();
