--TEST--
numpower spike: unsupported operands and operators raise one clean exception and leak nothing
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

/**
 * Unserialisation runs the __unserialize of an inner object before the one of the object around it. Here the
 * inner object holds a back reference to the NDArray around it and so sees one that is not initialised yet.
 */
final class Peek
{
    public static array $log = [];
    public static ?NDArray $other = null;

    public function __unserialize(array $data): void
    {
        $nd = $data['nd'];
        $other = self::$other;
        self::$log['nd + 1'] = ops_t_msg(fn() => $nd + 1);
        self::$log['1 - nd'] = ops_t_msg(fn() => 1 - $nd);
        self::$log['other * nd'] = ops_t_msg(fn() => $other * $nd);
        self::$log['nd / nd'] = ops_t_msg(fn() => $nd / $nd);
        self::$log['~nd'] = ops_t_msg(fn() => ~$nd);
        self::$log['nd += 1'] = ops_t_msg(function () use ($nd) {
            $nd += 1;
        });
        self::$log['other += nd'] = ops_t_msg(function () use ($other, $nd) {
            $other += $nd;
        });
        self::$log['nd << 1'] = ops_t_msg(fn() => $nd << 1);
    }
}

function wire(): string
{
    $nd = NDArray::class;
    return sprintf('O:%d:"%s":2:{s:4:"data";a:1:{i:0;d:1;}s:3:"spy";O:4:"Peek":1:{s:2:"nd";r:1;}}', strlen($nd), $nd);
}

function check_errors(): void
{
    $a = new NDArray([1, 2, 3]);
    $b = new NDArray([4, 5, 6]);

    echo "--- operands that are not numbers or arrays, on the right and on the left\n";
    $bad = [
        'string' => 'x',
        'numeric string' => '5',
        'bool' => true,
        'null' => null,
        'array' => [1, 2, 3],
        'stdClass' => new stdClass(),
        'closure' => fn() => 1,
    ];
    foreach ($bad as $label => $value) {
        echo str_pad($label, 15), ops_t_msg(fn() => $a + $value), "\n";
        echo str_pad('', 15), ops_t_msg(fn() => $value * $a), "\n";
    }
    foreach (['string' => 'x', 'array' => [1], 'null' => null] as $label => $value) {
        echo str_pad($label, 15), ops_t_msg(fn() => $a % $value), ' | ', ops_t_msg(fn() => $a ** $value), ' | ',
            ops_t_msg(fn() => $a / $value), "\n";
    }

    echo "--- operators that float64 does not support\n";
    echo ops_t_msg(fn() => $a << 1), "\n";
    echo ops_t_msg(fn() => $a >> $b), "\n";
    echo ops_t_msg(fn() => 1 & $a), "\n";
    echo ops_t_msg(fn() => $a | 2.0), "\n";
    echo ops_t_msg(fn() => $a ^ $b), "\n";
    echo ops_t_msg(function () use ($a) {
        $a <<= 1;
    }), ' ', $a, "\n";
    echo ops_t_msg(function () use ($a, $b) {
        $a |= $b;
    }), ' ', $a, "\n";

    echo "--- the bitwise not: the handler reports success after it threw, and the engine adds no second error\n";
    try {
        $x = ~$a;
        echo "not reached\n";
    } catch (\Throwable $e) {
        echo get_class($e), ': ', $e->getMessage(), ' previous: ', var_export($e->getPrevious(), true), "\n";
    }
    echo isset($x) ? 'x was set' : 'x was not set', "\n";
    echo ops_t_msg(function () use ($a) {
        $y = [~$a];
    }), "\n";
    echo ops_t_msg(function () use ($a) {
        foo_not($a);
    }), "\n";

    echo "--- . and xor leave the operation to the conversions\n";
    echo $a . 'x', ' ', 'x' . $a, ' ', $a . $b, ' ', "<$a>", ' ', 1 . $a, "\n";
    echo ops_t_msg(fn() => $a xor $b), "\n";
    echo ops_t_msg(fn() => $a xor true), "\n";
    echo ops_t_msg(fn() => false xor $a), "\n";

    echo "--- an array that was never constructed (seen from inside its own unserialisation)\n";
    Peek::$other = $a;
    unserialize(wire());
    foreach (Peek::$log as $what => $message) {
        echo str_pad($what, 12), $message, "\n";
    }
    Peek::$log = [];
    Peek::$other = null;
    echo $a, "\n";

    echo "--- an operand expression that throws: the operator never runs\n";
    echo ops_t_msg(fn() => $a + throw new LogicException('boom')), "\n";
    echo ops_t_msg(fn() => ($a * 2) + (throw new LogicException('later'))), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($a, $b, $bad) {
        foreach ($bad as $value) {
            try {
                $a + $value;
            } catch (\TypeError $e) {
            }
            try {
                $value - $a;
            } catch (\TypeError $e) {
            }
            try {
                $c = $a; $c *= $value;
            } catch (\TypeError $e) {
            }
        }
        try {
            $a << $b;
        } catch (\TypeError $e) {
        }
        try {
            ~$a;
        } catch (\TypeError $e) {
        }
        try {
            $a + new NDArray([1, 2]);
        } catch (\ValueError $e) {
        }
        try {
            $a xor $b;
        } catch (\ValueError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        try {
            $r = $a + 'x';
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $r = ~$a;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $r = $a << 2;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $r = [] + $a;
        } catch (\TypeError $e) {
            $caught++;
        }
        $c = $a;
        try {
            $c -= null;
        } catch (\TypeError $e) {
            $caught++;
        }
    }
    echo $caught, ' ', $a, "\n";
}

function foo_not(NDArray $v): array
{
    return [~$v, 1];
}

check_errors();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- operands that are not numbers or arrays, on the right and on the left
string         TypeError: cannot apply + to NumPower\NDArray and string
               TypeError: cannot apply * to string and NumPower\NDArray
numeric string TypeError: cannot apply + to NumPower\NDArray and string
               TypeError: cannot apply * to string and NumPower\NDArray
bool           TypeError: cannot apply + to NumPower\NDArray and bool
               TypeError: cannot apply * to bool and NumPower\NDArray
null           TypeError: cannot apply + to NumPower\NDArray and null
               TypeError: cannot apply * to null and NumPower\NDArray
array          TypeError: cannot apply + to NumPower\NDArray and array
               TypeError: cannot apply * to array and NumPower\NDArray
stdClass       TypeError: cannot apply + to NumPower\NDArray and stdClass
               TypeError: cannot apply * to stdClass and NumPower\NDArray
closure        TypeError: cannot apply + to NumPower\NDArray and Closure
               TypeError: cannot apply * to Closure and NumPower\NDArray
string         TypeError: cannot apply % to NumPower\NDArray and string | TypeError: cannot apply ** to NumPower\NDArray and string | TypeError: cannot apply / to NumPower\NDArray and string
array          TypeError: cannot apply % to NumPower\NDArray and array | TypeError: cannot apply ** to NumPower\NDArray and array | TypeError: cannot apply / to NumPower\NDArray and array
null           TypeError: cannot apply % to NumPower\NDArray and null | TypeError: cannot apply ** to NumPower\NDArray and null | TypeError: cannot apply / to NumPower\NDArray and null
--- operators that float64 does not support
TypeError: operator << is not supported for float64 arrays
TypeError: operator >> is not supported for float64 arrays
TypeError: operator & is not supported for float64 arrays
TypeError: operator | is not supported for float64 arrays
TypeError: operator ^ is not supported for float64 arrays
TypeError: operator << is not supported for float64 arrays [1, 2, 3]
TypeError: operator | is not supported for float64 arrays [1, 2, 3]
--- the bitwise not: the handler reports success after it threw, and the engine adds no second error
TypeError: operator ~ is not supported for float64 arrays previous: NULL
x was not set
TypeError: operator ~ is not supported for float64 arrays
TypeError: operator ~ is not supported for float64 arrays
--- . and xor leave the operation to the conversions
[1, 2, 3]x x[1, 2, 3] [1, 2, 3][4, 5, 6] <[1, 2, 3]> 1[1, 2, 3]
ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
--- an array that was never constructed (seen from inside its own unserialisation)
nd + 1      Error: NDArray is not initialized
1 - nd      Error: NDArray is not initialized
other * nd  Error: NDArray is not initialized
nd / nd     Error: NDArray is not initialized
~nd         Error: NDArray is not initialized
nd += 1     Error: NDArray is not initialized
other += nd Error: NDArray is not initialized
nd << 1     Error: NDArray is not initialized
[1, 2, 3]
--- an operand expression that throws: the operator never runs
LogicException: boom
LogicException: later
--- leaks
0
1500 [1, 2, 3]
int(0)
