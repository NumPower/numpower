--TEST--
numpower spike: serialize and unserialize round trip, __serialize, and __set_state through var_export and eval
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function check_serialize(): void
{
    $a = new NDArray([1, 2.5, -3]);
    $e = new NDArray([]);
    $h = new NDArray(range(1, 30));

    echo "--- __serialize\n";
    echo json_encode($a->__serialize()), ' ', json_encode($e->__serialize()), ' ', count($h->__serialize()['data']), "\n";
    echo json_encode(array_keys($a->__serialize())), "\n";

    echo "--- serialize and unserialize\n";
    $s = serialize($a);
    echo $s, "\n";
    echo serialize($e), "\n";
    $back = unserialize($s);
    var_dump($back instanceof NDArray, $back !== $a, $back->toArray() === $a->toArray());
    $hb = unserialize(serialize($h));
    var_dump($hb->toArray() === $h->toArray(), $hb->size);
    $special = unserialize(serialize(new NDArray([NAN, INF, -INF, -0.0, 1e300, 0.1])));
    var_dump($special->toArray());

    echo "--- the same object twice stays one object; a graph with arrays and objects\n";
    $graph = unserialize(serialize(['x' => $a, 'y' => $a, 'z' => [$h]]));
    var_dump($graph['x'] === $graph['y'], $graph['x'] === $a, $graph['z'][0]->size);
    $holder = new stdClass();
    $holder->arr = $a;
    $holder->other = new NDArray([4]);
    $copy = unserialize(serialize($holder));
    echo json_encode($copy->arr->toArray()), ' ', json_encode($copy->other->toArray()), "\n";

    echo "--- __set_state through var_export and eval\n";
    foreach ([$a, $e, $h] as $original) {
        $code = var_export($original, true);
        $restored = eval('return ' . $code . ';');
        var_dump($restored instanceof NDArray, $restored->toArray() === $original->toArray());
    }
    $direct = NDArray::__set_state(['shape' => [2], 'dtype' => 'float64', 'data' => [1.5, 2]]);
    echo json_encode($direct->toArray()), ' ', $direct->size, "\n";
    $minimal = NDArray::__set_state(['data' => []]);
    echo json_encode($minimal->toArray()), "\n";

    echo "--- __set_state refuses bad input and leaves nothing behind\n";
    foreach (['no data' => [], 'data an int' => ['data' => 3], 'data not a list' => ['data' => [1 => 1.0]],
              'bad element' => ['data' => [1, 'a']], 'null element' => ['data' => [null]]] as $label => $state) {
        echo $label, ': ', spike_t_throws(fn() => NDArray::__set_state($state)), "\n";
    }

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        $x = unserialize(serialize(new NDArray([$i, $i * 2, 3])));
        $y = NDArray::__set_state($x->__serialize());
        $sum += $x[1] + $y[0];
        try {
            NDArray::__set_state([]);
        } catch (\ValueError $err) {
            $sum += 1;
        }
    }
    var_dump($sum);
}

check_serialize();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- __serialize
{"data":[1,2.5,-3]} {"data":[]} 30
["data"]
--- serialize and unserialize
O:16:"NumPower\NDArray":1:{s:4:"data";a:3:{i:0;d:1;i:1;d:2.5;i:2;d:-3;}}
O:16:"NumPower\NDArray":1:{s:4:"data";a:0:{}}
bool(true)
bool(true)
bool(true)
bool(true)
int(30)
array(6) {
  [0]=>
  float(NAN)
  [1]=>
  float(INF)
  [2]=>
  float(-INF)
  [3]=>
  float(-0)
  [4]=>
  float(1.0E+300)
  [5]=>
  float(0.1)
}
--- the same object twice stays one object; a graph with arrays and objects
bool(true)
bool(false)
int(30)
[1,2.5,-3] [4]
--- __set_state through var_export and eval
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
[1.5,2] 2
[]
--- __set_state refuses bad input and leaves nothing behind
no data: ValueError: NumPower\NDArray::__set_state(): the array has no "data" key
data an int: TypeError: NumPower\NDArray::__set_state(): "data" must be an array, int given
data not a list: ValueError: NumPower\NDArray::__set_state(): "data" must be a list
bad element: TypeError: NumPower\NDArray::__set_state(): element at index 1 must be int|float, string given
null element: TypeError: NumPower\NDArray::__set_state(): element at index 0 must be int|float, null given
float(134850)
int(0)
