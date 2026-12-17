--TEST--
numpower spike: var_dump, var_export, print_r, json_encode, array cast and get_object_vars show shape, dtype and data
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function check_dump(): void
{
    $a = new NDArray([1, 2.5, -3]);
    $e = new NDArray([]);

    echo "--- var_dump\n";
    var_dump($a);
    var_dump($e);

    echo "--- var_export (trailing blanks removed)\n";
    echo preg_replace('/[ \t]+$/m', '', var_export($a, true)), "\n";
    echo preg_replace('/[ \t]+$/m', '', var_export($e, true)), "\n";

    echo "--- print_r\n";
    print_r($a);
    echo "\n";

    echo "--- json_encode\n";
    echo json_encode($a), ' ', json_encode($e), ' ', json_encode([$a, 'k' => new NDArray([0.5])]), "\n";
    echo json_encode($a, JSON_PRESERVE_ZERO_FRACTION), "\n";
    echo json_encode(new NDArray([NAN]), JSON_PARTIAL_OUTPUT_ON_ERROR), ' ', json_last_error_msg(), "\n";

    echo "--- array cast and get_object_vars\n";
    echo json_encode((array) $a), ' ', json_encode((array) $e), "\n";
    // get_object_vars() asks the handler (a purpose of its own since 8.4), so it shows what the array cast shows.
    foreach ([$a, $e] as $object) {
        $want = json_encode((array) $object);
        echo 'get_object_vars: ', json_encode(get_object_vars($object)) === $want ? 'as documented' : 'DIFFERENT', "\n";
    }
    var_dump(array_keys((array) $a));

    echo "--- heap array\n";
    $h = new NDArray(range(1, 12));
    echo json_encode($h), "\n";
    echo count(((array) $h)['data']), "\n";

    echo "--- the dump is a copy: changing it changes nothing\n";
    $copy = (array) $a;
    $copy['data'][0] = 99.0;
    echo json_encode($a->toArray()), "\n";

    echo "--- nesting and repeats\n";
    $nested = ['first' => $a, 'second' => $a, 'list' => [$e]];
    var_dump($nested);
    echo json_encode($nested), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $len = 0;
    for ($i = 0; $i < 300; $i++) {
        $len += strlen(json_encode($a)) + count((array) $a);
        ob_start();
        var_dump($a);
        $len += strlen(ob_get_clean());
    }
    var_dump($len);
}

check_dump();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECTF--
--- var_dump
object(NumPower\NDArray)#%d (3) {
  ["shape"]=>
  array(1) {
    [0]=>
    int(3)
  }
  ["dtype"]=>
  string(7) "float64"
  ["data"]=>
  array(3) {
    [0]=>
    float(1)
    [1]=>
    float(2.5)
    [2]=>
    float(-3)
  }
}
object(NumPower\NDArray)#%d (3) {
  ["shape"]=>
  array(1) {
    [0]=>
    int(0)
  }
  ["dtype"]=>
  string(7) "float64"
  ["data"]=>
  array(0) {
  }
}
--- var_export (trailing blanks removed)
\NumPower\NDArray::__set_state(array(
   'shape' =>
  array (
    0 => 3,
  ),
   'dtype' => 'float64',
   'data' =>
  array (
    0 => 1.0,
    1 => 2.5,
    2 => -3.0,
  ),
))
\NumPower\NDArray::__set_state(array(
   'shape' =>
  array (
    0 => 0,
  ),
   'dtype' => 'float64',
   'data' =>
  array (
  ),
))
--- print_r
NumPower\NDArray Object
(
    [shape] => Array
        (
            [0] => 3
        )

    [dtype] => float64
    [data] => Array
        (
            [0] => 1
            [1] => 2.5
            [2] => -3
        )

)

--- json_encode
{"shape":[3],"dtype":"float64","data":[1,2.5,-3]} {"shape":[0],"dtype":"float64","data":[]} {"0":{"shape":[3],"dtype":"float64","data":[1,2.5,-3]},"k":{"shape":[1],"dtype":"float64","data":[0.5]}}
{"shape":[3],"dtype":"float64","data":[1.0,2.5,-3.0]}
{"shape":[1],"dtype":"float64","data":[0]} Inf and NaN cannot be JSON encoded
--- array cast and get_object_vars
{"shape":[3],"dtype":"float64","data":[1,2.5,-3]} {"shape":[0],"dtype":"float64","data":[]}
get_object_vars: as documented
get_object_vars: as documented
array(3) {
  [0]=>
  string(5) "shape"
  [1]=>
  string(5) "dtype"
  [2]=>
  string(4) "data"
}
--- heap array
{"shape":[12],"dtype":"float64","data":[1,2,3,4,5,6,7,8,9,10,11,12]}
12
--- the dump is a copy: changing it changes nothing
[1,2.5,-3]
--- nesting and repeats
array(3) {
  ["first"]=>
  object(NumPower\NDArray)#%d (3) {
    ["shape"]=>
    array(1) {
      [0]=>
      int(3)
    }
    ["dtype"]=>
    string(7) "float64"
    ["data"]=>
    array(3) {
      [0]=>
      float(1)
      [1]=>
      float(2.5)
      [2]=>
      float(-3)
    }
  }
  ["second"]=>
  object(NumPower\NDArray)#%d (3) {
    ["shape"]=>
    array(1) {
      [0]=>
      int(3)
    }
    ["dtype"]=>
    string(7) "float64"
    ["data"]=>
    array(3) {
      [0]=>
      float(1)
      [1]=>
      float(2.5)
      [2]=>
      float(-3)
    }
  }
  ["list"]=>
  array(1) {
    [0]=>
    object(NumPower\NDArray)#%d (3) {
      ["shape"]=>
      array(1) {
        [0]=>
        int(0)
      }
      ["dtype"]=>
      string(7) "float64"
      ["data"]=>
      array(0) {
      }
    }
  }
}
{"first":{"shape":[3],"dtype":"float64","data":[1,2.5,-3]},"second":{"shape":[3],"dtype":"float64","data":[1,2.5,-3]},"list":[{"shape":[0],"dtype":"float64","data":[]}]}
int(83100)
int(0)
