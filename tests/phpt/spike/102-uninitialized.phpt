--TEST--
numpower spike: an object that was never initialised (unserialize order) and the unserialize error paths
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

/**
 * Unserialisation runs the __unserialize of an inner object before the one of the object around it.
 * Here the inner object is a Spy that holds a back reference to the NDArray around it, so the Spy sees
 * an NDArray that has not been initialised yet.
 */
final class Spy
{
    public static array $log = [];
    public static bool $construct = false;

    public function __unserialize(array $data): void
    {
        $nd = $data['nd'];
        $probes = [
            'count()' => fn() => count($nd),
            'toArray' => fn() => $nd->toArray(),
            'offsetGet' => fn() => $nd->offsetGet(0),
            'offsetExists' => fn() => $nd->offsetExists(0),
            'offsetSet' => fn() => $nd->offsetSet(0, 1),
            'offsetUnset' => fn() => $nd->offsetUnset(0),
            'getIterator' => fn() => $nd->getIterator(),
            '__toString' => fn() => $nd->__toString(),
            '__serialize' => fn() => $nd->__serialize(),
            'read $a[0]' => fn() => $nd[0],
            'write $a[0]' => function () use ($nd) {
                $nd[0] = 1;
            },
            'foreach' => function () use ($nd) {
                foreach ($nd as $v) {
                }
            },
            'string cast' => fn() => (string) $nd,
            'int cast' => fn() => (int) $nd,
            'float cast' => fn() => (float) $nd,
            'clone' => fn() => clone $nd,
            'read size' => fn() => $nd->size,
            'read shape' => fn() => $nd->shape,
            'compare' => fn() => $nd == 1,
            'serialize()' => fn() => serialize($nd),
        ];
        foreach ($probes as $name => $probe) {
            self::$log[$name] = spike_t_throws($probe);
        }
        // isset, empty, property_exists and the dumps never throw on such an object.
        self::$log['isset $a[0]'] = var_export(isset($nd[0]), true);
        self::$log['empty $a[0]'] = var_export(empty($nd[0]), true);
        self::$log['isset size'] = var_export(isset($nd->size), true);
        self::$log['property_exists size'] = var_export(property_exists($nd, 'size'), true);
        self::$log['json_encode'] = json_encode($nd);
        self::$log['array cast'] = json_encode((array) $nd);
        self::$log['get_object_vars'] = json_encode(get_object_vars($nd));
        self::$log['var_export'] = str_replace("\n", ' ', var_export($nd, true));
        self::$log['print_r'] = str_replace("\n", ' ', print_r($nd, true));
        if (self::$construct) {
            // Initialising it here is legal; the __unserialize of the NDArray itself then has to refuse.
            $nd->__construct([5, 6]);
        }
    }
}

function wire(string $extra = ''): string
{
    $nd = NDArray::class;
    return sprintf('O:%d:"%s":2:{s:4:"data";a:1:{i:0;d:1;}s:3:"spy";O:%d:"Spy":1:{s:2:"nd";r:1;}}',
        strlen($nd), $nd, strlen('Spy'));
}

function show_log(): void
{
    foreach (Spy::$log as $name => $result) {
        echo '  ', $name, ' => ', $result, "\n";
    }
    Spy::$log = [];
}

function check_uninitialized(): void
{
    // The engine adds a warning after a failed cast; with an exception pending the handler is not called.
    $warnings = [];
    set_error_handler(function (int $no, string $str) use (&$warnings): bool {
        $warnings[] = $str;
        return true;
    });

    echo "--- the Spy sees an uninitialised NDArray\n";
    $result = unserialize(wire());
    show_log();
    var_dump($result->toArray());

    echo "--- the Spy initialises it first; the __unserialize of the NDArray refuses\n";
    Spy::$construct = true;
    echo spike_t_throws(fn() => unserialize(wire())), "\n";
    Spy::$construct = false;
    Spy::$log = [];

    echo "--- unserialize error paths\n";
    $cls = NDArray::class;
    $head = 'O:' . strlen($cls) . ':"' . $cls . '":';
    $cases = [
        'no data key' => $head . '0:{}',
        'other key only' => $head . '1:{s:1:"x";i:1;}',
        'data is an int' => $head . '1:{s:4:"data";i:5;}',
        'data is a string' => $head . '1:{s:4:"data";s:1:"a";}',
        'data is not a list' => $head . '1:{s:4:"data";a:1:{i:3;d:1;}}',
        'string key' => $head . '1:{s:4:"data";a:1:{s:1:"k";d:1;}}',
        'bad element' => $head . '1:{s:4:"data";a:2:{i:0;d:1;i:1;s:1:"x";}}',
        'null element' => $head . '1:{s:4:"data";a:1:{i:0;N;}}',
        'ok with extra key' => $head . '2:{s:4:"data";a:2:{i:0;i:3;i:1;d:0.5;}s:1:"x";i:1;}',
        'ok empty' => $head . '1:{s:4:"data";a:0:{}}',
    ];
    foreach ($cases as $label => $payload) {
        $got = null;
        $thrown = spike_t_throws(function () use ($payload, &$got) {
            $got = unserialize($payload);
        });
        echo $label, ': ', $thrown, $got instanceof NDArray ? ' ' . json_encode($got->toArray()) : '', "\n";
    }

    echo "--- direct calls on an initialised object\n";
    $a = new NDArray([1, 2]);
    echo spike_t_throws(fn() => $a->__unserialize(['data' => [9]])), "\n";
    var_dump($a->toArray());

    // Repeated so that the tracing JIT compiles the loop.
    $ok = 0;
    for ($i = 0; $i < 250; $i++) {
        $r = unserialize($head . '1:{s:4:"data";a:1:{i:0;d:' . $i . ';}}');
        $ok += (int) $r[0] === $i ? 1 : 0;
        try {
            unserialize($head . '0:{}');
        } catch (\ValueError $e) {
            $ok++;
        }
    }
    var_dump($ok);

    restore_error_handler();
    echo 'warnings: ', json_encode($warnings), "\n";
}

check_uninitialized();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- the Spy sees an uninitialised NDArray
  count() => Error: NDArray is not initialized
  toArray => Error: NDArray is not initialized
  offsetGet => Error: NDArray is not initialized
  offsetExists => Error: NDArray is not initialized
  offsetSet => Error: NDArray is not initialized
  offsetUnset => Error: NDArray is not initialized
  getIterator => Error: NDArray is not initialized
  __toString => Error: NDArray is not initialized
  __serialize => Error: NDArray is not initialized
  read $a[0] => Error: NDArray is not initialized
  write $a[0] => Error: NDArray is not initialized
  foreach => Error: NDArray is not initialized
  string cast => Error: NDArray is not initialized
  int cast => Error: NDArray is not initialized
  float cast => Error: NDArray is not initialized
  clone => Error: NDArray is not initialized
  read size => Error: NDArray is not initialized
  read shape => Error: NDArray is not initialized
  compare => Error: NDArray is not initialized
  serialize() => Error: NDArray is not initialized
  isset $a[0] => false
  empty $a[0] => true
  isset size => false
  property_exists size => true
  json_encode => {}
  array cast => []
  get_object_vars => []
  var_export => \NumPower\NDArray::__set_state(array( ))
  print_r => NumPower\NDArray Object ( ) 
array(1) {
  [0]=>
  float(1)
}
--- the Spy initialises it first; the __unserialize of the NDArray refuses
Error: NDArray is already initialized
--- unserialize error paths
no data key: ValueError: NumPower\NDArray::__unserialize(): the array has no "data" key
other key only: ValueError: NumPower\NDArray::__unserialize(): the array has no "data" key
data is an int: TypeError: NumPower\NDArray::__unserialize(): "data" must be an array, int given
data is a string: TypeError: NumPower\NDArray::__unserialize(): "data" must be an array, string given
data is not a list: ValueError: NumPower\NDArray::__unserialize(): "data" must be a list
string key: ValueError: NumPower\NDArray::__unserialize(): "data" must be a list
bad element: TypeError: NumPower\NDArray::__unserialize(): element at index 1 must be int|float, string given
null element: TypeError: NumPower\NDArray::__unserialize(): element at index 0 must be int|float, null given
ok with extra key: no exception [3,0.5]
ok empty: no exception []
--- direct calls on an initialised object
Error: NDArray is already initialized
array(2) {
  [0]=>
  float(1)
  [1]=>
  float(2)
}
int(500)
warnings: []
int(0)
