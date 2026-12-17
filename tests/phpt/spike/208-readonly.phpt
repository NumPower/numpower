--TEST--
numpower spike: compound assignment on a readonly property fails and changes nothing; the guard for magic and dynamic properties
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#compound-assignment
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

final class Fixed
{
    public function __construct(public readonly NDArray $ro, public readonly mixed $any = null)
    {
    }

    /** Even the class itself cannot modify a readonly property that holds a value. */
    public function addInside(NDArray $b): void
    {
        $this->ro += $b;
    }
}

/** Serves one property through __get and __set. */
final class Magic
{
    public array $store = [];
    public array $log = [];

    public function __get(string $name): mixed
    {
        $this->log[] = 'get ' . $name;
        return $this->store[$name] ?? null;
    }

    public function __set(string $name, mixed $value): void
    {
        $this->log[] = 'set ' . $name . ' ' . (is_object($value) ? 'object' : var_export($value, true));
        $this->store[$name] = $value;
    }
}

/** A declared property that is unset falls back to __get and __set. */
final class Fallback
{
    public $slot;
    public array $log = [];

    public function __construct(NDArray $x)
    {
        $this->slot = $x;
    }

    public function __get(string $name): mixed
    {
        $this->log[] = 'get ' . $name;
        return new NDArray([5, 5, 5]);
    }

    public function __set(string $name, mixed $value): void
    {
        $this->log[] = 'set ' . $name . ' ' . $value;
        $this->$name = $value;
    }
}

/**
 * Names a static property and serves the same name through __get and __set when it is used through an instance.
 * The engine treats such a name as a dynamic one, so __get and __set decide; this __set refuses every value.
 */
final class StaticMagic
{
    public static $s = null;
    public array $store = [];
    public array $log = [];

    public function __construct(NDArray $x)
    {
        $this->store['s'] = $x;
    }

    public function __get(string $name): mixed
    {
        $this->log[] = 'get ' . $name;
        return $this->store[$name] ?? null;
    }

    public function __set(string $name, mixed $value): void
    {
        $this->log[] = 'set ' . $name . ' refused';
    }
}

/** The same static name, but __set stores the value as a dynamic property of that name. */
#[\AllowDynamicProperties]
final class StaticDynamic
{
    public static $s = null;
    public array $log = [];

    public function __get(string $name): mixed
    {
        $this->log[] = 'get ' . $name;
        return null;
    }

    public function __set(string $name, mixed $value): void
    {
        $this->log[] = 'set ' . $name;
        $this->$name = $value;
    }
}

/** The array and whether it is still the object with this id. */
function ro_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' REBOUND');
}

function check_readonly(): void
{
    $b = new NDArray([2, 4, 5]);
    $a = new NDArray([7, 8, 9]);
    $id = spl_object_id($a);
    $o = new Fixed($a);

    echo "--- every operator on a readonly property: the engine throws, the array is untouched\n";
    foreach ([
        '+=' => function (Fixed $o, $y) { $o->ro += $y; },
        '-=' => function (Fixed $o, $y) { $o->ro -= $y; },
        '*=' => function (Fixed $o, $y) { $o->ro *= $y; },
        '/=' => function (Fixed $o, $y) { $o->ro /= $y; },
        '%=' => function (Fixed $o, $y) { $o->ro %= $y; },
        '**=' => function (Fixed $o, $y) { $o->ro **= $y; },
    ] as $symbol => $apply) {
        echo str_pad($symbol, 4), ops_t_msg(fn() => $apply($o, $b)), ' | ', ops_t_msg(fn() => $apply($o, 2)), ' | ',
            ro_line($o->ro, $id), "\n";
    }
    echo ops_t_msg(fn() => $o->addInside($b)), ' | ', ro_line($o->ro, $id), "\n";
    echo ops_t_msg(function () use ($o, $b) {
        $name = 'ro';
        $o->$name += $b;
    }), ' | ', ro_line($o->ro, $id), "\n";
    echo ops_t_msg(function () use ($o, $b) {
        $o->ro = $b;
    }), ' | ', ro_line($o->ro, $id), "\n";
    echo ops_t_msg(function () use ($o, $b) {
        $o->ro <<= 1;
    }), ' | ', ro_line($o->ro, $id), "\n";
    $before = ops_t_live();
    echo ops_t_msg(function () use ($o, $b) {
        $o->ro += $b;
    }), ' | objects: ', ops_t_live() - $before, "\n";

    echo "--- the documented way to update such an array in place: its elements\n";
    $o->ro[0] += 1;
    $o->ro[1] *= 2;
    $o->ro[-1] -= 0.5;
    echo ro_line($o->ro, $id), "\n";
    echo ops_t_msg(function () use ($o) {
        $o->ro['0'] += 1;
    }), ' | ', ro_line($o->ro, $id), "\n";
    echo ops_t_msg(function () use ($o) {
        $o->ro[7] += 1;
    }), ' | ', ro_line($o->ro, $id), "\n";

    echo "--- a readonly property holds only the handle: a copy of it is not protected\n";
    $copy = $o->ro;
    $copy += 100;
    echo ro_line($o->ro, $id), "\n";
    unset($copy);

    echo "--- a readonly property that holds a number or a list\n";
    $n = new Fixed($b, 5);
    echo ops_t_msg(function () use ($n, $b) {
        $n->any += $b;
    }), ' ', var_export($n->any, true), "\n";
    $l = new Fixed($b, [1, 2]);
    echo ops_t_run(function () use ($l) {
        $l->any[] = 3;
    }), ' ', json_encode($l->any), "\n";

    echo "--- a class that serves the property through __get and __set: the new array goes to __set\n";
    $m = new Magic();
    $x = new NDArray([1, 2, 3]);
    $xid = spl_object_id($x);
    $m->store['v'] = $x;
    $m->v += $b;
    echo json_encode($m->log), ' ', ro_line($x, $xid), ' ', ro_line($m->store['v'], $xid), "\n";
    $m->log = [];
    $name = 'v';
    $m->$name *= 2;
    echo json_encode($m->log), ' ', ro_line($x, $xid), "\n";
    $m->log = [];
    $m->missing = 1.5;
    $m->missing += $b;
    echo json_encode($m->log), ' ', $m->store['missing'], "\n";

    echo "--- a declared property that was unset is served by the magic methods\n";
    $f = new Fallback(new NDArray([1, 2, 3]));
    $held = $f->slot;
    $hid = spl_object_id($held);
    $f->slot += $b;
    echo ro_line($f->slot, $hid), ' ', json_encode($f->log), "\n";
    unset($f->slot);
    $f->log = [];
    $f->slot += $b;
    echo $f->slot, ' ', ro_line($held, $hid), ' ', json_encode($f->log), "\n";

    echo "--- a dynamic property stays in place, with a literal name and with a name read at run time\n";
    $d = new stdClass();
    $d->v = new NDArray([1, 2, 3]);
    $did = spl_object_id($d->v);
    $d->v += $b;
    $key = 'v';
    $d->$key *= 2;
    $d->{'v'} -= 1;
    echo ro_line($d->v, $did), "\n";
    $dyn = 'later';
    $d->$dyn = new NDArray([0, 0, 0]);
    $lid = spl_object_id($d->later);
    $d->$dyn += $b;
    echo ro_line($d->later, $lid), "\n";

    echo "--- a declared property whose name is read at run time\n";
    $t = new class {
        public $plain;
        public NDArray $typed;
        private $hidden;

        public function __construct()
        {
            $this->plain = new NDArray([1, 1, 1]);
            $this->typed = new NDArray([2, 2, 2]);
            $this->hidden = new NDArray([3, 3, 3]);
        }

        public function bump(string $name, NDArray $by): void
        {
            $this->$name += $by;
        }

        public function hidden(): NDArray
        {
            return $this->hidden;
        }
    };
    $pid = spl_object_id($t->plain);
    $yid = spl_object_id($t->typed);
    $hidid = spl_object_id($t->hidden());
    $p = 'plain';
    $t->$p += $b;
    $p = 'typed';
    $t->$p += $b;
    $t->bump('hidden', $b);
    echo ro_line($t->plain, $pid), ' ', ro_line($t->typed, $yid), ' ', ro_line($t->hidden(), $hidid), "\n";

    echo "--- a static property named through an instance, served by __get and __set: out of place, __set decides\n";
    $sm = new StaticMagic(new NDArray([1, 2]));
    $held = $sm->store['s'];
    $sid = spl_object_id($held);
    $sm->s += new NDArray([10, 20]);
    echo json_encode($sm->log), ' ', ro_line($held, $sid), ' ', ro_line($sm->store['s'], $sid), "\n";
    $sm->log = [];
    $name = 's';
    $sm->$name *= 3;
    echo json_encode($sm->log), ' ', ro_line($held, $sid), ' ', var_export(StaticMagic::$s, true), "\n";

    echo "--- the same name once a dynamic property of that name exists: in place\n";
    $sd = new StaticDynamic();
    $dyn = new NDArray([1, 2]);
    $dynId = spl_object_id($dyn);
    $sd->s = $dyn;
    echo json_encode($sd->log), ' ';
    $sd->log = [];
    $sd->s += new NDArray([10, 20]);
    $name = 's';
    $sd->$name *= 2;
    echo json_encode($sd->log), ' ', ro_line($dyn, $dynId), ' ', ro_line($sd->s, $dynId), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($b) {
        $o = new Fixed(new NDArray([1, 2, 3]));
        try {
            $o->ro += $b;
        } catch (\Error $e) {
        }
        $m = new Magic();
        $m->store['v'] = new NDArray([1, 2, 3]);
        $m->v += $b;
        $o->ro[0] += 1;
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $o = new Fixed(new NDArray([0, 0, 0]));
    $oid = spl_object_id($o->ro);
    $m = new Magic();
    $m->store['v'] = new NDArray([0, 0, 0]);
    $sm = new StaticMagic(new NDArray([1, 2]));
    $smid = spl_object_id($sm->store['s']);
    $pair = new NDArray([10, 20]);
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        try {
            $o->ro += $b;
        } catch (\Error $e) {
            $caught++;
        }
        $o->ro[1] += 1;
        $m->v += $b;
        $sm->s += $pair;
    }
    echo $caught, ' ', ro_line($o->ro, $oid), ' ', $m->store['v'], ' ', count($m->log), "\n";
    echo ro_line($sm->store['s'], $smid), ' ', count($sm->log), "\n";
}

check_readonly();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- every operator on a readonly property: the engine throws, the array is untouched
+=  Error: Cannot modify readonly property Fixed::$ro | Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
-=  Error: Cannot modify readonly property Fixed::$ro | Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
*=  Error: Cannot modify readonly property Fixed::$ro | Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
/=  Error: Cannot modify readonly property Fixed::$ro | Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
%=  Error: Cannot modify readonly property Fixed::$ro | Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
**= Error: Cannot modify readonly property Fixed::$ro | Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
Error: Cannot modify readonly property Fixed::$ro | [7, 8, 9] same
TypeError: operator << is not supported for float64 arrays | [7, 8, 9] same
Error: Cannot modify readonly property Fixed::$ro | objects: 0
--- the documented way to update such an array in place: its elements
[8, 16, 8.5] same
Error: Cannot use object of type NumPower\NDArray as array | [8, 16, 8.5] same
Error: Cannot use object of type NumPower\NDArray as array | [8, 16, 8.5] same
--- a readonly property holds only the handle: a copy of it is not protected
[108, 116, 108.5] same
--- a readonly property that holds a number or a list
Error: Cannot modify readonly property Fixed::$any 5
Error [1,2]
--- a class that serves the property through __get and __set: the new array goes to __set
["get v","set v object"] [1, 2, 3] same [3, 6, 8] REBOUND
["get v","set v object"] [1, 2, 3] same
["set missing 1.5","get missing","set missing object"] [3.5, 5.5, 6.5]
--- a declared property that was unset is served by the magic methods
[3, 6, 8] same []
[7, 9, 10] [3, 6, 8] same ["get slot","set slot [7, 9, 10]"]
--- a dynamic property stays in place, with a literal name and with a name read at run time
[5, 11, 15] same
[2, 4, 5] same
--- a declared property whose name is read at run time
[3, 5, 6] same [4, 6, 7] same [5, 7, 8] same
--- a static property named through an instance, served by __get and __set: out of place, __set decides
["get s","set s refused"] [1, 2] same [1, 2] same
["get s","set s refused"] [1, 2] same NULL
--- the same name once a dynamic property of that name exists: in place
["set s"] [] [22, 44] same [22, 44] same
--- leaks
0
300 [0, 300, 0] same [600, 1200, 1500] 600
[1, 2] same 600
int(0)
