<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#compound-assignment
 * References: none
 */

/*
 * Classes of 208-readonly-84.phpt. The syntax needs PHP 8.4 (asymmetric visibility, property hooks), which every
 * supported PHP has; the classes are kept in a file of their own so that the test file reads as the checks alone.
 */

use NumPower\NDArray;

class Guarded
{
    public NDArray $open;
    public private(set) NDArray $priv;
    public protected(set) NDArray $prot;

    public function __construct(NDArray $x)
    {
        $this->open = $x;
        $this->priv = $x;
        $this->prot = $x;
    }

    public function addPriv(NDArray $b): void
    {
        $this->priv += $b;
    }

    public function addProt(NDArray $b): void
    {
        $this->prot += $b;
    }

    /** A property whose name is read at run time, from inside the class. */
    public function scale(string $name, int $by): void
    {
        $this->$name *= $by;
    }
}

final class Child extends Guarded
{
    public function addFromChild(int $by): void
    {
        $this->prot += $by;
    }
}

/** A hooked property: the set hook receives the new array. */
final class Hooked
{
    public array $log = [];
    private NDArray $raw;

    public NDArray $value {
        get {
            return $this->raw;
        }
        set (NDArray $new) {
            $this->log[] = 'set ' . $new;
            $this->raw = $new;
        }
    }

    public function __construct(NDArray $x)
    {
        $this->raw = $x;
    }
}

/** A set hook that refuses what it is given. */
final class Picky
{
    private NDArray $raw;

    public NDArray $value {
        get {
            return $this->raw;
        }
        set (NDArray $new) {
            throw new DomainException('refused ' . $new);
        }
    }

    public function __construct(NDArray $x)
    {
        $this->raw = $x;
    }
}

/** A virtual property computed from another, and a property that has only a get hook. */
final class Virtual
{
    public NDArray $base;

    public NDArray $doubled {
        get {
            return $this->base * 2;
        }
    }

    public function __construct(NDArray $x)
    {
        $this->base = $x;
    }
}

class Plain
{
    public array $log = [];
    public NDArray $value;

    public function __construct(NDArray $x)
    {
        $this->value = $x;
    }
}

/** A subclass that adds a set hook to a property its parent declares without one. */
final class Sub extends Plain
{
    public NDArray $value {
        set (NDArray $new) {
            $this->log[] = 'sub set ' . $new;
            $this->value = $new;
        }
    }
}
