<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#spike-api
 * References: PHP internals documentation of the stub file format (public)
 */

/**
 * @generate-class-entries
 * @generate-legacy-arginfo 80400
 */

namespace NumPower {
    /**
     * Spike form of the array type: a one-dimensional float64 array
     * (spike, removed when the binding lands).
     *
     * @property-read int $size
     * @property-read list<int> $shape
     * @strict-properties
     */
    final class NDArray implements \ArrayAccess, \IteratorAggregate, \Countable, \Stringable
    {
        /** @param list<int|float> $data */
        public function __construct(array $data) {}

        /** @return list<float> */
        public function toArray(): array {}

        public function count(): int {}

        public function offsetExists(mixed $offset): bool {}

        public function offsetGet(mixed $offset): mixed {}

        public function offsetSet(mixed $offset, mixed $value): void {}

        public function offsetUnset(mixed $offset): void {}

        public function getIterator(): \Iterator {}

        public function __toString(): string {}

        /** @return array{data: list<float>} */
        public function __serialize(): array {}

        /** @param array<string, mixed> $data */
        public function __unserialize(array $data): void {}

        /** @param array<string, mixed> $properties */
        public static function __set_state(array $properties): NDArray {}
    }

    /** Operators an ArithmeticOperand can receive. */
    enum Operator: string
    {
        case Add = '+';
        case Subtract = '-';
        case Multiply = '*';
        case Divide = '/';
        case Modulo = '%';
        case Power = '**';
        case ShiftLeft = '<<';
        case ShiftRight = '>>';
        case BitwiseAnd = '&';
        case BitwiseOr = '|';
        case BitwiseXor = '^';
        case BitwiseNot = '~';
    }

    /**
     * User type that takes part in NumPower operator expressions.
     *
     * PHP's optimiser and JIT describe an overloaded operator by a short list of result types, so operate() may
     * return only those, and NumPower checks every result before it uses it:
     * - for + - * / ** an object, false, an int or a float, but never an int when the other operand is a PHP float;
     * - for % << >> & | ^ an object, false or an int;
     * - for ~ an object or an int;
     * - for ++ and -- (all twelve forms) an object only.
     * The object that operate() returns must be new (nothing else may hold it): return a clone, never $this, a
     * property or $other.
     * Any other result makes the operator throw a \TypeError that names the operator and the type returned.
     */
    abstract class ArithmeticOperand
    {
        abstract public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false;
    }
}

namespace NumPower\Debug {
    /** Number of NumPower array objects alive in this thread. */
    function liveObjects(): int {}
}

namespace NumPower\Spike {
    /** @return array<string, mixed> */
    function engineInfo(): array {}

    function probeReset(): void {}

    /** @return list<array<string, mixed>> */
    function probeLog(): array {}

    /** @return array<string, bool> */
    function userHandlers(): array {}

    /** @return array<string, int> */
    function counters(): array {}
}
