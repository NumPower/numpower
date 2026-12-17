<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#analyser-extensions
 * References: PHPStan "Developing extensions" documentation (core concepts, type system,
 * reflection, dependency injection configuration); the public interface
 * PHPStan\Type\OperatorTypeSpecifyingExtension
 */

declare(strict_types=1);

namespace NumPower\PhpStan;

use PHPStan\Type\FloatType;
use PHPStan\Type\IntegerType;
use PHPStan\Type\MixedType;
use PHPStan\Type\NeverType;
use PHPStan\Type\ObjectType;
use PHPStan\Type\OperatorTypeSpecifyingExtension;
use PHPStan\Type\Type;
use PHPStan\Type\TypeCombinator;
use PHPStan\Type\UnionType;

/**
 * Tells PHPStan that the arithmetic and bitwise operators are valid on NumPower arrays.
 *
 * Without this extension PHPStan reports every `$a + $b` on an NDArray as an invalid
 * binary operation, because PHP objects have no operator support the analyser can see.
 */
final class NdArrayOperatorExtension implements OperatorTypeSpecifyingExtension
{
    private const NDARRAY_CLASS = 'NumPower\NDArray';

    private const OPERAND_CLASS = 'NumPower\ArithmeticOperand';

    /** Operators the extension answers for; `~` is unary and not part of this interface. */
    private const OPERATORS = ['+', '-', '*', '/', '%', '**', '<<', '>>', '&', '|', '^'];

    public function isOperatorSupported(string $operatorSigil, Type $leftSide, Type $rightSide): bool
    {
        if (!in_array($operatorSigil, self::OPERATORS, true)) {
            return false;
        }

        // A user type deriving from ArithmeticOperand takes any other operand: the engine
        // hands the other side to operate() unchanged.
        if ($this->isArithmeticOperand($leftSide) || $this->isArithmeticOperand($rightSide)) {
            return true;
        }

        // One side must be an NDArray and the other an NDArray, an int or a float.
        $partner = new UnionType([
            new ObjectType(self::NDARRAY_CLASS),
            new IntegerType(),
            new FloatType(),
        ]);

        return ($this->isNdArray($leftSide) && $this->accepts($partner, $rightSide))
            || ($this->isNdArray($rightSide) && $this->accepts($partner, $leftSide));
    }

    public function specifyType(string $operatorSigil, Type $leftSide, Type $rightSide): Type
    {
        // The engine tries the left operand's handler first, so the left ArithmeticOperand
        // (when there is one) is the one whose operate() produces the result.
        if ($this->isArithmeticOperand($leftSide)) {
            return $this->operateReturnType($leftSide);
        }
        if ($this->isArithmeticOperand($rightSide)) {
            return $this->operateReturnType($rightSide);
        }

        return new ObjectType(self::NDARRAY_CLASS);
    }

    private function isNdArray(Type $type): bool
    {
        return $this->accepts(new ObjectType(self::NDARRAY_CLASS), $type);
    }

    private function isArithmeticOperand(Type $type): bool
    {
        return $this->accepts(new ObjectType(self::OPERAND_CLASS), $type);
    }

    /** True when every value of $type is a value of $accepting; `never` does not count. */
    private function accepts(Type $accepting, Type $type): bool
    {
        return !$type instanceof NeverType && $accepting->isSuperTypeOf($type)->yes();
    }

    /** Declared return type of operate() on the given operand type (mixed on ArithmeticOperand itself). */
    private function operateReturnType(Type $operand): Type
    {
        $returnTypes = [];
        foreach ($operand->getObjectClassReflections() as $classReflection) {
            if (!$classReflection->hasNativeMethod('operate')) {
                continue;
            }
            foreach ($classReflection->getNativeMethod('operate')->getVariants() as $variant) {
                $returnTypes[] = $variant->getReturnType();
            }
        }

        return $returnTypes === [] ? new MixedType() : TypeCombinator::union(...$returnTypes);
    }
}
