<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#analyser-extensions
 * References: Psalm "Authoring plugins" and "Plugins: type system internals" documentation
 */

declare(strict_types=1);

namespace NumPower\PsalmPlugin;

use PhpParser\Node\Expr;
use PhpParser\Node\Expr\BinaryOp;
use Psalm\Issue\InvalidOperand;
use Psalm\Issue\PossiblyInvalidOperand;
use Psalm\Plugin\EventHandler\AfterExpressionAnalysisInterface;
use Psalm\Plugin\EventHandler\BeforeAddIssueInterface;
use Psalm\Plugin\EventHandler\Event\AfterExpressionAnalysisEvent;
use Psalm\Plugin\EventHandler\Event\BeforeAddIssueEvent;
use Psalm\Type\Atomic\TNamedObject;
use Psalm\Type\Union;

/**
 * Makes `$a + $b` (and the other arithmetic and bitwise operators) valid when an operand
 * is a NumPower\NDArray.
 *
 * Psalm reports the invalid operand while it analyses the binary operation, before it
 * calls the after-expression hook, so two hooks cooperate:
 *
 * - beforeAddIssue drops the InvalidOperand and PossiblyInvalidOperand issues whose
 *   message blames NumPower\NDArray and nothing else;
 * - afterExpressionAnalysis then sets the type of the operation to NumPower\NDArray.
 */
final class NdArrayBinaryOpHandler implements AfterExpressionAnalysisInterface, BeforeAddIssueInterface
{
    private const NDARRAY_CLASS = 'NumPower\NDArray';

    /** Arithmetic and bitwise operations of the spec; comparisons and `.` are not listed. */
    private const OPERATIONS = [
        BinaryOp\Plus::class,
        BinaryOp\Minus::class,
        BinaryOp\Mul::class,
        BinaryOp\Div::class,
        BinaryOp\Mod::class,
        BinaryOp\Pow::class,
        BinaryOp\ShiftLeft::class,
        BinaryOp\ShiftRight::class,
        BinaryOp\BitwiseAnd::class,
        BinaryOp\BitwiseOr::class,
        BinaryOp\BitwiseXor::class,
    ];

    public static function afterExpressionAnalysis(AfterExpressionAnalysisEvent $event): ?bool
    {
        $expr = $event->getExpr();
        if (!$expr instanceof BinaryOp || !self::isArithmeticOrBitwise($expr)) {
            return null;
        }

        $types = $event->getStatementsSource()->getNodeTypeProvider();
        if (!self::containsNdArray($types->getType($expr->left))
            && !self::containsNdArray($types->getType($expr->right))) {
            return null;
        }

        // Keep the data-flow nodes Psalm attached to its own result, so the operands still
        // count as used (unused-variable and unused-parameter detection).
        $result = new Union([new TNamedObject(self::NDARRAY_CLASS)]);
        $psalmResult = $types->getType($expr);
        if ($psalmResult !== null) {
            $result->parent_nodes = $psalmResult->parent_nodes;
        }
        $types->setType($expr, $result);

        return null;
    }

    public static function beforeAddIssue(BeforeAddIssueEvent $event): ?bool
    {
        $issue = $event->getIssue();
        if (!$issue instanceof InvalidOperand && !$issue instanceof PossiblyInvalidOperand) {
            return null;
        }

        // The messages read "... non-numeric type X" or "... non-numeric types X and Y".
        if (preg_match('/non-numeric types? (.+)$/', $issue->message, $match) !== 1) {
            return null;
        }
        foreach (explode(' and ', $match[1]) as $blamed) {
            if (strtolower(trim($blamed)) !== strtolower(self::NDARRAY_CLASS)) {
                return null;
            }
        }

        return false;
    }

    /**
     * Psalm analyses `$a += $b` through a virtual node that extends the parser's class, so
     * the test is instanceof and not an exact class comparison.
     */
    private static function isArithmeticOrBitwise(BinaryOp $expr): bool
    {
        foreach (self::OPERATIONS as $operation) {
            if ($expr instanceof $operation) {
                return true;
            }
        }

        return false;
    }

    private static function containsNdArray(?Union $type): bool
    {
        if ($type === null) {
            return false;
        }
        foreach ($type->getAtomicTypes() as $atomic) {
            if ($atomic instanceof TNamedObject && strtolower($atomic->value) === strtolower(self::NDARRAY_CLASS)) {
                return true;
            }
        }

        return false;
    }
}
