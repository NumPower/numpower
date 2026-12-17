<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#analyser-extensions
 * References: Psalm "Authoring plugins" documentation (stub files, registering hooks)
 */

declare(strict_types=1);

namespace NumPower\PsalmPlugin;

use Psalm\Plugin\PluginEntryPointInterface;
use Psalm\Plugin\RegistrationInterface;
use RuntimeException;
use SimpleXMLElement;

/**
 * Entry point of the NumPower Psalm plugin: registers the NumPower stub and the
 * handler that makes arithmetic and bitwise operators on NDArray analyse cleanly.
 */
final class Plugin implements PluginEntryPointInterface
{
    /** Stub of the NumPower classes, relative to the repository root. */
    private const STUB = '/stubs/numpower.stub.php';

    public function __invoke(RegistrationInterface $psalm, ?SimpleXMLElement $config = null): void
    {
        // tools/psalm/src -> repository root
        $stub = dirname(__DIR__, 3) . self::STUB;
        if (!is_file($stub)) {
            throw new RuntimeException('NumPower Psalm plugin: stub file not found: ' . $stub);
        }

        // Psalm registers hooks only for classes that are already loaded.
        require_once __DIR__ . '/NdArrayBinaryOpHandler.php';

        $psalm->addStubFile($stub);
        $psalm->registerHooksFromClass(NdArrayBinaryOpHandler::class);
    }
}
