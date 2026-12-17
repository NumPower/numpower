<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * The classes of property_kinds.php that need PHP 8.4 syntax (asymmetric visibility and property hooks).
 * Included only on 8.4 and later.
 */

declare(strict_types=1);

use NumPower\NDArray;

final class PropertyKinds84
{
    /** Writable inside the class only. */
    public private(set) NDArray $asym;

    /** A hook pair over a backing property: get returns the stored array, set stores what it receives. */
    private NDArray $store;
    public NDArray $hooked {
        get => $this->store;
        set => $this->store = $value;
    }

    /** A property with a set hook only: the value is stored as it is, and reads go to the storage. */
    public NDArray $setonly {
        set => $value;
    }

    public function __construct(NDArray $value)
    {
        $this->asym = $value;
        $this->store = clone $value;
        $this->setonly = clone $value;
    }

    /** Compound assignment from inside the class, where the property may be set. */
    public function bump(NDArray $by): void
    {
        $this->asym += $by;
    }

    public function peek(): NDArray
    {
        return $this->store;
    }

    public function peekSetOnly(): NDArray
    {
        return $this->setonly;
    }
}
