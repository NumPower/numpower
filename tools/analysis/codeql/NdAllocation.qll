/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: CodeQL standard library for C and C++ (semmle.code.cpp.models.interfaces.Allocation
 *             and Deallocation, as shipped in codeql/cpp-all 12.4.2); CodeQL documentation
 *             "Customizing library models for C and C++"
 */

/**
 * Models of NumPower's allocator pair for CodeQL:
 *
 *   void *nd_platform_aligned_alloc(size_t size, size_t align)   parameter 0 is the size
 *   void nd_platform_aligned_free(void *p)                       parameter 0 is the block freed
 *
 * Which mechanism: codeql/cpp-all 12.4.2 documents two.
 *
 *  1. A QL class that extends `AllocationFunction` or `DeallocationFunction` (the interface files
 *     describe it). That is what this file does. Such a class takes effect only in queries that
 *     import this module, so it serves the custom queries of this pack; later phases import it
 *     from the ownership queries.
 *  2. The data-extension predicates `allocationFunctionModel` and `deallocationFunctionModel`
 *     (extensible predicates of the same library). Rows that a model pack adds to them reach every
 *     query that uses the library, the stock use-after-free, double-free and never-freed queries
 *     among them. That is the mechanism for the stock queries; it needs a pack of its own (an
 *     extension pack must be a library pack without dependencies, so it cannot be this query
 *     pack) that the analysis is told about with --model-packs. Its rows are the two functions
 *     below:
 *       allocation:   ["", "", False, "nd_platform_aligned_alloc", "0", "", "", True]
 *       deallocation: ["", "", False, "nd_platform_aligned_free", "0"]
 *
 * Keep both in step: a function that is modelled here and not in the model pack is invisible to
 * the stock queries.
 */

import cpp
import semmle.code.cpp.models.interfaces.Allocation
import semmle.code.cpp.models.interfaces.Deallocation

/** `nd_platform_aligned_alloc(size, align)`: a block that `nd_platform_aligned_free` releases. */
class NdPlatformAlignedAlloc extends AllocationFunction {
  NdPlatformAlignedAlloc() { this.hasGlobalName("nd_platform_aligned_alloc") }

  override int getSizeArg() { result = 0 }

  override predicate requiresDealloc() { any() }
}

/** `nd_platform_aligned_free(p)`: releases the block `p` (a null pointer is accepted). */
class NdPlatformAlignedFree extends DeallocationFunction {
  NdPlatformAlignedFree() { this.hasGlobalName("nd_platform_aligned_free") }

  override int getFreedArg() { result = 0 }
}
