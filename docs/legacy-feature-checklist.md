<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: generated from legacy stub signatures only (legacy/stubs/numpower.stubs.php).
Names, parameter lists, types and the static modifier were extracted after removing every
comment and docblock; no descriptive text from the legacy stub is reproduced here.
Appendix A: method names only, extracted mechanically in P0 from the
PHP_METHOD(NDArray, <name>) lines of legacy/numpower.c (no signatures, code or comments);
a P0 engineering call that the owner may override.
-->

# Legacy feature checklist

This checklist is the only input the new NumPower core takes from the legacy code base. It lists the public API declared in the legacy stub `legacy/stubs/numpower.stubs.php` as names and signatures only. Legacy docblocks, descriptions and examples are deliberately left out, and the behaviour of every entry in the new core is specified in `docs/spec/`, never taken from legacy code. A listing here is not a promise to keep the name or the signature: the new core has no backward compatibility.

The legacy extension registers 150 methods, but its stub declares only 120. The main tables below list the 120 stub entries with their signatures. Appendix A lists the other 30 by name only, so that no legacy feature is lost once legacy files may no longer be read (after P0).

The 120 stub entries are public methods of `final class NDArray` in the global namespace; `static` in the signature column marks static methods. Signatures are copied as declared, including legacy-only conventions such as `NDArray|float|int` return types (the new core returns 0-d arrays instead) and `int $device = NULL` defaults.

The third column maps each name to the new core. Where the new API uses a different name or form, it follows "as".

- `core (Pn)`: the name, or its renamed equivalent, is part of the core-phase API surface. Pn is the core phase that implements it; the PHP entry point itself is bound in P7 (sub-steps 7a to 7e).
- `roadmap: ...`: not in the core surface; the post-core tier (PX1 to PX7) or roadmap family that covers it.
- `undecided`: no core surface name and no roadmap family covers it yet.

## Creation

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::arange` | `static arange(float\|int $stop, float\|int $start = 0, float\|int $step = 1): NDArray` | core (P4) |
| `NDArray::array` | `static array(array\|float\|int $array): NDArray` | core (P7a), as `np\asarray()` / `new NDArray()` |
| `NDArray::copy` | `static copy(NDArray\|array\|float\|int $a, int $device = NULL): NDArray` | core (P4), as the `copy()` method |
| `NDArray::diag` | `static diag(NDArray\|array $a): NDArray` | roadmap: creation routines |
| `NDArray::full` | `static full(array $shape, float\|int $fill_value): NDArray` | core (P4) |
| `NDArray::identity` | `static identity(int $size): NDArray` | roadmap: creation routines |
| `NDArray::ones` | `static ones(array $shape): NDArray` | core (P4) |
| `NDArray::zeros` | `static zeros(array $shape): NDArray` | core (P4) |

## Random sampling

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::normal` | `static normal(array $size, float $loc = 0.0, float $scale = 1.0): NDArray` | roadmap: random (Philox in PX2) |
| `NDArray::poisson` | `static poisson(array $size, float $lam = 1.0): NDArray` | roadmap: random (Philox in PX2) |
| `NDArray::standard_normal` | `static standard_normal(array $size): NDArray` | roadmap: random (Philox in PX2) |
| `NDArray::uniform` | `static uniform(array $size, float $low = 0.0, float $high = 1.0): NDArray` | roadmap: random (Philox in PX2) |

## Arithmetic

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::add` | `static add(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float\|int` | core (P5) |
| `NDArray::divide` | `static divide(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float\|int` | core (P5) |
| `NDArray::mod` | `static mod(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float\|int` | core (P5), as `np\remainder()` |
| `NDArray::multiply` | `static multiply(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float\|int` | core (P5) |
| `NDArray::negative` | `static negative(NDArray\|array\|float\|int $a): NDArray\|float\|int` | core (P5) |
| `NDArray::positive` | `static positive(NDArray\|array\|float\|int $a): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::pow` | `static pow(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float\|int` | core (P5), as `np\power()` |
| `NDArray::reciprocal` | `static reciprocal(NDArray\|array\|float\|int $a): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::subtract` | `static subtract(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float\|int` | core (P5) |

## Elementwise math

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::abs` | `static abs(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::arccos` | `static arccos(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::arccosh` | `static arccosh(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::arcsin` | `static arcsin(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::arcsinh` | `static arcsinh(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::arctan` | `static arctan(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::arctanh` | `static arctanh(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::ceil` | `static ceil(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::clip` | `static clip(NDArray\|array\|float\|int $array, float $min, float $max): NDArray\|float\|int` | roadmap: PX2 fused composites |
| `NDArray::cos` | `static cos(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::cosh` | `static cosh(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::degrees` | `static degrees(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::exp` | `static exp(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::exp2` | `static exp2(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::expm1` | `static expm1(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::fix` | `static fix(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::floor` | `static floor(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::log` | `static log(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::log10` | `static log10(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::log1p` | `static log1p(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::log2` | `static log2(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::logb` | `static logb(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::radians` | `static radians(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::rint` | `static rint(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::round` | `static round(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::sign` | `static sign(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::sin` | `static sin(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::sinc` | `static sinc(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::sinh` | `static sinh(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::sqrt` | `static sqrt(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::square` | `static square(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::tanh` | `static tanh(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::trunc` | `static trunc(NDArray\|array\|float\|int $array): NDArray\|float\|int` | roadmap: elementwise math (on PX1 vector math) |

## Statistics and reductions

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::argmax` | `static argmax(NDArray\|array $a, ?int $axis, bool $keepdims = false): NDArray` | roadmap: PX1 reductions/statistics |
| `NDArray::argmin` | `static argmin(NDArray\|array $a, ?int $axis, bool $keepdims = false): NDArray` | roadmap: PX1 reductions/statistics |
| `NDArray::average` | `static average(NDArray\|array\|float\|int $array, NDArray\|array\|float\|int\|null $weights = NULL): float\|int` | roadmap: PX1 reductions/statistics |
| `NDArray::max` | `static max(NDArray\|array\|float\|int $a): float\|int` | core (P5) |
| `NDArray::mean` | `static mean(NDArray\|array\|float\|int $a): float\|int` | roadmap: PX1 reductions/statistics |
| `NDArray::median` | `static median(NDArray\|array\|float\|int $a): float\|int` | roadmap: PX1 reductions/statistics |
| `NDArray::min` | `static min(NDArray\|array\|float\|int $a): float\|int` | core (P5) |
| `NDArray::prod` | `static prod(NDArray\|array\|float\|int $a, ?int $axis = NULL): NDArray\|float\|int` | core (P5) |
| `NDArray::quantile` | `static quantile(NDArray\|array\|float\|int $a, float\|int $q): float\|int` | roadmap: PX1 reductions/statistics |
| `NDArray::std` | `static std(NDArray\|array\|float\|int $a): float\|int` | roadmap: PX1 reductions/statistics |
| `NDArray::sum` | `static sum(NDArray\|array\|float\|int $a, ?int $axis = NULL): NDArray\|float\|int` | core (P5) |
| `NDArray::variance` | `static variance(NDArray\|array\|float\|int $array): float\|int` | roadmap: PX1 reductions/statistics, as `np\variance()` |

## Linear algebra

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::cholesky` | `static cholesky(NDArray\|array $a): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::cond` | `static cond(NDArray\|array $a): float` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::det` | `static det(NDArray\|array $a): float` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::dot` | `static dot(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::eig` | `static eig(NDArray\|array $a): array` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::inner` | `static inner(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray\|float` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::inv` | `static inv(NDArray\|array $a): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::lstsq` | `static lstsq(NDArray\|array $a, NDArray\|array $b): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::lu` | `static lu(NDArray\|array $a): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::matmul` | `static matmul(NDArray\|array $a, NDArray\|array $b): NDArray` | roadmap: PX3 matmul v1 |
| `NDArray::matrix_rank` | `static matrix_rank(NDArray\|array $a, float $tol = 1e-6): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::norm` | `static norm(NDArray\|array $a, int $order = 2): float` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::outer` | `static outer(NDArray\|array $a, NDArray\|array $b): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::qr` | `static qr(NDArray\|array $a): array` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::solve` | `static solve(NDArray\|array $a, NDArray\|array $b): NDArray` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::svd` | `static svd(NDArray\|array $a): array` | roadmap: linalg (PX3 BLAS/LAPACK loader) |
| `NDArray::trace` | `static trace(NDArray\|array $a): float` | roadmap: linalg (PX3 BLAS/LAPACK loader) |

## Shape and manipulation

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::append` | `static append(NDArray\|array $array, NDArray\|array $values, ?int $axis): NDArray` | roadmap: manipulation |
| `NDArray::atleast_1d` | `static atleast_1d(NDArray\|array\|float\|int $array): NDArray` | roadmap: manipulation |
| `NDArray::atleast_2d` | `static atleast_2d(NDArray\|array\|float\|int $array): NDArray` | roadmap: manipulation |
| `NDArray::atleast_3d` | `static atleast_3d(NDArray\|array\|float\|int $array): NDArray` | roadmap: manipulation |
| `NDArray::column_stack` | `static column_stack(array $arrays): NDArray` | roadmap: manipulation |
| `NDArray::concatenate` | `static concatenate(array $arrays, ?int $axis = 0): NDArray` | roadmap: manipulation |
| `NDArray::dstack` | `static dstack(array $arrays): NDArray` | roadmap: manipulation |
| `NDArray::expand_dims` | `static expand_dims(NDArray\|array\|float\|int $target, int\|array $axis = NULL): NDArray` | core (P4), as the `expandDims()` method |
| `NDArray::flatten` | `static flatten(NDArray\|array\|float\|int $a): NDArray` | core (P4) |
| `NDArray::hstack` | `static hstack(array $arrays): NDArray` | roadmap: manipulation |
| `NDArray::moveaxis` | `static moveaxis(NDArray\|array\|float\|int $a, int\|array $source, int\|array $destination): NDArray` | roadmap: manipulation |
| `NDArray::reshape` | `static reshape(NDArray\|array\|float\|int $target, array $shape): NDArray\|float\|int` | core (P4) |
| `NDArray::rollaxis` | `static rollaxis(NDArray\|array\|float\|int $a, int $axis, int $start = 0): NDArray` | roadmap: manipulation |
| `NDArray::squeeze` | `static squeeze(NDArray\|array $a, int\|array $axis): NDArray\|float` | core (P4) |
| `NDArray::swapaxes` | `static swapaxes(NDArray\|array\|float\|int $a, int $axis1, int $axis2): NDArray` | roadmap: manipulation |
| `NDArray::transpose` | `static transpose(NDArray\|array\|float\|int $a, ?array $axes): NDArray` | core (P4) |
| `NDArray::vstack` | `static vstack(array $arrays): NDArray` | roadmap: manipulation |

## Logic and comparison

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::all` | `static all(NDArray\|array\|float\|int $a): bool` | core (P5) |
| `NDArray::allclose` | `static allclose(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b, float $rtol = 1e-05, float $atol = 1e-08): NDArray` | roadmap: logic |
| `NDArray::equal` | `static equal(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | core (P5) |
| `NDArray::greater` | `static greater(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | core (P5) |
| `NDArray::greater_equal` | `static greater_equal(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | core (P5) |
| `NDArray::less` | `static less(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | core (P5) |
| `NDArray::less_equal` | `static less_equal(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | core (P5) |
| `NDArray::not_equal` | `static not_equal(NDArray\|array\|float\|int $a, NDArray\|array\|float\|int $b): NDArray` | core (P5) |

## Indexing

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::slice` | `slice(...$indices): NDArray\|float` | core (P4), as `offsetGet()` with a subscript string or `np\s()` |

## Signal

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::convolve2d` | `static convolve2d(NDArray\|array $a, NDArray\|array $b, string $mode, string $boundary, float $fill_value = 0.0): NDArray` | roadmap: signal/convolution |

## DNN

The legacy stub declares no entries in this family. The legacy extension registers three DNN methods that the stub omits (`dnn_conv1d_forward`, `dnn_conv2d_forward`, `dnn_conv2d_backward`); they are listed in Appendix A.

## GPU and devices

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::cpu` | `cpu(): void` | roadmap: CUDA backend |
| `NDArray::dumpDevices` | `static dumpDevices(): void` | roadmap: CUDA backend |
| `NDArray::gpu` | `gpu(): void` | roadmap: CUDA backend |
| `NDArray::isGPU` | `isGPU(): bool` | roadmap: CUDA backend |
| `NDArray::setDevice` | `static setDevice(int $deviceId): void` | roadmap: CUDA backend |

## I/O and other

| Legacy name | Signature | New-core phase or roadmap family |
|---|---|---|
| `NDArray::dump` | `dump(): void` | undecided |
| `NDArray::fill` | `fill(float\|int $fill_value): NDArray` | undecided |
| `NDArray::shape` | `shape(): array` | core (P7a), as the read-only property `shape` |
| `NDArray::size` | `size(): int` | core (P7a), as the read-only property `size` |
| `NDArray::toArray` | `toArray(): array` | core (P7a) |

## Count summary

- Stub entries: 120 (111 static, 9 instance), all on `NDArray`. Appendix A adds 30 names, for the 150 methods the legacy extension registers.
- The two tables below count the 120 stub entries; Appendix A has its own count.

| Family | Entries |
|---|---|
| Creation | 8 |
| Random sampling | 4 |
| Arithmetic | 9 |
| Elementwise math | 33 |
| Statistics and reductions | 12 |
| Linear algebra | 17 |
| Shape and manipulation | 17 |
| Logic and comparison | 8 |
| Indexing | 1 |
| Signal | 1 |
| DNN | 0 |
| GPU and devices | 5 |
| I/O and other | 5 |
| **Total** | **120** |

| Mapping | Entries |
|---|---|
| core (P4) | 11 |
| core (P5) | 18 |
| core (P7a) | 4 |
| **Core total** | **33** (of which 8 under a new name or form) |
| roadmap: CUDA backend | 5 |
| roadmap: PX1 reductions/statistics | 8 |
| roadmap: PX2 fused composites | 1 |
| roadmap: PX3 matmul v1 | 1 |
| roadmap: creation routines | 2 |
| roadmap: elementwise math (on PX1 vector math) | 34 |
| roadmap: linalg (PX3 BLAS/LAPACK loader) | 16 |
| roadmap: logic | 1 |
| roadmap: manipulation | 12 |
| roadmap: random (Philox in PX2) | 4 |
| roadmap: signal/convolution | 1 |
| **Roadmap total** | **85** |
| undecided | 2 |
| **Total** | **120** |

## Appendix A: registered by the legacy extension but not declared in the stub

The legacy extension registers these 30 methods on `NDArray`, but the legacy stub does not declare them. They were extracted mechanically in P0 from the `PHP_METHOD(NDArray, <name>)` lines of `legacy/numpower.c`, names only: no signatures, code or comments were taken. Their behaviour in the new core comes from `docs/spec/`, like every other entry. This appendix is a P0 engineering call that the owner may override. If it is overridden, the appendix is deleted and these names are dropped on purpose.

| Legacy name | Family | New-core phase or roadmap family |
|---|---|---|
| `NDArray::__construct` | Creation | core (P7a), as `new NDArray($data, dtype:)` |
| `NDArray::__serialize` | Serialization | core (P4) |
| `NDArray::__unserialize` | Serialization | core (P4) |
| `NDArray::__toString` | Printing | core (P4), the native `__toString()` the new stub declares |
| `NDArray::count` | Object handlers | core (P7a), as the `count()` handler |
| `NDArray::current` | Iteration | core (P7b), as `foreach` iteration |
| `NDArray::key` | Iteration | core (P7b), as `foreach` iteration |
| `NDArray::next` | Iteration | core (P7b), as `foreach` iteration |
| `NDArray::rewind` | Iteration | core (P7b), as `foreach` iteration |
| `NDArray::valid` | Iteration | core (P7b), as `foreach` iteration |
| `NDArray::offsetExists` | Indexing | core (P7b), ArrayAccess |
| `NDArray::offsetGet` | Indexing | core (P7b), ArrayAccess |
| `NDArray::offsetSet` | Indexing | core (P7b), ArrayAccess |
| `NDArray::offsetUnset` | Indexing | core (P7b), ArrayAccess |
| `NDArray::flip` | Shape and manipulation | core (P4) |
| `NDArray::diagonal` | Shape and manipulation | roadmap: manipulation |
| `NDArray::maximum` | Elementwise math | core (P5) |
| `NDArray::minimum` | Elementwise math | core (P5) |
| `NDArray::arctan2` | Elementwise math | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::rsqrt` | Elementwise math | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::tan` | Elementwise math | roadmap: elementwise math (on PX1 vector math) |
| `NDArray::random_binomial` | Random sampling | roadmap: random (Philox in PX2) |
| `NDArray::correlate2d` | Signal | roadmap: signal/convolution |
| `NDArray::dnn_conv1d_forward` | DNN | roadmap: signal/convolution (implicit-GEMM convolution) |
| `NDArray::dnn_conv2d_backward` | DNN | roadmap: signal/convolution (implicit-GEMM convolution) |
| `NDArray::dnn_conv2d_forward` | DNN | roadmap: signal/convolution (implicit-GEMM convolution) |
| `NDArray::load` | I/O | roadmap: `.npy` I/O; the legacy raw-struct format is dropped |
| `NDArray::save` | I/O | roadmap: `.npy` I/O; the legacy raw-struct format is dropped |
| `NDArray::fromImage` | GD interop | roadmap: GD interop |
| `NDArray::toImage` | GD interop | roadmap: GD interop |

| Mapping | Entries |
|---|---|
| core (P4) | 4 |
| core (P5) | 2 |
| core (P7a) | 2 |
| core (P7b) | 9 |
| **Core total** | **17** |
| roadmap: elementwise math (on PX1 vector math) | 3 |
| roadmap: manipulation | 1 |
| roadmap: random (Philox in PX2) | 1 |
| roadmap: signal/convolution | 4 |
| roadmap: `.npy` I/O | 2 |
| roadmap: GD interop | 2 |
| **Roadmap total** | **13** |
| **Total** | **30** |
