dnl SPDX-License-Identifier: MIT
dnl SPDX-FileCopyrightText: 2026 The NumPower contributors
dnl Provenance: original        Spec: docs/spec/build.md#build-options
dnl References: php-src build/php.m4 and scripts/phpize.m4 (BSD-3-Clause, read only; PHP_NEW_EXTENSION,
dnl   PHP_ADD_SOURCES_X, PHP_ADD_BUILD_DIR, PHP_SHARED_MODULE); Autoconf manual (AC_COMPILE_IFELSE, AC_LINK_IFELSE);
dnl   Autoconf Archive AX_CHECK_COMPILE_FLAG (as shipped in php-src build/); GCC, Clang and GNU ld option documentation
dnl
dnl Unix build of the numpower extension (phpize). The same sources and flag sets as config.w32 and CMakeLists.txt.
dnl
dnl Flag variables:
dnl   NUMPOWER_CFLAGS          every translation unit (standard, floating-point policy, build macros, hardening)
dnl   NUMPOWER_CORE_CFLAGS     src/core and src/kernels (core warning set, -fstrict-flex-arrays=3)
dnl   NUMPOWER_BINDING_CFLAGS  src/php and src/php/spike (binding warning set, PHP headers as system headers)
dnl Every optional flag goes through AX_CHECK_COMPILE_FLAG, with -Werror, so that a flag the compiler only warns about
dnl is left out; the older GCC-argument helper of php.m4 is never used because the php.m4 of newer PHP releases no
dnl longer defines it. Link flags go to NUMPOWER_SHARED_LIBADD, never to a CFLAGS variable.
dnl
dnl PHP 8.3 and older are not supported (docs/spec/binding.md#version-gates): configure stops before it probes anything
dnl when the PHP it is configured for is older than 8.4. The version comes from php-config --vernum, which phpize
dnl passes as $PHP_CONFIG; an in-tree build has no php-config and takes PHP_VERSION_ID from the PHP configure script.
dnl The patch-release floors of the 8.4 and 8.5 branches are enforced when the module starts, not here, so that a
dnl build against an older patch release still works (it is then refused at load time).

PHP_ARG_ENABLE([numpower],
  [whether to enable numpower],
  [AS_HELP_STRING([--enable-numpower],
    [Enable numpower])])

PHP_ARG_ENABLE([numpower-dev],
  [whether to treat warnings on numpower sources as errors],
  [AS_HELP_STRING([--enable-numpower-dev],
    [Add -Werror to numpower sources (never use for shipped builds)])],
  [no],
  [no])

PHP_ARG_ENABLE([numpower-debug],
  [whether to build numpower with ND_DEBUG=1],
  [AS_HELP_STRING([--enable-numpower-debug],
    [Assertions, debug canary, owner-thread token and leaked-object report (ND_DEBUG=1)])],
  [no],
  [no])

PHP_ARG_ENABLE([numpower-hardening],
  [whether to build numpower with compiler hardening],
  [AS_HELP_STRING([--enable-numpower-hardening],
    [ND_HARDENED=1 and the hardening compiler and linker flags])],
  [no],
  [no])

dnl NUMPOWER_FLAG(variable, flag): append flag to variable when the compiler accepts it without a diagnostic.
dnl The probe compiles with -Werror: Clang only warns about a -W option it does not know (-Wunknown-warning-option),
dnl and the AX_CHECK_COMPILE_FLAG that PHP 8.4 ships with phpize (serial 7) does not add -Werror itself, while the one
dnl of PHP 8.5 and later (serial 11) does. The probe unit has a prototype, so no probed warning has anything to report.
AC_DEFUN([NUMPOWER_FLAG], [
  AX_CHECK_COMPILE_FLAG([$2], [$1="[$]$1 $2"], [], [-Werror],
    [AC_LANG_SOURCE([[int nd_probe_unit(void);
int nd_probe_unit(void) { return 0; }]])])
])

dnl NUMPOWER_FLAGS(variable, flags): the same for a blank-separated list, one probe per flag.
AC_DEFUN([NUMPOWER_FLAGS], [
  for numpower_flag in $2; do
    NUMPOWER_FLAG([$1], [$numpower_flag])
  done
])

dnl NUMPOWER_ADD_SOURCES(directory below the source root, sources, flags): objects of a shared module go
dnl into the module's object list, objects of a static extension into the global list.
AC_DEFUN([NUMPOWER_ADD_SOURCES], [
  if test "$ext_shared" = "yes"; then
    PHP_ADD_SOURCES_X([$numpower_src_root/$1], [$2], [$3], [shared_objects_numpower], [yes])
  else
    PHP_ADD_SOURCES_X([$numpower_src_root/$1], [$2], [$3], [PHP_GLOBAL_OBJS])
  fi
])

if test "$PHP_NUMPOWER" != "no"; then

  dnl ---------------------------------------------------------------- PHP version
  numpower_php_id=""
  numpower_php_text=""
  if test -n "$PHP_CONFIG"; then
    numpower_php_id=`$PHP_CONFIG --vernum 2>/dev/null`
    numpower_php_text=`$PHP_CONFIG --version 2>/dev/null`
  fi
  if test -z "$numpower_php_id"; then
    numpower_php_id="$PHP_VERSION_ID"
    numpower_php_text="$PHP_VERSION"
  fi
  case "$numpower_php_id" in
    ''|*[[!0-9]]*)
      AC_MSG_ERROR([numpower could not read the PHP version id (php-config --vernum gave '$numpower_php_id')])
      ;;
  esac
  if test "$numpower_php_id" -lt 80400; then
    AC_MSG_ERROR([numpower needs PHP 8.4.28 or later, but this build is configured for PHP $numpower_php_text: PHP 8.3 and older are not supported])
  fi

  dnl ---------------------------------------------------------------- compiler family
  AC_CACHE_CHECK([whether the C compiler is Clang], [numpower_cv_cc_clang], [
    AC_COMPILE_IFELSE([AC_LANG_PROGRAM([[
#ifndef __clang__
#error not clang
#endif
]], [[]])], [numpower_cv_cc_clang=yes], [numpower_cv_cc_clang=no])
  ])

  dnl ---------------------------------------------------------------- language and floating-point policy
  NUMPOWER_CFLAGS=""
  NUMPOWER_CORE_CFLAGS=""
  NUMPOWER_BINDING_CFLAGS=""
  NUMPOWER_SHARED_LIBADD=""

  AX_CHECK_COMPILE_FLAG([-std=c11],
    [NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -std=c11"],
    [AC_MSG_ERROR([numpower needs a C compiler that accepts -std=c11])])

  dnl Contraction into fused multiply-add must be off on every translation unit (docs/spec/build.md#fp-policy).
  AX_CHECK_COMPILE_FLAG([-ffp-contract=off],
    [NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -ffp-contract=off"],
    [AC_MSG_ERROR([numpower needs a C compiler that accepts -ffp-contract=off (floating-point policy)])])

  dnl ---------------------------------------------------------------- warnings (docs/spec/build.md#warnings)
  numpower_warn_common="-Wall -Wextra -Wconversion -Wsign-conversion -Wdouble-promotion -Wshadow -Wundef -Wvla -Wcast-qual -Wstrict-prototypes -Wmissing-prototypes -Wformat=2 -Wimplicit-fallthrough -Wframe-larger-than=16384 -Werror=implicit -Werror=incompatible-pointer-types -Werror=int-conversion -Werror=return-type -Werror=jump-misses-init"
  numpower_warn_gcc="-Wlogical-op -Wduplicated-cond -Wnull-dereference"
  numpower_warn_clang="-Wthread-safety -Wconditional-uninitialized -Wcast-function-type-strict"

  numpower_warn_set=""
  NUMPOWER_FLAGS([numpower_warn_set], [$numpower_warn_common])
  if test "$numpower_cv_cc_clang" = "yes"; then
    NUMPOWER_FLAGS([numpower_warn_set], [$numpower_warn_clang])
  elif test "$GCC" = "yes"; then
    NUMPOWER_FLAGS([numpower_warn_set], [$numpower_warn_gcc])
  fi

  dnl The binding set is the core set without -Wpedantic: the Zend macros are not written for ISO-pedantic C.
  numpower_warn_pedantic=""
  NUMPOWER_FLAG([numpower_warn_pedantic], [-Wpedantic])
  NUMPOWER_CORE_CFLAGS="$NUMPOWER_CORE_CFLAGS $numpower_warn_pedantic $numpower_warn_set"
  NUMPOWER_BINDING_CFLAGS="$NUMPOWER_BINDING_CFLAGS $numpower_warn_set"

  dnl ---------------------------------------------------------------- options to build macros
  if test "$PHP_NUMPOWER_DEV" = "yes"; then
    NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -Werror"
  fi

  numpower_debug=0
  if test "$PHP_NUMPOWER_DEBUG" = "yes"; then numpower_debug=1; fi
  numpower_hardened=0
  if test "$PHP_NUMPOWER_HARDENING" = "yes"; then numpower_hardened=1; fi
  NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -DND_DEBUG=$numpower_debug -DND_HARDENED=$numpower_hardened -DND_ANALYSIS=0"

  dnl ND_HAVE_ATTR_MALLOC_DEALLOC is 1 only when the compiler takes the attribute silently (-Werror probe).
  AC_CACHE_CHECK([whether the compiler accepts attribute malloc with a deallocator], [numpower_cv_attr_malloc_dealloc], [
    numpower_save_CFLAGS=$CFLAGS
    CFLAGS="$CFLAGS -Werror"
    AC_COMPILE_IFELSE([AC_LANG_SOURCE([[
#include <stdlib.h>
void nd_probe_release(void *p);
void nd_probe_release(void *p) { free(p); }
__attribute__((malloc(nd_probe_release, 1))) void *nd_probe_acquire(void);
void *nd_probe_acquire(void) { return malloc(16); }
]])], [numpower_cv_attr_malloc_dealloc=yes], [numpower_cv_attr_malloc_dealloc=no])
    CFLAGS=$numpower_save_CFLAGS
  ])
  numpower_have_malloc_dealloc=0
  if test "$numpower_cv_attr_malloc_dealloc" = "yes"; then numpower_have_malloc_dealloc=1; fi
  NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -DND_HAVE_ATTR_MALLOC_DEALLOC=$numpower_have_malloc_dealloc"

  dnl ND_HAVE_TSA_C_MEMBERS is 1 only when Clang resolves guarded_by on a C struct member against the object the member
  dnl is reached through (-Werror -Wthread-safety probe); GCC has no such attribute, so the macro stays 0 there.
  numpower_have_tsa_c_members=0
  if test "$numpower_cv_cc_clang" = "yes"; then
    AC_CACHE_CHECK([whether the compiler resolves guarded_by on a C struct member], [numpower_cv_tsa_c_members], [
      numpower_save_CFLAGS=$CFLAGS
      CFLAGS="$CFLAGS -Werror -Wthread-safety"
      AC_COMPILE_IFELSE([AC_LANG_SOURCE([[
struct __attribute__((capability("mutex"))) nd_probe_mtx { int x; };
void nd_probe_lock(struct nd_probe_mtx *m) __attribute__((acquire_capability(m)));
void nd_probe_unlock(struct nd_probe_mtx *m) __attribute__((release_capability(m)));
struct nd_probe_locked { struct nd_probe_mtx lock; int n __attribute__((guarded_by(lock))); };
int nd_probe_bump(struct nd_probe_locked *s);
int nd_probe_bump(struct nd_probe_locked *s) {
  int v;
  nd_probe_lock(&s->lock);
  v = ++s->n;
  nd_probe_unlock(&s->lock);
  return v;
}
]])], [numpower_cv_tsa_c_members=yes], [numpower_cv_tsa_c_members=no])
      CFLAGS=$numpower_save_CFLAGS
    ])
    if test "$numpower_cv_tsa_c_members" = "yes"; then numpower_have_tsa_c_members=1; fi
  fi
  NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -DND_HAVE_TSA_C_MEMBERS=$numpower_have_tsa_c_members"

  dnl ---------------------------------------------------------------- hardening (docs/spec/build.md#hardening)
  numpower_x86=no
  numpower_arm=no
  case "$host_cpu" in
    x86_64|amd64) numpower_x86=yes ;;
    aarch64|arm64) numpower_arm=yes ;;
  esac

  dnl Optimisation is on when the last -O option of CFLAGS is not -O0 (PHP debug builds append -O0).
  numpower_optimised=no
  for numpower_word in $CFLAGS; do
    case $numpower_word in
      -O0) numpower_optimised=no ;;
      -O|-O1|-O2|-O3|-Os|-Oz|-Og|-Ofast) numpower_optimised=yes ;;
    esac
  done

  numpower_msan=no
  case "$CC $CFLAGS $LDFLAGS" in
    *fsanitize=memory*) numpower_msan=yes ;;
  esac

  numpower_init=""
  if test "$PHP_NUMPOWER_DEBUG" = "yes" || test "$PHP_NUMPOWER_DEV" = "yes"; then
    numpower_init=pattern
  elif test "$PHP_NUMPOWER_HARDENING" = "yes"; then
    numpower_init=zero
  fi
  if test "$numpower_msan" = "yes"; then numpower_init=""; fi
  if test -n "$numpower_init"; then
    NUMPOWER_FLAG([NUMPOWER_CFLAGS], [-ftrivial-auto-var-init=$numpower_init])
  fi

  if test "$PHP_NUMPOWER_HARDENING" = "yes"; then
    if test "$numpower_optimised" = "yes"; then
      NUMPOWER_FLAG([NUMPOWER_CFLAGS], [-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3])
    fi
    NUMPOWER_FLAGS([NUMPOWER_CFLAGS], [-fstack-protector-strong -fstack-clash-protection -fno-delete-null-pointer-checks -fvisibility=hidden -fno-common])
    if test "$numpower_x86" = "yes"; then
      NUMPOWER_FLAG([NUMPOWER_CFLAGS], [-fcf-protection=full])
    elif test "$numpower_arm" = "yes"; then
      NUMPOWER_FLAG([NUMPOWER_CFLAGS], [-mbranch-protection=standard])
    fi
    dnl Zend headers use one-element trailing arrays, so this stays off the binding.
    NUMPOWER_FLAG([NUMPOWER_CORE_CFLAGS], [-fstrict-flex-arrays=3])

    dnl Link flags (ELF only), probed with a real link and kept out of every CFLAGS variable.
    case "$host_os" in
      darwin*) ;;
      *)
        AC_CACHE_CHECK([whether the linker accepts -Wl,-z,relro,-z,now,-z,noexecstack], [numpower_cv_ld_hardening], [
          numpower_save_LDFLAGS=$LDFLAGS
          LDFLAGS="$LDFLAGS -Wl,-z,relro,-z,now,-z,noexecstack"
          AC_LINK_IFELSE([AC_LANG_PROGRAM([], [])], [numpower_cv_ld_hardening=yes], [numpower_cv_ld_hardening=no])
          LDFLAGS=$numpower_save_LDFLAGS
        ])
        if test "$numpower_cv_ld_hardening" = "yes"; then
          NUMPOWER_SHARED_LIBADD="$NUMPOWER_SHARED_LIBADD -Wl,-z,relro,-z,now,-z,noexecstack"
        fi
        ;;
    esac
  fi
  PHP_SUBST([NUMPOWER_SHARED_LIBADD])

  dnl ---------------------------------------------------------------- ISA tiers (docs/spec/build.md#isa-tiers)
  numpower_isa_v2=0
  numpower_isa_v3=0
  numpower_isa_v4=0
  numpower_isa_aarch64=0
  numpower_flags_x86_64=""
  numpower_flags_v2=""
  numpower_flags_v3=""
  numpower_flags_v4=""
  if test "$numpower_x86" = "yes"; then
    NUMPOWER_FLAGS([numpower_flags_x86_64], [-march=x86-64 -mtune=generic])
    NUMPOWER_FLAG([numpower_flags_v2], [-march=x86-64-v2])
    NUMPOWER_FLAG([numpower_flags_v3], [-march=x86-64-v3])
    NUMPOWER_FLAG([numpower_flags_v4], [-march=x86-64-v4])
    if test -n "$numpower_flags_v2"; then numpower_isa_v2=1; fi
    if test -n "$numpower_flags_v3"; then numpower_isa_v3=1; fi
    if test -n "$numpower_flags_v4"; then numpower_isa_v4=1; fi
  elif test "$numpower_arm" = "yes"; then
    numpower_isa_aarch64=1
  else
    AC_MSG_ERROR([numpower has no kernel tier for the host CPU $host_cpu (x86_64 and aarch64 are supported)])
  fi
  NUMPOWER_CFLAGS="$NUMPOWER_CFLAGS -DND_HAVE_ISA_X86_64_V2=$numpower_isa_v2 -DND_HAVE_ISA_X86_64_V3=$numpower_isa_v3 -DND_HAVE_ISA_X86_64_V4=$numpower_isa_v4 -DND_HAVE_ISA_AARCH64=$numpower_isa_aarch64"

  dnl ---------------------------------------------------------------- PHP headers as system headers
  dnl GCC searches a directory given with both -I (phpize adds it) and -isystem as a system directory.
  numpower_php_include=`$PHP_CONFIG --include-dir 2>/dev/null`
  if test -z "$numpower_php_include"; then numpower_php_include=$phpincludedir; fi
  if test -n "$numpower_php_include"; then
    for numpower_sub in "" /main /Zend /TSRM /ext; do
      NUMPOWER_FLAG([NUMPOWER_BINDING_CFLAGS], [-isystem $numpower_php_include$numpower_sub])
    done
  fi

  dnl ---------------------------------------------------------------- sources
  dnl phpize runs in the extension directory (ext_dir is empty); an in-tree build has the extension below ext/.
  numpower_binding_flags="$NUMPOWER_CFLAGS $NUMPOWER_BINDING_CFLAGS -DZEND_ENABLE_STATIC_TSRMLS_CACHE=1"
  dnl config.w32 and the CMake nd_php_check target pass COMPILE_DL_NUMPOWER on the command line; do the same
  dnl so that the binding does not have to include config.h to export get_module().
  if test "$ext_shared" = "yes"; then
    numpower_binding_flags="$numpower_binding_flags -DCOMPILE_DL_NUMPOWER=1"
  fi
  numpower_binding_sources="src/php/module.c src/php/spike/spike_object.c src/php/spike/spike_alloc.c src/php/spike/spike_ops.c src/php/spike/spike_probe.c"
  PHP_NEW_EXTENSION([numpower], [$numpower_binding_sources], [$ext_shared],, [$numpower_binding_flags])

  if test -n "$ext_dir"; then
    numpower_src_root="$ext_dir/src"
  else
    numpower_src_root="src"
  fi

  numpower_core_flags="$NUMPOWER_CFLAGS $NUMPOWER_CORE_CFLAGS"
  NUMPOWER_ADD_SOURCES([core], [nd_platform.c dispatch.c], [$numpower_core_flags])
  PHP_ADD_BUILD_DIR([$numpower_src_root $numpower_src_root/core $numpower_src_root/kernels $numpower_src_root/php $numpower_src_root/php/spike], [1])

  if test "$numpower_x86" = "yes"; then
    NUMPOWER_ADD_SOURCES([kernels/x86_64], [nd_kern_x86_64.c], [$numpower_core_flags $numpower_flags_x86_64])
    PHP_ADD_BUILD_DIR([$numpower_src_root/kernels/x86_64], [1])
    if test "$numpower_isa_v2" = "1"; then
      NUMPOWER_ADD_SOURCES([kernels/x86_64_v2], [nd_kern_x86_64_v2.c], [$numpower_core_flags $numpower_flags_v2])
      PHP_ADD_BUILD_DIR([$numpower_src_root/kernels/x86_64_v2], [1])
    fi
    if test "$numpower_isa_v3" = "1"; then
      NUMPOWER_ADD_SOURCES([kernels/x86_64_v3], [nd_kern_x86_64_v3.c], [$numpower_core_flags $numpower_flags_v3])
      PHP_ADD_BUILD_DIR([$numpower_src_root/kernels/x86_64_v3], [1])
    fi
    if test "$numpower_isa_v4" = "1"; then
      NUMPOWER_ADD_SOURCES([kernels/x86_64_v4], [nd_kern_x86_64_v4.c], [$numpower_core_flags $numpower_flags_v4])
      PHP_ADD_BUILD_DIR([$numpower_src_root/kernels/x86_64_v4], [1])
    fi
  else
    NUMPOWER_ADD_SOURCES([kernels/aarch64], [nd_kern_aarch64.c], [$numpower_core_flags])
    PHP_ADD_BUILD_DIR([$numpower_src_root/kernels/aarch64], [1])
  fi

  AC_MSG_CHECKING([which numpower kernel tiers are built])
  if test "$numpower_x86" = "yes"; then
    AC_MSG_RESULT([x86-64 v2=$numpower_isa_v2 v3=$numpower_isa_v3 v4=$numpower_isa_v4])
  else
    AC_MSG_RESULT([aarch64])
  fi
fi
