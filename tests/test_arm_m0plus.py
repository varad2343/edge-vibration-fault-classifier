"""Compile-only check for Cortex-M0+ (ARMv6-M, no FPU, no hardware divide)."""
import os

import pytest

from vibfault.cbuild import arm_size, arm_tool, arm_undefined_symbols, build_arm_object

if not arm_tool("gcc"):
    if os.environ.get("REQUIRE_ARM") == "1":
        raise RuntimeError("REQUIRE_ARM=1 but arm-none-eabi-gcc is not on PATH")
    pytest.skip("arm-none-eabi-gcc not on PATH", allow_module_level=True)


@pytest.fixture(scope="module")
def arm_obj(header_dir, tmp_path_factory):
    return build_arm_object(header_dir, tmp_path_factory.mktemp("arm"))


def test_compiles_without_warnings(arm_obj):
    assert arm_obj.exists()  # -Werror is part of the build flags


def test_no_floating_point_or_division_helpers(arm_obj):
    undef = arm_undefined_symbols(arm_obj)
    bad = [s for s in undef if s.startswith(("__aeabi_f", "__aeabi_d", "__aeabi_i2f", "__aeabi_i2d"))
           or "div" in s or s in ("sqrt", "sqrtf", "log2", "log2f", "cos", "sin", "malloc")]
    assert not bad, bad


def test_fits_a_small_flash_budget(arm_obj):
    s = arm_size(arm_obj)
    assert s["text"] + s["rodata"] < 16 * 1024, s
