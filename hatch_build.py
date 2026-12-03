"""Hatchling build hook that compiles the optional C++ acceleration module.

The extension is a *fast path*, never a requirement: when a compiler or
``pybind11`` is unavailable, or ``RCOPULA_NO_NATIVE`` is set, the build falls
back to a pure-Python wheel and every accelerated function keeps its Python
implementation. That keeps the package installable on any platform while still
letting platforms with a C++ toolchain benefit.

Standard wheel builds compile into a temporary directory and force-include the
resulting ``.so`` at ``rcopula/_native.<ext-suffix>``. Editable installs compile
in place into the source tree, where hatchling's editable mapping already looks
for the package.
"""

from __future__ import annotations

import os
import sys
import tempfile
import warnings
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Compile ``cpp/rcopula_native.cpp`` into ``rcopula._native``."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel":
            return
        if os.environ.get("RCOPULA_NO_NATIVE"):
            self.app.display_info("RCOPULA_NO_NATIVE is set; skipping the C++ extension")
            return

        root = Path(self.root)
        source = root / "cpp" / "rcopula_native.cpp"
        if not source.is_file():
            self.app.display_warning(f"native source missing at {source}; using pure Python")
            return

        try:
            built = self._compile(root, source, inplace=(version == "editable"))
        except Exception as exc:
            self.app.display_warning(
                f"could not build the C++ extension ({exc}); installing the pure-Python fallback"
            )
            return

        if built is None:
            self.app.display_warning("C++ extension produced no artefact; using pure Python")
            return

        if version == "editable":
            # Compiled into the source tree; hatchling's editable mapping finds it.
            self.app.display_info(f"built native extension in place: {built}")
            return

        target = f"rcopula/{Path(built).name}"
        build_data["force_include"][str(built)] = target
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        self.app.display_info(f"built native extension: {built} -> {target}")

    @staticmethod
    def _compile(root: Path, source: Path, *, inplace: bool) -> str | None:
        import pybind11
        from setuptools import Distribution, Extension
        from setuptools.command.build_ext import build_ext

        if sys.platform == "win32":
            extra = ["/O2", "/std:c++17"]
        else:
            extra = ["-O3", "-std=c++17", "-pthread"]

        extension = Extension(
            "rcopula._native",
            sources=[str(source)],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=extra,
        )
        if inplace:
            build_lib = str(root)
            build_temp = str(root / "build" / "native")
        else:
            temp = tempfile.mkdtemp(prefix="rcopula-native-")
            build_lib = os.path.join(temp, "lib")
            build_temp = os.path.join(temp, "obj")

        # setuptools emits a "setup.py install is deprecated" notice when its
        # commands are driven programmatically; it is irrelevant here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            distribution = Distribution({"name": "rcopula", "ext_modules": [extension]})
            command = build_ext(distribution)
            command.inplace = inplace
            command.build_lib = build_lib
            command.build_temp = build_temp
            command.ensure_finalized()
            command.run()

        # get_outputs() walks through the install_lib/install commands, which
        # emit the same deprecation notice; suppress it here too.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = command.get_outputs()
        for output in outputs:
            if Path(output).is_file():
                return output
        return None
