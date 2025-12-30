#!/usr/bin/env python3
"""Generate protobuf Python files with correct import paths.

This script generates Python code from .proto files and rewrites imports
to use absolute package paths (distensor.proto_gen.*) instead of relative
imports that protoc generates by default.

Usage:
    uv run python scripts/gen_proto.py
    # or
    make proto
"""

import ast
import subprocess
import sys
from pathlib import Path


class ImportRewriter(ast.NodeTransformer):
    """AST transformer that rewrites proto imports to use absolute paths."""

    PROTO_SUFFIXES = ("_pb2", "_pb2_grpc")
    TARGET_PACKAGE = "distensor.proto"

    def visit_Import(self, node: ast.Import) -> ast.Import | ast.ImportFrom:
        """Rewrite 'import X_pb2' to 'from distensor.proto import X_pb2'."""
        new_names = []
        proto_names = []

        for alias in node.names:
            if any(alias.name.endswith(suffix) for suffix in self.PROTO_SUFFIXES):
                proto_names.append(alias)
            else:
                new_names.append(alias)

        if proto_names and not new_names:
            # All imports are proto imports - convert to ImportFrom
            return ast.ImportFrom(
                module=self.TARGET_PACKAGE,
                names=proto_names,
                level=0,
            )
        elif proto_names:
            # Mixed imports - this shouldn't happen in generated code
            # but handle it by keeping non-proto imports
            return node

        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        """Rewrite 'from X_pb2 import Y' to use absolute path."""
        if (
            node.module
            and any(node.module.endswith(suffix) for suffix in self.PROTO_SUFFIXES)
            and not node.module.startswith(self.TARGET_PACKAGE)
        ):
            node.module = f"{self.TARGET_PACKAGE}.{node.module}"
        return node


def rewrite_imports(file_path: Path) -> bool:
    """Rewrite imports in a Python file using AST transformation.

    Returns True if the file was modified.
    """
    content = file_path.read_text()

    try:
        tree = ast.parse(content)
    except SyntaxError:
        # Skip files that can't be parsed (shouldn't happen with generated code)
        return False

    rewriter = ImportRewriter()
    new_tree = rewriter.visit(tree)
    ast.fix_missing_locations(new_tree)

    new_content = ast.unparse(new_tree)

    # Only write if content changed
    if new_content != content:
        file_path.write_text(new_content)
        return True
    return False


def main() -> int:
    root = Path(__file__).parent.parent
    proto_dir = root / "distensor" / "proto"
    output_dir = proto_dir  # Generate into same directory as .proto files

    proto_files = list(proto_dir.glob("*.proto"))
    if not proto_files:
        print("No proto files found", file=sys.stderr)
        return 1

    # Generate Python protobuf files using grpc_tools.protoc
    protoc_cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"--proto_path={proto_dir}",
        f"--python_out={output_dir}",
        f"--grpc_python_out={output_dir}",
        f"--mypy_out={output_dir}",
        f"--mypy_grpc_out={output_dir}",
        *[str(f) for f in proto_files],
    ]

    print("Generating protos...")
    result = subprocess.run(protoc_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"protoc failed: {result.stderr}", file=sys.stderr)
        return result.returncode

    # Rewrite imports in generated Python files
    print("Rewriting imports...")
    modified_count = 0
    for py_file in output_dir.glob("*.py"):
        if py_file.name == "__init__.py":
            continue
        if rewrite_imports(py_file):
            modified_count += 1
            print(f"  Fixed: {py_file.name}")

    print(f"Generated {len(proto_files)} proto files, fixed {modified_count} imports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
