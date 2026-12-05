import os
import ast
import sys

root = r"E:\sarvam\deliverables\sarvam-endterm-submission\HIGH_SARVAM_2259\code"

py_files = []
for dirpath, dirnames, filenames in os.walk(root):
    # Skip __pycache__ and .git
    if '__pycache__' in dirpath or '.git' in dirpath:
        continue
    for f in filenames:
        if f.endswith('.py'):
            py_files.append(os.path.join(dirpath, f))

print(f"Found {len(py_files)} Python files")

# Parse imports from each file
imports_by_file = {}
for f in py_files:
    try:
        with open(f, 'r', encoding='utf-8') as fp:
            content = fp.read()
        tree = ast.parse(content)
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                for alias in node.names:
                    imports.append(f"{module}.{alias.name}" if module else alias.name)
        imports_by_file[f] = imports
    except Exception as e:
        imports_by_file[f] = [f"ERROR: {e}"]

# Find problematic imports
# Check for relative imports that go up directories
problematic = {}
for f, imports in imports_by_file.items():
    rel = os.path.relpath(f, root)
    for imp in imports:
        # Check for relative imports that go up directories
        if imp.startswith('..') or (imp.startswith('.') and imp != '.'):
            if rel not in problematic:
                problematic[rel] = []
            problematic[rel].append(imp)
        # Check for sys.path manipulation imports
        if 'sys.path' in imp or 'parents[' in imp:
            if rel not in problematic:
                problematic[rel] = []
            problematic[rel].append(f"sys.path hack: {imp}")

print("\n=== Files with relative imports or sys.path hacks ===")
for f, imps in problematic.items():
    print(f"\n{f}:")
    for imp in imps:
        print(f"  {imp}")

# Also check for imports from training_pair_construction
print("\n=== Files importing from training_pair_construction ===")
for f, imports in imports_by_file.items():
    rel = os.path.relpath(f, root)
    for imp in imports:
        if 'training_pair_construction' in imp:
            print(f"  {rel}: {imp}")

# Check for imports from data_pipeline
print("\n=== Files importing from data_pipeline ===")
for f, imports in imports_by_file.items():
    rel = os.path.relpath(f, root)
    for imp in imports:
        if 'data_pipeline' in imp:
            print(f"  {rel}: {imp}")

# Check for imports from sarvam_lora_v1/v2
print("\n=== Files importing from sarvam_lora ===")
for f, imports in imports_by_file.items():
    rel = os.path.relpath(f, root)
    for imp in imports:
        if 'sarvam_lora' in imp:
            print(f"  {rel}: {imp}")

# Check for imports from sarvam_mfa_alignment
print("\n=== Files importing from sarvam_mfa_alignment ===")
for f, imports in imports_by_file.items():
    rel = os.path.relpath(f, root)
    for imp in imports:
        if 'sarvam_mfa_alignment' in imp or 'mfa_alignment' in imp:
            print(f"  {rel}: {imp}")
