"""Audit local references in a source release without using staged data.

Run from a Git checkout. The inventory includes tracked and non-ignored files,
and skips tests as reference sources. Local dependencies, Markdown anchors and
Python entry points are checked statically. External URLs, documented runtime
paths and template paths are reported separately. Use --inventory to see each
reference and its classification.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import posixpath
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "textpredopt"
TEXT_SUFFIXES = {".md", ".py", ".json", ".yaml", ".yml", ".toml", ".cff", ".in"}
TEXT_FILES = {"LICENSE", ".gitignore"}
PATH_ARGUMENT = re.compile(r"(?:^|[_-])(?:file|path|root|dir|directory|manifest|config)(?:$|[_-])")
URL = re.compile(r"https?://[^\s\x60\"'<>)\]}]+")
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)|^\s*\[[^\]]+\]:\s*<?([^>\s]+)", re.M)
FILE = re.compile(
    r"(?<![\w./-])(?:\.{1,2}/|/)?[\w./*?{}<>-]+"
    r"\.(?:py|ya?ml|jsonl?|md|cff|txt|csv|tsv|log|np[yz]|gz|zip|whl|tex|pdf|svg|lock)(?![\w./(-])"
)
DIRECTORY = re.compile(
    r"(?<![\w./-])(?:\.\.?/)?(?:configs|docs|scripts|src|tests|tasks|"
    r"data|artifacts|output|runtime|results|\.cache|adapters|structures|pipeline)/[\w./*?{}<>-]*"
)
MODULE = re.compile(r"\btextpredopt(?:\.[a-zA-Z_][a-zA-Z_0-9]*)+")
MODULE_COMMAND = re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+-m\s+([\w.]+)")
SCRIPT_COMMAND = re.compile(r"\b(?:python(?:3(?:\.\d+)?)?\s+)?(scripts/[\w./-]+\.py)(?=\s|[\x60'\"]|$)")
ENTRY_COMMAND = re.compile(r"\btextpredopt-harness\b")
SKILL = re.compile(r"\b([\w]+(?:-[\w]+)+)\s+skill\b")
ENV_SHELL = re.compile(r"\$\{([A-Z][A-Z_0-9]+)|\$([A-Z][A-Z_0-9]+)(?=/|[\s\x60'\"}]|$)")
VARIABLE_PATH = re.compile(r'''\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*)["']?/[\w./*?{}<>-]+''')
ENV_CODE = re.compile(
    r"""\bos\.(?:getenv\(|environ(?:\.(?:get|setdefault)\(|\[))\s*["']([A-Z][A-Z_0-9]+)["']""",
    re.M,
)
ENV_PROSE = re.compile(
    r"\x60([A-Z][A-Z_0-9]*(?:_KEY|_TOKEN|_URL|_ROOT|_ARCHIVE|_CONFIG|_DATA|_TESTS|_REVISION))\x60"
    r"|\x60((?:HOSTED_API|OLLAMA_|OPENAI_COMPATIBLE_|VLLM_|ANTHROPIC_)\w+)\x60"
    r"|\x60(EVAL_OUTPUT_DIR)\x60"
)
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.*?)\s*#*\s*$")
HTML_ANCHOR = re.compile(r"""(?:id|name)=["']([^"']+)["']""")
# These environment names belong to the invoking shell or GitHub Actions.
PLATFORM_ENV = {
    "CI", "GITHUB_WORKSPACE", "HOME", "PATH", "PYTHONNOUSERSITE", "PYTHONPATH",
    "RUNNER_TEMP", "TMPDIR", "VIRTUAL_ENV",
}
SKILL_FILENAME = "SKILL.md"
# Runtime layouts are described in docs/DATA.md, docs/PIPELINE.md,
# and scripts/paper/README.md. Names with these prefixes
# can also appear on their own when a command already establishes the root.
RUNTIME_ROOTS = {
    ".cache", "artifacts", "data", "output", "results", "runtime",
}
RUNTIME_SUBPATHS = re.compile(
    r"(?:amazon_(?:assortment_rolling|reviews)/|(?:s[0-9]+|s\{seed\})/"
    r"|(?:instances|inputs|labels|materialized|schemas|raw|target-free-origins|private-labels)/"
    r"|(?:numerical|textual)/Energy/|price/raw/|OUT_DIR/|work/|1_Pooling/|paper/(?:figures|tables)/)"
)
RUNTIME_NAMES = set("""
    .env Appliances.jsonl.gz MANIFEST.json OUT.csv PER_UNIT.csv RUN-APPROVED.json
    _objective_sweep_tmp.yaml _shift_sweep_tmp.yaml action_equivalence.json
    appendix_median_loss.tex appendix_stats.tex cache.tar.gz config.json
    count-comparison-MISMATCH.json count-comparison.json count-report.json
    dec_vs_pred.tex epss_anchor_scores.csv execution-manifest-v5.json
    feasibility-v1.json forest_regret.pdf forest_regret_values.json
    gemini-provider-responses.jsonl index.csv input.txt instances_all.jsonl
    known_exploited_vulnerabilities.json leakage-scan.json
    loss_regret_structure.pdf loss_regret_structure_values.json main_results.tex
    manifest.json meta_Appliances.jsonl.gz multiseed_report.json multiseed_report.md
    nvd_change_history.json nvd_recent.json per_unit.csv predictor_pair.pdf
    predictor_pair_values.json prompt.txt pseudonym-map.jsonl records
    redesign-spec-v1.json requests-header.json requests.jsonl scope.json settings.json
    single_family_m11.csv stderr.txt stdout.txt stocknet_pseudonymization_provenance.json
    target-free-manifest.json test_id.jsonl threshold-report.json tokenizer.json
    train.jsonl val.jsonl vectors.npy
""".split())
RUNTIME_REPORT = re.compile(
    r"(?:hyperparameter_sensitivity|model_class_sweep|objective_sweep(?:_by_class)?|"
    r"sensitivity_report|shift_sweep|structure_sweep_by_class)\.(?:json|md)"
)
RUNTIME_TEMPLATE = re.compile(
    r"(?:inputs|labels|pool)-[\w{}.*-]+\.(?:json|jsonl)"
    r"|cyberpatch_knapsack_rolling\.\{arm\}\.quantile_linear_auto\.\{seed\}\.selection\.json"
    r"|}[\w./{}-]*\.(?:json|jsonl)"
    r"|\d+d\}[\w./{}-]*\.(?:json|jsonl)"
)
# Shell examples are checked from the repository root. Other prose and Python
# references can also use a path relative to the source file.
ROOT_DIRS = {"configs", "docs", "scripts", "src", "tasks", "tests"}


@dataclass(frozen=True, order=True)
class Reference:
    """A source location and the literal being audited."""

    source: str
    line: int
    kind: str
    value: str


def _release_files() -> set[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True,
    )
    return {p for p in result.stdout.decode().split("\0") if p and (ROOT / p).is_file()}


def _module_index(files: set[str]) -> dict[str, str]:
    modules = {}
    for file in sorted(files):
        path = PurePosixPath(file)
        if path.suffix != ".py":
            continue
        parts = path.with_suffix("").parts
        if parts[0] == "src":
            parts = parts[1:]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules[".".join(parts)] = file
    return modules


def _imports(source: str, tree: ast.Module, module: str) -> set[Reference]:
    result = set()
    package = module if PurePosixPath(source).name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.update(Reference(source, node.lineno, "import", name.name) for name in node.names)
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - node.level + 1]
                if node.module:
                    parts.append(node.module)
                target = ".".join(parts)
                if node.module is None:
                    result.update(Reference(source, node.lineno, "from-package", f"{target}.{name.name}")
                                  for name in node.names if name.name != "*")
            else:
                target = node.module or ""
            if target:
                result.add(Reference(source, node.lineno, "import", target))
        if isinstance(node, ast.Call) and node.args:
            first = node.args[0]
            if not isinstance(first, ast.Constant) or not isinstance(first.value, str):
                continue
            function = ast.unparse(node.func)
            if function in {"importlib.import_module", "import_module", "__import__"}:
                result.add(Reference(source, node.lineno, "import", first.value))
            if function in {"Path", "PurePath", "PurePosixPath"} and re.fullmatch(r"[\w.-]+", first.value):
                if first.value not in {".", ".."}:
                    result.add(Reference(source, node.lineno, "path", first.value))
    return result


def _path_defaults(source: str, tree: ast.Module) -> set[Reference]:
    refs = set()
    for node in ast.walk(tree):
        defaults: list[tuple[str, ast.expr | None]] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.posonlyargs + node.args.args
            positional = zip(reversed(args), reversed(node.args.defaults))
            keywords = zip(node.args.kwonlyargs, node.args.kw_defaults)
            defaults.extend((arg.arg, value) for bindings in (positional, keywords) for arg, value in bindings
                            if arg.annotation is not None and "Path" in ast.unparse(arg.annotation))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            flags = [arg.value for arg in node.args if isinstance(arg, ast.Constant)
                     and isinstance(arg.value, str)]
            if flags:
                defaults.extend((flags[-1], keyword.value) for keyword in node.keywords if keyword.arg == "default")
        for name, value in defaults:
            if (PATH_ARGUMENT.search(name) and isinstance(value, ast.Constant)
                    and isinstance(value.value, str) and re.fullmatch(r"[\w.-]+", value.value)
                    and value.value not in {".", ".."}):
                refs.add(Reference(source, value.lineno, "path", value.value))
    return refs


def _references(source: str, content: str) -> set[Reference]:
    refs = set()
    markdown = source.endswith(".md")
    for line, raw in enumerate(content.splitlines(), 1):
        if markdown:
            for match in LINK.finditer(raw):
                target = match[1] or match[2]
                if not urlsplit(target).scheme:
                    refs.add(Reference(source, line, "link", target))
        if markdown or source in TEXT_FILES or source.endswith(".py"):
            for match in SKILL.finditer(raw.replace(chr(96), "")):
                refs.add(Reference(source, line, "skill", match[1]))
        for match in URL.finditer(raw):
            refs.add(Reference(source, line, "url", match[0].rstrip(".,:;")))
        local = URL.sub("", raw)
        for match in VARIABLE_PATH.finditer(local):
            value = match[0]
            suffix = value.split("/", 1)[1]
            kind = "path" if value.startswith(("$GITHUB_WORKSPACE", "$" + "{GITHUB_WORKSPACE}")) else "variable path"
            refs.add(Reference(source, line, kind, suffix if kind == "path" else value))
        local = VARIABLE_PATH.sub(lambda match: match[0].split("/", 1)[0], local)
        local = LINK.sub("", local)
        for pattern, kind in ((FILE, "path"), (DIRECTORY, "path"), (MODULE_COMMAND, "module-command"),
                              (SCRIPT_COMMAND, "path"), (ENTRY_COMMAND, "entry-command"),
                              (ENV_SHELL, "env"), (ENV_PROSE, "env")):
            for match in pattern.finditer(local):
                value = next((group for group in match.groups() if group is not None), match[0])
                value = value.rstrip(".")
                if kind == "env" and value in {"MSFT", "TICKER", "VAR"}:
                    continue  # Cashtag examples and the generic expansion metavariable.
                if kind == "env" and pattern is ENV_PROSE and not markdown:
                    continue
                if kind == "path" and (value.startswith(".") and "/" not in value
                                        or value == "harness_multiseed.py"):
                    continue  # File suffix or a JSON provenance key.
                refs.add(Reference(source, line, kind, value))
        if not source.endswith(".py") or not re.match(r"\s*(?:from|import)\s", local):
            for match in MODULE.finditer(local):
                refs.add(Reference(source, line, "module", match[0]))
    if source.endswith(".py"):
        refs.update(Reference(source, content.count("\n", 0, match.start(1)) + 1, "env", match[1])
                    for match in ENV_CODE.finditer(content))
    return refs


def _anchors(content: str) -> set[str]:
    anchors = set(HTML_ANCHOR.findall(content))
    counts: Counter[str] = Counter()
    fence = ""
    for line in content.splitlines():
        opening = re.match(r"^ {0,3}(\x60{3,}|~{3,})", line)
        if opening:
            marker = opening[1][0]
            fence = "" if fence == marker else fence or marker
        if fence or not (heading := HEADING.match(line)):
            continue
        title = heading[1]
        title = re.sub(r"\[([^\]]+)\]\([^)]*\)|<[^>]+>", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        suffix = counts[slug]
        anchors.add(f"{slug}-{suffix}" if suffix else slug)
        counts[slug] += 1
    return anchors


def _local_candidates(ref: Reference, value: str) -> list[str]:
    parent = PurePosixPath(ref.source).parent
    if ref.kind == "link" or value.startswith("../"):
        return [posixpath.normpath(str(parent / value))]
    if value.split("/", 1)[0] in ROOT_DIRS:
        return [posixpath.normpath(value)]
    return list(dict.fromkeys(posixpath.normpath(p) for p in (str(parent / value), value)))


def _path_status(
    ref: Reference, files: set[str], directories: set[str], texts: dict[str, str],
    basenames: dict[str, list[str]],
) -> str:
    value = ref.value
    fragment = ""
    if ref.kind == "link":
        link = urlsplit(value)
        value, fragment = unquote(link.path), unquote(link.fragment)
    value = value.rstrip("/") or value
    if value.startswith(("/", "~/")):
        return "absolute path"
    if ref.source == "scripts/check_release_references.py" and value == SKILL_FILENAME:
        return "template"
    candidates = _local_candidates(ref, value) if value else [ref.source]
    if ref.kind != "link":
        candidates.extend((f"src/{value}", f"src/{PACKAGE}/{value}"))
        if ref.source.startswith("src/") and value.startswith("../extractor/"):
            candidates.append(posixpath.normpath(f"configs/experiment/{value}"))
    for candidate in candidates:
        if candidate in files or candidate in directories:
            if fragment and candidate in texts and fragment not in _anchors(texts[candidate]):
                return "missing anchor"
            return "local"
    if ref.kind == "link":
        return "missing link target"
    if (ref.source.startswith("tasks/") and ref.source.endswith(".sha256.json")
            and value.endswith((".jsonl", ".csv", ".gz"))):
        return "runtime path"  # The manifest's --root or --raw-only path; see docs/DATA.md.
    if (value in RUNTIME_NAMES or RUNTIME_REPORT.fullmatch(value)
            or RUNTIME_SUBPATHS.match(value) or value.split("/", 1)[0] in RUNTIME_ROOTS):
        return "runtime path"
    if value in {"tests/test_my_task_provider.py", "tasks/my_task", "fuel_demo.json"}:
        return "template"  # Explicitly created by the contributor examples.
    if RUNTIME_TEMPLATE.fullmatch(value):
        return "template"
    if {"{", "}", "<", ">", "*", "?"}.intersection(value):
        prefix = re.split(r"[{<*?]", value)[0].rstrip("/")
        if (not prefix or value.startswith(("}/", ">", "extractor/{probe_arm}")) or prefix in ROOT_DIRS | RUNTIME_ROOTS
                or any(p in directories for p in _local_candidates(ref, prefix.rsplit("/", 1)[0]))):
            return "template"
    if "/" not in value and value in basenames:
        return "local"  # Basename cited within an already established layout.
    if value.startswith("src/") and "." in value.rsplit("/", 1)[-1]:
        module_file = value.rsplit(".", 1)[0] + ".py"
        if module_file in files:
            return "module member"
    return "missing path"


def _module_status(
    ref: Reference, modules: dict[str, str], files: set[str], dependencies: set[str],
) -> str:
    module = ref.value
    parent = PurePosixPath(ref.source).parent
    prefix = module.split(".")[0]
    if module in modules:
        if (ref.kind == "module-command" and PurePosixPath(modules[module]).name == "__init__.py"
                and module + ".__main__" not in modules):
            return "missing __main__"
        return "local"
    if str(parent / f"{module}.py") in files:
        return "local"
    if any(k.startswith(module + ".") for k in modules):
        return "namespace" if ref.kind != "module-command" else "missing __main__"
    if ref.kind in {"module", "from-package"} and module.rpartition(".")[0] in modules:
        return "module member"
    if prefix in sys.stdlib_module_names or prefix in dependencies:
        return "dependency"
    if ref.kind == "import" and prefix == "__main__":
        return "dependency"
    return "missing module"


def _entry_points(project: dict, modules: dict[str, str], trees: dict[str, ast.Module]) -> set[str]:
    valid = set()
    for name, target in project.get("scripts", {}).items():
        module, _, function = target.partition(":")
        tree = trees.get(modules.get(module, ""))
        if tree and any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function
                        for node in tree.body):
            valid.add(name)
    return valid


def _environment(texts: dict[str, str]) -> set[str]:
    return PLATFORM_ENV | {
        name
        for path, content in texts.items()
        if path.endswith(".md")
        for match in ENV_PROSE.finditer(content)
        for name in match.groups() if name
    }


def main() -> int:
    """Scan the release and exit nonzero for unresolved local references."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", action="store_true", help="print every source reference")
    args = parser.parse_args()

    files = _release_files()
    directories = {str(parent) for file in files for parent in PurePosixPath(file).parents}
    basenames: dict[str, list[str]] = {}
    for file in sorted(files):
        basenames.setdefault(PurePosixPath(file).name, []).append(file)
    source_files = {
        file for file in files
        if not file.startswith("tests/")
        and (PurePosixPath(file).suffix in TEXT_SUFFIXES or file in TEXT_FILES)
    }
    texts = {file: (ROOT / file).read_text(encoding="utf-8") for file in source_files}
    trees = {file: ast.parse(content, filename=file) for file, content in texts.items() if file.endswith(".py")}
    modules = _module_index(files)
    project = tomllib.loads(texts["pyproject.toml"])["project"]
    requirements = project["dependencies"] + sum(project["optional-dependencies"].values(), [])
    dependencies = {re.split(r"[<>=;\[ ]", dep)[0].replace("-", "_") for dep in requirements}
    dependencies.update({"PIL", "huggingface_hub", "pip", "setuptools", "safetensors", "sklearn", "yaml"})
    entry_points = _entry_points(project, modules, trees)
    env = _environment(texts)
    reverse_modules = {file: module for module, file in modules.items()}
    counts: Counter[str] = Counter()
    misses = 0
    for source, content in sorted(texts.items()):
        refs = _references(source, content)
        if source in trees:
            tree = trees[source]
            refs |= _imports(source, tree, reverse_modules[source])
            refs |= _path_defaults(source, tree)
        if source == "pyproject.toml":
            refs.update(Reference(source, 1, "entry-command", name) for name in project.get("scripts", {}))
        for ref in sorted(refs):
            if ref.kind in {"path", "link"}:
                status = _path_status(ref, files, directories, texts, basenames)
            elif ref.kind == "import" and ref.value == "yfinance":
                status = "optional dependency"
            elif ref.kind in {"import", "module", "module-command", "from-package"}:
                status = _module_status(ref, modules, files, dependencies)
            elif ref.kind == "entry-command":
                status = "local" if ref.value in entry_points else "missing entry point"
            elif ref.kind == "variable path":
                status = "runtime path"
            elif ref.kind == "env":
                status = "documented env" if ref.value in env else "undocumented env"
            elif ref.kind == "skill":
                skill_suffix = (ref.value, SKILL_FILENAME)
                status = "local" if any(PurePosixPath(path).parts[-2:] == skill_suffix
                                        for path in files) else "missing skill"
            else:
                status = "external URL anchor" if urlsplit(ref.value).fragment else "external URL"
            counts[status] += 1
            missing = status.startswith(("missing ", "absolute ", "undocumented "))
            misses += missing
            if args.inventory or missing:
                print(f"{ref.source}:{ref.line}: {status}: {ref.kind}: {ref.value}")
    print(f"{sum(counts.values())} references across {len(texts)} source files; {misses} unresolved")
    for status, count in sorted(counts.items()):
        print(f"{count:5}  {status}")
    return int(bool(misses))


if __name__ == "__main__":
    raise SystemExit(main())
